#!/usr/bin/env python3
r"""Collect existing analysis plots into a tudabeamer LaTeX presentation (nothing is compiled here).

Writes to <output_root>/<series>/presentation/ (or --out-dir):
  main.tex     full document (tudabeamer preamble + \input{body})
  body.tex     only sections/frames -> paste into your own template if you prefer
  figures/     copies of every PNG used (folder is self-contained: zip it and upload to Overleaf/ShareLaTeX)
  compile.sh   docker one-liner (needs docker, not a local LaTeX install)

The experiment TOML named in the presentation TOML selects the series and (via maze_config) the maze,
so switching mazes = pointing to another experiment TOML.

Examples:
  python scripts/build_presentation.py --config presentation/rate_sweep.toml
  python scripts/build_presentation.py --config presentation/rate_sweep.toml --regenerate
  python scripts/build_presentation.py --config presentation/rate_sweep.toml --experiment experiments/other.toml
"""
import argparse
import itertools
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent


# ---------------------------------------------------------------- helpers
def absr(p):
    p = Path(p).expanduser()
    return p if p.is_absolute() else ROOT / p


def load_toml(p):
    with absr(p).open("rb") as f:
        return tomllib.load(f)


def esc(s):
    """Escape LaTeX special characters in plain text."""
    m = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}"}
    return re.sub(r"([\\&%$#_{}])", lambda x: m[x[1]], str(s))


def warn(msg):
    print(f"WARN  {msg}", file=sys.stderr)


# ---------------------------------------------------------------- experiment configs
def expand_configs(exp):
    """Same run_id / parameter expansion as make_jobs.py (defaults | grid values)."""
    defaults = exp.get("defaults", {})
    out = []
    for reg in exp["regimes"]:
        keys = list(reg["grid"])
        for i, vals in enumerate(itertools.product(*(reg["grid"][k] for k in keys))):
            out.append({"run_id": f"{reg['name']}_c{i:04d}", "params": defaults | dict(zip(keys, vals))})
    return out


def select(configs, wanted, n_regimes):
    """wanted: ints (index within the single regime) and/or run_id strings like 'rate-sweep_c0003'."""
    by_id = {c["run_id"]: c for c in configs}
    chosen = []
    for w in wanted:
        if isinstance(w, int):
            if n_regimes != 1:
                sys.exit(f"Index {w} is ambiguous with {n_regimes} regimes; use run_id strings instead.")
            if not 0 <= w < len(configs):
                sys.exit(f"Index {w} out of range (0..{len(configs) - 1}).")
            chosen.append(configs[w])
        elif w in by_id:
            chosen.append(by_id[w])
        else:
            sys.exit(f"Unknown run {w!r}. Valid run_ids: {', '.join(by_id)}")
    return chosen


def sort_runs(runs, key):
    return sorted(runs, key=lambda c: c["params"].get(key, 0)) if key else runs


def describe(params):
    return f"emission rate {params.get('emission_rate', '?')}, removal delay {params.get('grim_reaper_delay', '?')}"


def maze_zones_png(pres, defaults):
    """<zones_file folder>/maze_decision_zones.png, unless overridden in the presentation TOML."""
    if pres.get("maze_zones_png"):
        return absr(pres["maze_zones_png"])
    try:
        zones = defaults.get("zones_file")
        if zones is None:
            name = "Testrun" if defaults.get("test_run") else defaults.get("maze_config") or "Ran_maze_size_prop_to_droplet"
            zones = load_toml(ROOT / "maze_startpoints_configuration.toml")["configurations"][name].get("zones_file")
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return None
    return absr(zones).parent / "maze_decision_zones.png" if zones else None


# ---------------------------------------------------------------- regenerate
def regenerate(exp_path, ids, shot, exit_time):
    py = sys.executable
    cmds = [
        [py, str(SCRIPTS / "plot_path_concentration.py"), "--config", str(exp_path), "--run-id", *ids, "--shot", str(shot)],
        [py, str(SCRIPTS / "junction_decision_analysis.py"), "--config", str(exp_path), "--run-id", *ids],
    ]
    if exit_time:
        cmds.append([py, str(SCRIPTS / "exit_time_plotter.py"), "--config", str(exp_path), "--runs", *ids])
    for cmd in cmds:
        print(f"\n>>> {' '.join(cmd)}", flush=True)
        if subprocess.run(cmd, cwd=ROOT).returncode:
            warn(f"failed: {Path(cmd[1]).name} (continuing; missing plots will be skipped)")


# ---------------------------------------------------------------- LaTeX building
def stage(src, name, figdir):
    """Copy a plot into figures/ and return its path relative to main.tex (None if missing)."""
    if src is None or not Path(src).exists():
        warn(f"missing plot, slide part skipped: {src}")
        return None
    name = name.replace("_", "-")
    shutil.copy2(src, figdir / name)
    return f"figures/{name}"


def frame(title, figs, subtitle=None):
    figs = [f for f in figs if f]
    if not figs:
        return ""
    out = [r"\begin{frame}{%s}" % esc(title)]
    if subtitle:
        out.append(r"\framesubtitle{%s}" % esc(subtitle))
    if len(figs) == 1:
        out.append(r"\begin{center}\includegraphics[width=\linewidth,height=.78\textheight,keepaspectratio]{%s}\end{center}" % figs[0])
    else:
        out.append(r"\begin{columns}[onlytextwidth,c]")
        for f in figs:
            out.append(r"\column{%.2f\linewidth}" % (0.98 / len(figs)))
            out.append(r"\includegraphics[width=\linewidth,height=.72\textheight,keepaspectratio]{%s}" % f)
        out.append(r"\end{columns}")
    out.append(r"\end{frame}")
    return "\n".join(out) + "\n"


def build_body(pres, exp, runs, reaper_runs, figdir, out_base, shot):
    conc = out_base / "concentration_analysis"
    dec = out_base / "decision_analysis"
    shot_name = f"shot_{shot:03d}"
    body = []

    # Maze
    body.append(r"\section{Maze}" + "\n")
    body.append(frame("Optimal path to the goal", [stage(conc / "optimal_path.png", "optimal_path.png", figdir)]))
    zones = maze_zones_png(pres, exp.get("defaults", {}))
    body.append(frame("Decision zones", [stage(zones, "maze_decision_zones.png", figdir)]))

    # Junction decisions: left = per-junction decisions, right = success vs birth time
    body.append(r"\section{Junction decisions}" + "\n")
    for c in runs:
        rid = c["run_id"]
        body.append(frame(
            describe(c["params"]),
            [stage(dec / rid / "particle_decision_average_vs_junction.png", f"{rid}_decisions.png", figdir),
             stage(dec / rid / "success_vs_birth_time.png", f"{rid}_success_vs_birth.png", figdir)],
            subtitle=rid,
        ))

    # Concentration profiles
    def conc_section(title, rs):
        body.append(r"\section{%s}" % esc(title) + "\n")
        for c in rs:
            rid = c["run_id"]
            body.append(frame(
                describe(c["params"]),
                [stage(conc / rid / f"{shot_name}.png", f"{rid}_conc_{shot_name}.png", figdir)],
                subtitle=f"{rid}, example {shot_name}",
            ))

    conc_section("Concentration profiles: emission rate", runs)
    if reaper_runs:
        conc_section("Concentration profiles: removal delay (grim reaper)", reaper_runs)

    # Optional exit times
    if pres.get("exit_time"):
        et = out_base / "exit_time"
        body.append(r"\section{Exit times}" + "\n")
        body.append(frame("Exit-time histograms", [stage(et / "exit_time_hist.png", "exit_time_hist.png", figdir)]))
        for c in runs:
            rid = c["run_id"]
            body.append(frame(describe(c["params"]), [stage(et / f"{rid}_exit_vs_spawn.png", f"{rid}_exit_vs_spawn.png", figdir)], subtitle=rid))
    return "\n".join(b for b in body if b)


def build_main(pres):
    inst = r"\institute{%s}" % esc(pres["institute"]) if pres.get("institute") else ""
    date = esc(pres["date"]) if pres.get("date") else r"\today"
    return "\n".join([
        "% Generated by scripts/build_presentation.py -- edit the presentation TOML, not this file.",
        "% !TeX program = lualatex",
        r"\documentclass[english,accentcolor=9c]{tudabeamer}",
        r"\usepackage[english]{babel}",
        r"\usepackage[autostyle]{csquotes}",
        r"\title{%s}" % esc(pres.get("title", "Droplet maze simulations")),
        r"\subtitle{%s}" % esc(pres.get("subtitle", "")),
        r"\author{%s}" % esc(pres.get("author", "Eric Sebastian Höfling")),
        inst,
        r"\date{%s}" % date,
        r"\AtBeginSection{\sectionpage}",
        r"\begin{document}",
        r"\maketitle",
        r"\tableofcontents",
        r"\input{body}",
        r"\end{document}",
        "",
    ])


COMPILE_SH = """#!/bin/sh
# Compile with a prebuilt TeX Live docker image (no local LaTeX needed). Two runs for the table of contents.
# The full image contains tudabeamer (tuda-ci) but is several GB; pull it once.
docker run --rm -v "$(pwd)":/work -w /work texlive/texlive:latest \\
  sh -c "lualatex -interaction=nonstopmode main.tex && lualatex -interaction=nonstopmode main.tex"
"""


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "presentation" / "rate_sweep.toml")
    ap.add_argument("--experiment", type=Path, help="override 'experiment' of the presentation TOML (selects series + maze)")
    ap.add_argument("--out-dir", type=Path, help="default: <output_root>/<series>/presentation")
    ap.add_argument("--regenerate", action="store_true", help="run all analysis scripts for the selected runs first")
    a = ap.parse_args()

    pres = load_toml(a.config)["presentation"]
    exp_path = absr(a.experiment or pres["experiment"])
    exp = load_toml(exp_path)
    series = exp["series"]
    out_base = absr(series.get("output_root", "output")) / series["name"]

    configs = expand_configs(exp)
    n_regimes = len(exp["regimes"])
    runs = sort_runs(select(configs, pres.get("runs", []), n_regimes), pres.get("sort_by", "emission_rate"))
    reaper_runs = sort_runs(select(configs, pres.get("reaper_delay_runs", []), n_regimes), pres.get("reaper_sort_by", "grim_reaper_delay"))
    if not runs:
        sys.exit("No 'runs' selected in the presentation TOML.")
    shot = int(pres.get("concentration_shot", 0))

    if a.regenerate:
        ids = list(dict.fromkeys(c["run_id"] for c in runs + reaper_runs))
        regenerate(exp_path, ids, shot, bool(pres.get("exit_time")))

    out_dir = absr(a.out_dir) if a.out_dir else out_base / "presentation"
    figdir = out_dir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    (out_dir / "body.tex").write_text(build_body(pres, exp, runs, reaper_runs, figdir, out_base, shot), encoding="utf-8")
    (out_dir / "main.tex").write_text(build_main(pres), encoding="utf-8")
    sh = out_dir / "compile.sh"
    sh.write_text(COMPILE_SH)
    sh.chmod(0o755)

    print(f"\nPresentation written to {out_dir}")
    print(f"  runs: {', '.join(c['run_id'] for c in runs)}")
    if reaper_runs:
        print(f"  reaper-delay runs: {', '.join(c['run_id'] for c in reaper_runs)}")
    print("  compile: cd there && ./compile.sh   (or upload the folder to Overleaf/ShareLaTeX)")


if __name__ == "__main__":
    main()
