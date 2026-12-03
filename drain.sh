#!/usr/bin/env bash
# drain.sh: run as eric (NO sudo) on debian-server. Usage: ./drain.sh [-n]   (-n = dry run)
set -euo pipefail
SERIES=ran_size_to_droplet_experiment_long_duration
DATA=/mnt/data/1_simulation_data
OUT=/mnt/data/1_simulation_output
REMOTE=eric@192.168.10.22:/mnt/storage/droplet_sims
DRY=${1:-}

FIN=$(mktemp); trap 'rm -f "$FIN"' EXIT
# a shot counts as finished once its run wrote exit_times.txt
find "$OUT/$SERIES" -mindepth 3 -maxdepth 3 -name exit_times.txt -printf '%h\n' \
  | sed "s|^$OUT/||" | sort > "$FIN"
echo "$(wc -l < "$FIN") finished shots"

ssh -o BatchMode=yes eric@192.168.10.22 "mkdir -p /mnt/storage/droplet_sims/data /mnt/storage/droplet_sims/output"

while read -r rel; do                      # rel = <series>/<run_id>/shot_NNN
  for pair in "data:$DATA" "output:$OUT"; do   # output last: exit_times.txt is the "done" marker
    t=${pair%%:*}; base=${pair#*:}
    [ -d "$base/$rel" ] || continue
    rsync -aR $DRY --partial --remove-source-files "$base/./$rel" "$REMOTE/$t/"
    [ -z "$DRY" ] && rmdir "$base/$rel" 2>/dev/null || true
  done
  echo "[OK] $rel"
done < "$FIN"
df -h /mnt/data
