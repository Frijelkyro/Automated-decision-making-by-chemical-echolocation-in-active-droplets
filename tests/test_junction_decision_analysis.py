import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import junction_decision_analysis as analysis


class JunctionDecisionAnalysisTests(unittest.TestCase):
    def test_first_decision_mask_uses_earliest_step_per_particle_and_junction(self):
        events = {
            "pid": np.array([4, 2, 4, 4, 2]),
            "jlab": np.array(["J1", "J1", "J1", "J2", "J1"]),
            "step": np.array([8, 9, 3, 1, 2]),
        }
        keep = np.array([True, True, True, True, False])

        first = analysis.first_decision_mask(events, keep)

        np.testing.assert_array_equal(first, [False, True, True, True, False])

    def test_wilson_interval_contains_observed_fraction_at_boundaries(self):
        for successes, trials in ((0, 30), (30, 30)):
            with self.subTest(successes=successes):
                lower, upper = analysis.wilson_ci(successes, trials)
                proportion = successes / trials
                self.assertLessEqual(lower, proportion)
                self.assertGreaterEqual(upper, proportion)

    def test_evaluation_uses_first_decisions_unless_all_decisions_requested(self):
        events = {
            "pid": np.array([0, 0, 0]),
            "jlab": np.array(["J1", "J1", "J1"]),
            "step": np.array([2, 1, 3]),
            "time": np.array([np.nan, np.nan, np.nan]),
            "dec": np.array([0, 1, 0]),
        }
        meta = {
            "exists": False,
            "birth_times": None,
            "spawned": None,
            "exited": None,
        }
        spec = analysis.ShotSpec(
            regime="demo",
            run_id="demo_c0000",
            config_index=0,
            shot=0,
            grid={"rate": 0.05},
            params={},
            out_dir=Path("."),
            data_dir=Path("."),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            for all_decisions, expected_events, expected_reentries, expected_sum in (
                (False, 1, 2, 1.0),
                (True, 3, 0, 1.0),
            ):
                with self.subTest(all_decisions=all_decisions):
                    output_dir = Path(temp_dir) / str(all_decisions)
                    args = argparse.Namespace(
                        all_decisions=all_decisions,
                        audit_all_junctions=False,
                        dpi=80,
                    )
                    with (
                        patch.object(analysis, "load_decision_data", return_value=(events, [])),
                        patch.object(analysis, "checkpoint_meta", return_value=meta),
                        patch.object(analysis, "shot_particle_eligibility", return_value=(None, [])),
                        patch.object(analysis, "plot_particle_decisions") as plot,
                    ):
                        summary = analysis.evaluate_configuration(
                            run_id=spec.run_id,
                            specs=[spec],
                            files_by_shot={spec.name: [Path("decisions_0.npz")]},
                            args=args,
                            root=Path(temp_dir),
                            series_name="demo",
                            config_dir=output_dir,
                            expected_pairs_by_shot=None,
                        )

                    self.assertEqual(summary["recorded_events_used"], expected_events)
                    self.assertEqual(
                        summary["reentry_events_discarded"], expected_reentries
                    )
                    self.assertEqual(plot.call_args.kwargs["sums"][(0, "J1")], expected_sum)
                    saved = json.loads(
                        (output_dir / "decision_audit_summary.json").read_text()
                    )
                    self.assertEqual(
                        saved["reentry_events_discarded"], expected_reentries
                    )
                    if not all_decisions:
                        self.assertEqual(summary["duplicate_pairs"], 0)


if __name__ == "__main__":
    unittest.main()
