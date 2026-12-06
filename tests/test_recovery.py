import json
import subprocess
import sys
import unittest
from pathlib import Path

from demo_issue3 import comparison, delivered, summarize
from gridworld import State

ROOT = Path(__file__).resolve().parents[1]


class RecoveryTests(unittest.TestCase):
    def test_same_obstacle_then_resume_with_the_box(self):
        baseline, recovery, summary = list(comparison(0, 1))
        self.assertEqual(baseline["obstacle"], (3, 2))
        self.assertEqual(baseline["obstacle"], recovery["obstacle"])
        self.assertEqual(len(baseline["attempts"]), 1)
        self.assertEqual(len(recovery["attempts"]), 2)
        initial, second = recovery["attempts"]
        self.assertEqual(initial, baseline["attempts"][0])
        self.assertEqual(initial["observation"]["obstacles"], frozenset())
        self.assertEqual(initial["preview"]["status"], "OK")
        self.assertEqual(initial["execution"]["status"], "BLOCKED")
        stopped = initial["execution"]["state"]
        self.assertEqual(stopped["gripper"], (2, 2))
        self.assertEqual(stopped["box"], (2, 2))
        self.assertTrue(stopped["carrying"])
        self.assertEqual(stopped["obstacles"], frozenset({(3, 2)}))
        self.assertEqual(second["observation"], stopped)
        self.assertEqual(baseline["final_state"], stopped)
        self.assertNotIn("pick", {action["kind"] for action in second["plan"]})
        self.assertEqual(second["plan"][-1]["kind"], "drop")
        self.assertEqual(recovery["final_state"]["box"], (5, 2))
        self.assertFalse(recovery["final_state"]["carrying"])
        self.assertTrue(recovery["recovered"])
        self.assertEqual(summary["methods"]["no_replan"]["recovery_rate"], 0)
        self.assertEqual(summary["methods"]["replan"]["recovery_rate"], 1)

    def test_seeded_pairing_and_determinism(self):
        results = list(comparison(42, 12))
        self.assertEqual(results, list(comparison(42, 12)))
        self.assertEqual({r["obstacle"] for r in results[:-1]}, {(2, 2), (3, 2), (4, 2)})
        for i in range(0, 24, 2):
            left, right = results[i:i + 2]
            self.assertEqual(left["trial"], right["trial"])
            self.assertEqual(left["obstacle"], right["obstacle"])
            self.assertFalse(left["success"])
            self.assertTrue(right["success"])

    def test_metrics_use_different_denominators(self):
        first_try = {"success": True, "initial_execution_failed": False, "recovered": False}
        rescued = {"success": True, "initial_execution_failed": True, "recovered": True}
        failed = {"success": False, "initial_execution_failed": True, "recovered": False}
        stats = summarize([first_try, rescued, failed])
        self.assertEqual(stats["success_rate"], 2 / 3)
        self.assertEqual(stats["recovery_rate"], 1 / 2)
        self.assertIsNone(summarize([first_try])["recovery_rate"])
        self.assertFalse(delivered(State()))
        self.assertFalse(delivered(State(box=(5, 2), carrying=True)))

    def test_cli_outputs_jsonl_without_external_services(self):
        process = subprocess.run(
            [sys.executable, "-B", "demo_issue3.py", "--seed", "0", "--trials", "1"],
            check=True, capture_output=True, text=True, cwd=ROOT, timeout=15,
        )
        self.assertEqual(process.stderr, "")
        baseline, recovery, summary = map(json.loads, process.stdout.splitlines())
        self.assertEqual(baseline["attempts"][0]["observation"]["obstacles"], [])
        self.assertEqual(recovery["attempts"][1]["observation"]["obstacles"], [[3, 2]])
        self.assertEqual(summary["type"], "summary")
        self.assertEqual(summary["methods"]["replan"]["success_rate"], 1.0)

    def test_cli_rejects_zero_trials(self):
        process = subprocess.run(
            [sys.executable, "-B", "demo_issue3.py", "--trials", "0"],
            capture_output=True, text=True, cwd=ROOT, timeout=15,
        )
        self.assertEqual(process.returncode, 2)
        self.assertEqual(process.stdout, "")


if __name__ == "__main__":
    unittest.main()
