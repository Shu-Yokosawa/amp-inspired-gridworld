import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from gridworld import Gridworld, State, Status, straight_plan
from harness import MAX_ACTIONS, MAX_PLAN_BYTES, PlanError, parse_plan, run
from run_isolated import WORKER_TIMEOUT, create_args, invoke_worker

STRAIGHT = b"pick()\nmove(2, 2)\nmove(3, 2)\nmove(4, 2)\nmove(5, 2)\ndrop()\n"


class ParserTests(unittest.TestCase):
    def test_returns_replayable_exact_plan(self):
        plan = parse_plan(STRAIGHT)
        self.assertIsInstance(plan, tuple)
        self.assertEqual(plan, straight_plan())

    def test_rejects_other_syntax_and_argument_forms(self):
        rejected = (
            b"import os", b"obj.pick()", b"for x in []: pick()", b"if True: pick()",
            b"pick(1)", b"move(x=1, y=2)", b"move(True, 2)", b"move(-1, 2)",
            b"move(1.0, 2)", b"move(1 + 1, 2)", b"move(*(2, 2))", b"unknown()",
            b"pick(\x00)", "ｍｏｖｅ(2, 2)".encode(),
        )
        for data in rejected:
            with self.subTest(data=data), self.assertRaises(PlanError):
                parse_plan(data)

    def test_enforces_byte_and_action_limits(self):
        exact_bytes = b"pick() #" + b" " * (MAX_PLAN_BYTES - len(b"pick() #"))
        self.assertEqual(len(parse_plan(exact_bytes)), 1)
        self.assertEqual(len(parse_plan(b"pick()\n" * MAX_ACTIONS)), MAX_ACTIONS)
        for data in (b"", b" # nothing", exact_bytes + b" ", b"pick()\n" * (MAX_ACTIONS + 1)):
            with self.subTest(length=len(data)), self.assertRaises(PlanError):
                parse_plan(data)


class HarnessTests(unittest.TestCase):
    def test_observe_plan_preview_execute_actual_delivery(self):
        world = Gridworld()
        observations = []

        def planner(observation):
            observations.append(observation)
            return STRAIGHT

        result = run(world, planner)
        self.assertEqual(observations, [State()])
        self.assertEqual(result.preview.status, Status.OK)
        self.assertEqual(result.execution.status, Status.OK)
        self.assertEqual(world.observe().box, world.observe().goal)
        self.assertFalse(world.observe().carrying)

    def test_blocked_execution_preserves_progress_and_box(self):
        world = Gridworld()
        result = run(world, lambda _: STRAIGHT, before_execute=lambda w: w.inject_obstacle_once((3, 2)))
        self.assertEqual(result.preview.status, Status.OK)
        self.assertEqual(result.execution.status, Status.BLOCKED)
        self.assertEqual(result.execution.failed_at, 2)
        self.assertEqual(result.execution.state, world.observe())
        self.assertEqual(world.observe().box, (2, 2))
        self.assertTrue(world.observe().carrying)

    def test_parse_error_does_not_execute(self):
        world = Gridworld()
        result = run(world, lambda _: b"pick()\nimport os")
        self.assertIsNotNone(result.plan_error)
        self.assertIsNone(result.preview)
        self.assertIsNone(result.execution)
        self.assertEqual(world.observe(), State())

    def test_preview_failure_does_not_change_state_or_call_fixture(self):
        world = Gridworld()
        result = run(world, lambda _: b"pick()\nmove(3, 2)",
                     before_execute=lambda _: self.fail("called after failed preview"))
        self.assertEqual(result.preview.status, Status.INVALID)
        self.assertIsNone(result.execution)
        self.assertEqual(world.observe(), State())

    def test_cli_reports_obstacle_stop(self):
        root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, "-B", "harness.py", "--inject-obstacle"],
            cwd=root, input=STRAIGHT, capture_output=True, timeout=5,
        )
        self.assertEqual(proc.returncode, 1, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["preview"]["status"], "OK")
        self.assertEqual(data["execution"]["status"], "BLOCKED")
        self.assertEqual(data["execution"]["state"]["box"], [2, 2])


class IsolationLauncherTests(unittest.TestCase):
    def test_isolation_flags_and_no_host_mount_or_environment_passthrough(self):
        argv = create_args("test-gridworld", True)
        for key, value in (("--network", "none"), ("--cap-drop", "ALL"),
                           ("--user", "65534:65534"), ("--pids-limit", "32")):
            self.assertEqual(argv[argv.index(key) + 1], value)
        self.assertIn("--read-only", argv)
        self.assertIn("--pull=never", argv)
        self.assertIn("no-new-privileges", argv)
        self.assertTrue({"--mount", "-v", "--volume", "-e", "--env", "--env-file"}.isdisjoint(argv))
        self.assertEqual(argv[-1], "--inject-obstacle")

    @patch("run_isolated.subprocess.run")
    def test_real_exit_code_and_cleanup(self, subprocess_run):
        subprocess_run.side_effect = [
            subprocess.CompletedProcess([], 0),
            subprocess.CompletedProcess([], 1),
            subprocess.CompletedProcess([], 0),
        ]
        self.assertEqual(invoke_worker(STRAIGHT, True), 1)
        started = subprocess_run.call_args_list[1]
        self.assertEqual(started.kwargs["timeout"], WORKER_TIMEOUT)
        self.assertEqual(started.kwargs["input"], STRAIGHT)
        self.assertEqual(subprocess_run.call_args.args[0],
                         ["docker", "rm", "-f", started.args[0][-1]])

    @patch("run_isolated.subprocess.run")
    def test_timeout_cleans_up_and_does_not_fall_back(self, subprocess_run):
        subprocess_run.side_effect = [
            subprocess.CompletedProcess([], 0),
            subprocess.TimeoutExpired("docker start", WORKER_TIMEOUT),
            subprocess.CompletedProcess([], 0),
        ]
        with patch("run_isolated.sys.stderr"):
            self.assertEqual(invoke_worker(STRAIGHT, False), 124)
        self.assertEqual(subprocess_run.call_args.args[0][:3], ["docker", "rm", "-f"])
        self.assertEqual(subprocess_run.call_count, 3)


if __name__ == "__main__":
    unittest.main()
