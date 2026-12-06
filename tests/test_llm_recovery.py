import copy
import json
import subprocess
import unittest
from unittest.mock import Mock, patch

from demo_issue4 import summarize, trial
from llm_planner import MAX_RESPONSE_BYTES, OpenAIPlanner, PlannerError, _worker

# Scripted test doubles, not model output or a fallback in the application.
UP = b"move(2,1)\nmove(3,1)\nmove(4,1)\nmove(5,1)\nmove(5,2)\ndrop()"
DOWN = b"move(2,3)\nmove(3,3)\nmove(4,3)\nmove(5,3)\nmove(5,2)\ndrop()"


class RecoveryTests(unittest.TestCase):
    def test_opposite_routes_recover_from_same_stop_without_bfs(self):
        for board, route, crossing in (("A", UP, (3, 1)), ("B", DOWN, (3, 3))):
            with self.subTest(board=board), patch(
                "demo_issue4.recovery_plan", side_effect=AssertionError("BFS fallback")
            ):
                planner = Mock(return_value=route)
                result = trial(board, "llm", planner)
                observed = planner.call_args.args[0]
                self.assertEqual(observed["initial_failure"]["action"]["target"], (3, 2))
                self.assertEqual(observed["observation"]["gripper"], [2, 2])
                self.assertTrue(observed["observation"]["carrying"])
                self.assertIn([3, 2], observed["observation"]["obstacles"])
                self.assertNotIn(list(crossing), observed["observation"]["obstacles"])
                self.assertIsNone(observed["last_attempt"])
                self.assertTrue(result["recovered"])
                self.assertEqual(result["model_calls"], 1)
                self.assertEqual(result["final_state"]["box"], (5, 2))
                self.assertFalse(result["final_state"]["carrying"])
                self.assertIn(crossing, [
                    action["target"] for action in result["attempts"][0]["run"]["plan"]
                ])

    def test_crossed_detour_is_rejected_before_mutation_and_retried(self):
        requests = []
        choices = iter((UP, DOWN))

        def planner(request):
            requests.append(copy.deepcopy(request))
            return next(choices)

        result = trial("B", "llm", planner)
        self.assertEqual(requests[0]["observation"], requests[1]["observation"])
        self.assertEqual(requests[1]["last_attempt"]["status"], "BLOCKED")
        self.assertEqual(requests[1]["last_attempt"]["phase"], "preview")
        self.assertIsNone(result["attempts"][0]["run"]["execution"])
        self.assertTrue(result["recovered"])
        self.assertEqual(summarize([result])["model_calls"], 2)

    def test_reject_partial_early_drop_and_non_commands_without_bfs(self):
        planner = Mock(side_effect=[b"move(2,1)", b"drop()", b"import os"])
        result = trial("A", "llm", planner)
        self.assertEqual(planner.call_count, 3)
        self.assertTrue(all(a["run"]["plan_error"] for a in result["attempts"]))
        self.assertEqual(result["final_state"]["box"], (2, 2))
        self.assertTrue(result["final_state"]["carrying"])
        self.assertFalse(result["recovered"])

    def test_transport_timeout_counts_and_never_retries_past_limit(self):
        planner = Mock(side_effect=PlannerError("timeout"))
        result = trial("A", "llm", planner)
        self.assertEqual(planner.call_count, 3)
        self.assertEqual([a["error"] for a in result["attempts"]], ["timeout"] * 3)
        self.assertTrue(result["final_state"]["carrying"])
        self.assertEqual(summarize([result])["recovery_rate"], 0)

    def test_first_plan_success_never_counts_as_recovery(self):
        planner = Mock()
        with patch("demo_issue4.INJECTED", (0, 0)):
            result = trial("A", "llm", planner)
        planner.assert_not_called()
        self.assertTrue(result["success"])
        self.assertFalse(result["recovered"])
        self.assertFalse(result["initial_obstacle_stop"])
        self.assertIsNone(summarize([result])["recovery_rate"])

    def test_baselines_and_denominator(self):
        for board in ("A", "B"):
            control = trial(board, "no_replan")
            bfs = trial(board, "bfs")
            self.assertFalse(control["recovered"])
            self.assertTrue(bfs["recovered"])
            self.assertEqual(bfs["model_calls"], 0)
        self.assertIsNone(summarize([])["recovery_rate"])


class OpenAIAdapterTests(unittest.TestCase):
    @patch.dict("os.environ", {"OPENAI_API_KEY": "test-key", "UNRELATED_SECRET": "omitted"})
    @patch("llm_planner.subprocess.run")
    def test_key_is_only_in_host_worker_env_and_timeout_is_set(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, stdout=UP)
        self.assertEqual(OpenAIPlanner("test-model", 2.5)({"observation": {}}), UP)
        kwargs = run.call_args.kwargs
        self.assertEqual(kwargs["timeout"], 2.5)
        self.assertEqual(kwargs["env"], {"OPENAI_API_KEY": "test-key"})
        self.assertNotIn(b"test-key", kwargs["input"])
        self.assertNotIn("test-key", run.call_args.args[0])
        self.assertEqual(json.loads(kwargs["input"])["model"], "test-model")

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"})
    @patch("llm_planner.subprocess.run", side_effect=subprocess.TimeoutExpired([], 0.1))
    def test_sanitize_worker_timeout(self, run):
        with self.assertRaisesRegex(PlannerError, "^timeout$"):
            OpenAIPlanner("test-model", 0.1)({})

    @patch("llm_planner.http.client.HTTPSConnection")
    def test_worker_endpoint_and_response_contract(self, connect):
        connection = connect.return_value
        response = connection.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps({"choices": [{
            "finish_reason": "stop", "message": {"content": UP.decode()},
        }]}).encode()
        self.assertEqual(_worker(b"{}", "test-key"), UP)
        self.assertEqual(connect.call_args.args, ("api.openai.com",))
        self.assertEqual(connection.request.call_args.args, ("POST", "/v1/chat/completions"))
        response.read.assert_called_once_with(MAX_RESPONSE_BYTES + 1)
        connection.close.assert_called_once()
        response.read.return_value = b"x" * (MAX_RESPONSE_BYTES + 1)
        with self.assertRaisesRegex(PlannerError, "^response$"):
            _worker(b"{}", "test-key")
        response.status = 307
        with self.assertRaisesRegex(PlannerError, "^http$"):
            _worker(b"{}", "test-key")

    @patch.dict("os.environ", {}, clear=True)
    @patch("llm_planner.subprocess.run")
    def test_key_missing_does_not_start_worker(self, run):
        with self.assertRaisesRegex(PlannerError, "^missing_api_key$"):
            OpenAIPlanner("test-model")({})
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
