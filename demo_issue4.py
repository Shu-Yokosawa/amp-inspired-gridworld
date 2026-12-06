"""Compare LLM recovery with BFS and no retry on the same forced failure."""
import argparse
from collections.abc import Callable
from dataclasses import asdict
import json
import os
from statistics import mean
from time import monotonic

from demo_issue3 import delivered, plan_bytes, recovery_plan
from gridworld import Action, Gridworld, HEIGHT, Result, State, Status, WIDTH, straight_plan
from harness import PlanError, Run, json_default, run
from llm_planner import MAX_TIMEOUT_SECONDS, OpenAIPlanner, PlannerError

MAX_CALLS = 3
INJECTED = (3, 2)
BOARDS = {
    "A": frozenset({(3, 0), (3, 3), (3, 4)}),
    "B": frozenset({(3, 0), (3, 1), (3, 4)}),
}


def _require_delivery(plan: tuple[Action, ...], preview: Result) -> None:
    # Preview even a syntactically valid command sequence, but don't mutate the
    # held-box state if the plan would move partway, re-pick or drop elsewhere.
    if (plan[-1].kind != "drop" or any(a.kind != "move" for a in plan[:-1])
            or not delivered(preview.state)):
        raise PlanError("recovery must move the held box and drop it once at the goal")


def _feedback(attempt: Run) -> dict:
    result = attempt.execution or attempt.preview
    if attempt.plan_error:
        return {"status": "REJECTED", "reason": attempt.plan_error}
    if result is None:
        return {"status": "NO_RESULT"}
    return {
        "status": result.status.value,
        "reason": result.reason,
        "phase": "execution" if attempt.execution else "preview",
        "action": asdict(attempt.plan[result.failed_at]) if result.failed_at is not None else None,
    }


def trial(board: str, method: str, planner: Callable[[dict], bytes] | None = None) -> dict:
    if method not in {"no_replan", "bfs", "llm"} or (method == "llm" and planner is None):
        raise ValueError("unknown method or missing LLM adapter")
    world = Gridworld(State(obstacles=BOARDS[board]))
    first = run(
        world, lambda _: plan_bytes(straight_plan()),
        before_execute=lambda live: live.inject_obstacle_once(INJECTED),
    )
    result = first.execution
    obstacle_stop = (
        result is not None and result.status is Status.BLOCKED
        and result.reason == "obstacle" and result.state.carrying
    )
    fixed_failure = _feedback(first)
    attempts = []
    last = first
    if obstacle_stop and method == "bfs":
        last = run(world, recovery_plan, validate_preview=_require_delivery)
        attempts.append({"run": asdict(last)})
    elif obstacle_stop and planner is not None and method == "llm":
        feedback = None
        for call in range(1, MAX_CALLS + 1):
            elapsed_ms = 0.0

            def propose(observed: State) -> bytes:
                nonlocal elapsed_ms
                # Actual snapshot from this world, not from a new Gridworld.
                request = {
                    "width": WIDTH, "height": HEIGHT,
                    "observation": json.loads(json.dumps(asdict(observed), default=json_default)),
                    "initial_failure": fixed_failure, "last_attempt": feedback,
                }
                started = monotonic()
                try:
                    return planner(request)
                finally:
                    elapsed_ms = (monotonic() - started) * 1000

            try:
                last = run(world, propose, validate_preview=_require_delivery)
            except PlannerError as error:
                # OpenAIPlanner exposes only fixed classifications.
                feedback = {"status": "MODEL_ERROR", "reason": str(error)}
                attempts.append({"call": call, "latency_ms": round(elapsed_ms, 3),
                                 "observation": asdict(world.observe()), "error": str(error)})
                if str(error) in {"missing_api_key", "provider_http_error", "worker_unavailable"}:
                    break
                continue
            attempts.append({"call": call, "latency_ms": round(elapsed_ms, 3), "run": asdict(last)})
            if last.execution and last.execution.status is Status.OK and delivered(world.observe()):
                break
            feedback = _feedback(last)

    final_state = world.observe()
    success = bool(last.execution and last.execution.status is Status.OK and delivered(final_state))
    return {
        "type": "trial", "board": board, "method": method, "initial": asdict(first),
        "attempts": attempts, "final_state": asdict(final_state),
        "initial_obstacle_stop": obstacle_stop,
        "success": success, "recovered": bool(obstacle_stop and attempts and success),
        "model_calls": sum("call" in attempt for attempt in attempts),
        "model_latency_ms": round(sum(a.get("latency_ms", 0) for a in attempts), 3),
    }


def summarize(rows: list[dict]) -> dict:
    stops = sum(row["initial_obstacle_stop"] for row in rows)
    recoveries = sum(row["recovered"] for row in rows)
    latencies = [a["latency_ms"] for row in rows for a in row["attempts"] if "call" in a]
    return {
        "trials": len(rows), "initial_obstacle_stops": stops, "recoveries": recoveries,
        "recovery_rate": recoveries / stops if stops else None,
        "model_calls": len(latencies),
        "mean_model_latency_ms": round(mean(latencies), 3) if latencies else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", help="explicit Chat Completions model ID; may incur API charges")
    mode.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--board", choices=("A", "B", "both"), default="A")
    parser.add_argument("--timeout", type=float, default=20.0, help="seconds per generation call")
    args = parser.parse_args()
    if not 0 < args.timeout <= MAX_TIMEOUT_SECONDS:
        parser.error("--timeout must be in (0, 120] seconds")
    if args.model is not None and (not args.model or not os.environ.get("OPENAI_API_KEY")):
        parser.error("--model and OPENAI_API_KEY must be nonempty for a live run")
    planner = OpenAIPlanner(args.model, args.timeout) if args.model is not None else None
    methods = ("no_replan", "bfs", "llm") if planner else ("no_replan", "bfs")
    rows: dict[str, list[dict]] = {method: [] for method in methods}
    boards = tuple(BOARDS) if args.board == "both" else (args.board,)
    for board in boards:
        for method in methods:
            row = trial(board, method, planner if method == "llm" else None)
            rows[method].append(row)
            print(json.dumps(row, default=json_default))
    summaries = {method: summarize(values) for method, values in rows.items()}
    print(json.dumps({
        "type": "summary", "model": args.model,
        "timeout_seconds": args.timeout if planner else None,
        "max_calls_per_episode": MAX_CALLS if planner else None, "methods": summaries,
    }))
    return 1 if planner and not summaries["llm"]["recoveries"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
