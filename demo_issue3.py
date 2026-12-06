"""Compare stopping and replanning in the same deterministic gridworld fixture."""
import argparse
import json
import random
from collections import deque
from dataclasses import asdict
from typing import Iterable

from gridworld import Action, Cell, Gridworld, State, Status, in_bounds, straight_plan
from harness import Run, json_default, run

METHODS = ("no_replan", "replan")


def plan_bytes(actions: Iterable[Action]) -> bytes:
    return "\n".join(
        f"move{action.target}" if action.kind == "move" else f"{action.kind}()"
        for action in actions
    ).encode("ascii")


def recovery_plan(state: State) -> bytes:
    """Find a shortest detour from the observed held-box state."""
    if not state.carrying:
        return b""
    queue = deque([(state.gripper, ())])
    seen = {state.gripper}
    while queue:
        cell, path = queue.popleft()
        if cell == state.goal:
            return plan_bytes((*[Action("move", target) for target in path], Action("drop")))
        x, y = cell
        for neighbor in ((x, y - 1), (x + 1, y), (x, y + 1), (x - 1, y)):
            if neighbor not in seen and in_bounds(neighbor) and neighbor not in state.obstacles:
                seen.add(neighbor)
                queue.append((neighbor, (*path, neighbor)))
    return b""


def delivered(state: State) -> bool:
    return state.box == state.goal and not state.carrying


def trial_record(seed: int, trial: int, method: str, obstacle: Cell) -> dict:
    world = Gridworld()
    attempts: list[Run] = [
        run(
            world, lambda _: plan_bytes(straight_plan()),
            before_execute=lambda live: live.inject_obstacle_once(obstacle),
        )
    ]
    first = attempts[0].execution
    failed = first is not None and first.status is not Status.OK
    obstacle_stop = (
        failed and first.status is Status.BLOCKED and first.reason == "obstacle"
    )
    if method == "replan" and obstacle_stop:
        # No reset, reinjection, or second pickup. run() observes this live world again.
        attempts.append(run(world, recovery_plan))

    final_state = world.observe()
    last = attempts[-1].execution
    success = last is not None and last.status is Status.OK and delivered(final_state)
    return {
        "type": "trial",
        "seed": seed,
        "trial": trial,
        "method": method,
        "obstacle": obstacle,
        "attempts": [asdict(attempt) for attempt in attempts],
        "final_state": asdict(final_state),
        "initial_execution_failed": failed,
        "success": success,
        "recovered": bool(obstacle_stop and len(attempts) == 2 and success),
    }


def summarize(records: list[dict]) -> dict:
    successes = sum(record["success"] for record in records)
    failures = sum(record["initial_execution_failed"] for record in records)
    recovered = sum(record["recovered"] for record in records)
    return {
        "trials": len(records),
        "successes": successes,
        "initial_execution_failures": failures,
        "recoveries": recovered,
        "success_rate": successes / len(records) if records else None,
        "recovery_rate": recovered / failures if failures else None,
    }


def comparison(seed: int, trials: int) -> Iterable[dict]:
    rng = random.Random(seed)
    rows: dict[str, list[dict]] = {method: [] for method in METHODS}
    for trial in range(1, trials + 1):
        obstacle = (rng.choice((2, 3, 4)), 2)
        for method in METHODS:
            record = trial_record(seed, trial, method, obstacle)
            rows[method].append(record)
            yield record
    yield {
        "type": "summary",
        "seed": seed,
        "methods": {method: summarize(records) for method, records in rows.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trials", type=int, default=1, help="number of paired trials")
    args = parser.parse_args()
    if not 1 <= args.trials <= 1000:
        parser.error("--trials must be between 1 and 1000")
    for row in comparison(args.seed, args.trials):
        print(json.dumps(row, default=json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
