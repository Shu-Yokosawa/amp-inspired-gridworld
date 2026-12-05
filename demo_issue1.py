"""Run the issue #1 acceptance case and emit JSON Lines."""
import json
from dataclasses import asdict

from gridworld import Gridworld, Result, Status, straight_plan


def emit(event: str, result: Result) -> None:
    data = asdict(result)
    data["state"]["obstacles"] = sorted(result.state.obstacles)
    print(json.dumps({"event": event, **data}))


def main() -> int:
    world = Gridworld()
    plan = straight_plan()
    preview = world.preview(plan)
    emit("preview", preview)
    if not (
        preview.status is Status.OK
        and preview.state.box == preview.state.goal
        and not preview.state.carrying
    ):
        return 1
    world.inject_obstacle_once((3, 2))
    execution = world.execute(plan)
    emit("execute", execution)
    return 0 if (
        execution.status is Status.BLOCKED
        and execution.state.gripper == execution.state.box == (2, 2)
        and execution.state.carrying
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
