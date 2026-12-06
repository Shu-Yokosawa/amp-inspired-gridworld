"""Issue #2: interpret a small command language, never execute Python input."""
import argparse
import ast
import json
import sys
from dataclasses import asdict, dataclass
from typing import Callable

from gridworld import Action, Gridworld, Result, State, Status

MAX_PLAN_BYTES = 4096
MAX_ACTIONS = 20


class PlanError(ValueError):
    """Input is outside the allowed plan language or its limits."""


def parse_plan(source: bytes) -> tuple[Action, ...]:
    if len(source) > MAX_PLAN_BYTES:
        raise PlanError("plan exceeds 4096 bytes")
    try:
        statements = ast.parse(source.decode("ascii"), mode="exec").body
    except (UnicodeDecodeError, SyntaxError, ValueError, RecursionError):
        raise PlanError("invalid plan syntax; use ASCII commands") from None
    if not 1 <= len(statements) <= MAX_ACTIONS:
        raise PlanError("plan must contain 1 to 20 commands")
    actions = []
    for stmt in statements:
        call = stmt.value if isinstance(stmt, ast.Expr) else None
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            raise PlanError("only direct command calls are allowed")
        name = call.func.id
        if call.keywords:
            raise PlanError("keyword arguments are not allowed")
        if name in {"pick", "drop"} and not call.args:
            actions.append(Action(name))
        elif name == "move" and len(call.args) == 2 and all(
            isinstance(arg, ast.Constant) and type(arg.value) is int for arg in call.args
        ):
            actions.append(Action(name, (call.args[0].value, call.args[1].value)))
        else:
            raise PlanError("use only pick(), move(x, y), or drop() with nonnegative integer literals")
    return tuple(actions)


@dataclass(frozen=True)
class Run:
    observation: State
    plan: tuple[Action, ...] = ()
    preview: Result | None = None
    execution: Result | None = None
    plan_error: str | None = None


def run(
    world: Gridworld,
    planner: Callable[[State], bytes],
    *,
    before_execute: Callable[[Gridworld], None] | None = None,
    validate_preview: Callable[[tuple[Action, ...], Result], None] | None = None,
) -> Run:
    """Call a trusted planner adapter; only its returned bytes are untrusted."""
    observation = world.observe()
    try:
        plan = parse_plan(planner(observation))
    except PlanError as error:
        return Run(observation, plan_error=str(error))
    preview = world.preview(plan)
    if preview.status is not Status.OK:
        return Run(observation, plan, preview)
    if validate_preview is not None:
        try:
            validate_preview(plan, preview)
        except PlanError as error:
            return Run(observation, plan, preview, plan_error=str(error))
    if before_execute is not None:
        before_execute(world)
    return Run(observation, plan, preview, world.execute(plan))


def json_default(value: object) -> object:
    if isinstance(value, frozenset):
        return sorted(value)
    raise TypeError(f"Cannot encode {type(value).__name__}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inject-obstacle", action="store_true",
                        help="test fixture: add an obstacle at (3,2) after preview")
    args = parser.parse_args()
    data = sys.stdin.buffer.read(MAX_PLAN_BYTES + 1)
    world = Gridworld()
    outcome = run(
        world, lambda _: data,
        before_execute=(lambda w: w.inject_obstacle_once((3, 2))) if args.inject_obstacle else None,
    )
    print(json.dumps(asdict(outcome), default=json_default))
    if outcome.plan_error:
        return 2
    if outcome.execution is None or outcome.execution.status is not Status.OK:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
