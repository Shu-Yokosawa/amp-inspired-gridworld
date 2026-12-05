"""Deterministic 6 by 5 simulator for the issue #1 acceptance case."""
from dataclasses import dataclass, replace
from enum import Enum
from typing import Iterable

Cell = tuple[int, int]
WIDTH, HEIGHT = 6, 5


class Status(str, Enum):
    OK = "OK"
    BLOCKED = "BLOCKED"
    INVALID = "INVALID"


@dataclass(frozen=True)
class Action:
    kind: str
    target: Cell | None = None


@dataclass(frozen=True)
class State:
    gripper: Cell = (1, 2)
    box: Cell = (1, 2)
    goal: Cell = (5, 2)
    carrying: bool = False
    obstacles: frozenset[Cell] = frozenset()


@dataclass(frozen=True)
class Result:
    status: Status
    state: State
    failed_at: int | None = None  # zero-based index in the plan
    reason: str | None = None


def in_bounds(cell: Cell) -> bool:
    x, y = cell
    return 0 <= x < WIDTH and 0 <= y < HEIGHT


def step(state: State, action: Action) -> tuple[Status, State, str | None]:
    if action.kind == "move" and action.target is not None:
        target = action.target
        if not in_bounds(target):
            return Status.BLOCKED, state, "outside board"
        distance = sum(abs(a - b) for a, b in zip(state.gripper, target))
        if distance != 1:
            return Status.INVALID, state, "move must be one orthogonal cell"
        if target in state.obstacles:
            return Status.BLOCKED, state, "obstacle"
        return Status.OK, replace(
            state, gripper=target, box=target if state.carrying else state.box
        ), None
    if action.kind == "pick" and action.target is None:
        if state.carrying or state.gripper != state.box:
            return Status.INVALID, state, "box not available here"
        return Status.OK, replace(state, carrying=True), None
    if action.kind == "drop" and action.target is None:
        if not state.carrying:
            return Status.INVALID, state, "no box held"
        return Status.OK, replace(state, carrying=False), None
    return Status.INVALID, state, "unknown or malformed action"


def run_plan(state: State, plan: Iterable[Action]) -> Result:
    for index, action in enumerate(plan):
        status, new_state, reason = step(state, action)
        if status is not Status.OK:
            return Result(status, state, index, reason)
        state = new_state
    return Result(Status.OK, state)


class Gridworld:
    def __init__(self, initial: State = State()) -> None:
        self._state = initial
        self._injected = False

    def observe(self) -> State:
        return self._state

    def preview(self, plan: Iterable[Action]) -> Result:
        # Every transition creates an immutable snapshot; nothing is committed.
        return run_plan(self._state, plan)

    def execute(self, plan: Iterable[Action]) -> Result:
        result = run_plan(self._state, plan)
        self._state = result.state
        return result

    def inject_obstacle_once(self, cell: Cell) -> bool:
        if self._injected:
            return False
        if not in_bounds(cell) or cell in (
            self._state.gripper, self._state.box, self._state.goal
        ) or cell in self._state.obstacles:
            raise ValueError("obstacle must occupy a free cell on the board")
        self._state = replace(self._state, obstacles=self._state.obstacles | {cell})
        self._injected = True
        return True


def straight_plan() -> tuple[Action, ...]:
    return (Action("pick"), *(Action("move", (x, 2)) for x in range(2, 6)), Action("drop"))
