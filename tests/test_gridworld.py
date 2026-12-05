import json
import subprocess
import sys
import unittest
from pathlib import Path

from gridworld import Action, Gridworld, State, Status, straight_plan


class GridworldTests(unittest.TestCase):
    def test_observe_initial_state(self):
        self.assertEqual(
            Gridworld().observe(), State((1, 2), (1, 2), (5, 2), False, frozenset())
        )

    def test_pick_move_drop(self):
        world = Gridworld()
        carried = world.execute((Action("pick"), Action("move", (2, 2))))
        self.assertEqual(carried.status, Status.OK)
        self.assertTrue(carried.state.carrying)
        self.assertEqual(carried.state.box, (2, 2))
        dropped = world.execute((Action("drop"), Action("move", (2, 3))))
        self.assertEqual(dropped.status, Status.OK)
        self.assertEqual(dropped.state.box, (2, 2))
        self.assertFalse(dropped.state.carrying)

    def test_diagonal_and_jump_are_invalid(self):
        for target in [(2, 3), (3, 2), (1, 2)]:
            with self.subTest(target=target):
                world = Gridworld()
                self.assertEqual(world.execute([Action("move", target)]).status, Status.INVALID)
                self.assertEqual(world.observe().gripper, (1, 2))

    def test_boundary(self):
        world = Gridworld(State(gripper=(0, 2)))
        self.assertEqual(world.execute([Action("move", (-1, 2))]).status, Status.BLOCKED)
        self.assertEqual(world.observe().gripper, (0, 2))

    def test_pick_and_drop_preconditions(self):
        world = Gridworld()
        self.assertEqual(world.execute([Action("drop")]).status, Status.INVALID)
        world.execute([Action("move", (2, 2))])
        self.assertEqual(world.execute([Action("pick")]).status, Status.INVALID)

    def test_preview_immutability(self):
        world = Gridworld()
        before = world.observe()
        preview = world.preview(straight_plan())
        self.assertEqual(preview.status, Status.OK)
        self.assertEqual(preview.state.box, before.goal)
        self.assertFalse(preview.state.carrying)
        self.assertEqual(world.observe(), before)

    def test_obstacle_is_visible_and_injection_is_one_shot(self):
        world = Gridworld()
        self.assertTrue(world.inject_obstacle_once((3, 2)))
        self.assertFalse(world.inject_obstacle_once((4, 2)))
        self.assertEqual(world.observe().obstacles, {(3, 2)})

    def test_obstacle_after_preview_preserves_live_state(self):
        world = Gridworld()
        plan = straight_plan()
        self.assertEqual(world.preview(plan).status, Status.OK)
        world.inject_obstacle_once((3, 2))
        result = world.execute(plan)
        self.assertEqual((result.status, result.failed_at, result.reason),
                         (Status.BLOCKED, 2, "obstacle"))
        self.assertEqual(result.state.gripper, (2, 2))
        self.assertEqual(result.state.box, (2, 2))
        self.assertTrue(result.state.carrying)
        self.assertEqual(world.observe(), result.state)

    def test_cli_contract(self):
        root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, "-B", str(root / "demo_issue1.py")],
            cwd=root, capture_output=True, text=True, check=True,
        )
        preview, execution = map(json.loads, proc.stdout.splitlines())
        self.assertEqual((preview["event"], preview["status"]), ("preview", "OK"))
        self.assertEqual((execution["event"], execution["status"]), ("execute", "BLOCKED"))
        self.assertEqual(execution["state"]["box"], [2, 2])
        self.assertTrue(execution["state"]["carrying"])


if __name__ == "__main__":
    unittest.main()
