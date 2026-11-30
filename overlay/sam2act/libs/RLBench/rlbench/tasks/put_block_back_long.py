"""MemoryBench extension with counted cycles and button-only expert repeats."""

import operator
from functools import partial
from typing import List

from rlbench.backend.conditions import Condition
from rlbench.backend.exceptions import DemoError
from rlbench.backend.waypoints import Point
from rlbench.tasks.put_block_back import PutBlockBack


class _PressReleaseCounter:
    """Sample once per simulation step, never from success-condition queries.

    Two consecutive samples above 3 mm confirm a press; two below 1 mm
    confirm its release and increment the count. A new enabled interval must
    first observe a released button, so an earlier held press cannot count.
    """

    PRESS_THRESHOLD = 0.003
    RELEASE_THRESHOLD = 0.001
    STABLE_STEPS = 2

    def __init__(self):
        self.reset()

    def reset(self):
        self.count = 0
        self.state = "await_release"
        self._stable_steps = 0

    def update(self, displacement: float, enabled: bool):
        if not enabled:
            self.state = "await_release"
            self._stable_steps = 0
            return
        displacement = abs(displacement)
        if self.state == "released":
            confirmed = displacement > self.PRESS_THRESHOLD
        else:
            confirmed = displacement < self.RELEASE_THRESHOLD
        self._stable_steps = self._stable_steps + 1 if confirmed else 0
        if self._stable_steps < self.STABLE_STEPS:
            return
        self._stable_steps = 0
        if self.state == "released":
            self.state = "pressed"
        else:
            if self.state == "pressed":
                self.count += 1
            self.state = "released"


class _LongTaskSuccess(Condition):
    def __init__(self, task):
        self._task = task

    def condition_met(self):
        return self._task.stage == "complete", False


class _TooManyPresses(Condition):
    def __init__(self, task):
        self._task = task

    def condition_met(self):
        return self._task.press_count > self._task.required_presses, False


class PutBlockBackLong(PutBlockBack):
    PRESS_COUNTS = (1, 2, 3)
    NUM_TARGETS = 4
    IMPLEMENTATION_STAGE = "counted_presses_and_expert"

    @classmethod
    def decode_variation(cls, variation_index):
        index = operator.index(variation_index)
        if not 0 <= index < cls.NUM_TARGETS * len(cls.PRESS_COUNTS):
            raise ValueError(f"Invalid put_block_back_long variation: {index}")
        return index % cls.NUM_TARGETS, cls.PRESS_COUNTS[index // cls.NUM_TARGETS]

    def init_episode(self, index: int) -> List[str]:
        target_index, required_presses = self.decode_variation(index)
        # Reuse spatial initialization; keep original task implementation intact.
        super().init_episode(target_index)
        self.target_index = target_index
        self.required_presses = required_presses
        self._button_rest_position = self._button_joint.get_joint_position()
        self._press_counter = _PressReleaseCounter()
        self.press_count = 0
        self._left_origin = False
        self._center_reached = False
        self._returned_after_presses = False
        self._previous_at_origin = True
        self.button_displacement = 0.0
        self.stage = "move_to_center"
        self.register_success_conditions([_LongTaskSuccess(self)])
        self.register_fail_conditions([_TooManyPresses(self)])
        unit = "time" if required_presses == 1 else "times"
        return [
            "move the block on the color patch to the center, "
            f"then press the button {required_presses} {unit}, "
            "and finally move the block back to where it was placed"
        ]

    def step(self) -> None:
        at_origin = self._detectors[self.target_index].is_detected(self._block)
        at_center = self._center_detector.is_detected(self._block)
        if not at_origin:
            self._left_origin = True
        if self._left_origin and at_center:
            self._center_reached = True

        self.button_displacement = abs(
            self._button_joint.get_joint_position() - self._button_rest_position)
        self._press_counter.update(self.button_displacement, self._center_reached)
        self.press_count = self._press_counter.count
        count_met = self.press_count == self.required_presses
        released = self._press_counter.state == "released"

        # Returning before the required cycles cannot be validated by pressing
        # later while the block simply remains at its starting position.
        if (self._center_reached and count_met and released and at_origin
                and not self._previous_at_origin):
            self._returned_after_presses = True
        self._previous_at_origin = at_origin
        nothing_grasped = not self.robot.gripper.get_grasped_objects()

        if self.press_count > self.required_presses:
            self.stage = "too_many_presses"
        elif (self._returned_after_presses and count_met and released
              and at_origin and nothing_grasped):
            self.stage = "complete"
        elif count_met and released:
            self.stage = "return_block"
        elif self._center_reached:
            self.stage = "press_button"
        else:
            self.stage = "move_to_center"

    def get_waypoints(self):
        base = super().get_waypoints()
        if [point.get_waypoint_object().get_name() for point in base] != [
                f"waypoint{i}" for i in range(10)]:
            raise DemoError("Unexpected put_block_back_long scene waypoints", self)
        # 0..3 move the block to the center. 4 approaches the button, 5 presses
        # it. 6..9 pick up and return the block. Add a vertical release after
        # every press, including the last, without repeating either block move.
        expanded = list(base[:4])
        for cycle in range(1, self.required_presses + 1):
            release = Point(
                base[4].get_waypoint_object(), self.robot,
                end_of_path_func=partial(self._check_expert_release,
                                         expected_count=cycle))
            release._ext = "ignore_collisions"
            release._ignore_collisions = True
            release._linear_only = True
            expanded.extend([base[4], base[5], release])
        expanded.extend(base[6:])
        return expanded

    def _check_expert_release(self, waypoint, expected_count):
        # Validate physical feedback; never fabricate a press by incrementing
        # the counter from a waypoint or by setting the button joint position.
        if (self.press_count != expected_count
                or self._press_counter.state != "released"):
            raise DemoError(
                f"Expert button cycle {expected_count} was not confirmed: "
                f"count={self.press_count}, state={self._press_counter.state}", self)

    def variation_count(self) -> int:
        return self.NUM_TARGETS * len(self.PRESS_COUNTS)
