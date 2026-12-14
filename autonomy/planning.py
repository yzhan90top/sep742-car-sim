from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .perception import ObstacleDetection, TapeDetection


@dataclass
class DriveCommand:
    steering: float
    throttle: float
    reason: str


class PathPlanner:
    def __init__(
        self,
        nominal_speed: float = 0.05,
        cautious_speed: float = 0.02,
        steer_gain: float = 1.85,
        obstacle_avoidance_bias: float = 0.22,
        stop_distance_m: float = 0.45,
        max_curve_speed: float = 0.08,
        min_drive_throttle: float = 0.05,
        sharp_turn_threshold: float = 0.55,
        sharp_turn_stop_confidence: float = 0.38,
        sharp_turn_resume_confidence: float = 0.48,
        reverse_recovery_speed: float = 0.45,
        reverse_neutral_steps: int = 4,
        reverse_recovery_steps: int = 7,
        single_boundary_reverse_confidence: float = 0.32,
        single_boundary_reverse_error: float = 0.12,
        single_boundary_reverse_steering: float = 0.45,
    ):
        self.nominal_speed = nominal_speed
        self.cautious_speed = cautious_speed
        self.steer_gain = steer_gain
        self.obstacle_avoidance_bias = obstacle_avoidance_bias
        self.stop_distance_m = stop_distance_m
        self.max_curve_speed = max_curve_speed
        self.min_drive_throttle = min_drive_throttle
        self.sharp_turn_threshold = sharp_turn_threshold
        self.sharp_turn_stop_confidence = sharp_turn_stop_confidence
        self.sharp_turn_resume_confidence = sharp_turn_resume_confidence
        self.reverse_recovery_speed = reverse_recovery_speed
        self.reverse_neutral_steps = reverse_neutral_steps
        self.reverse_recovery_steps = reverse_recovery_steps
        self.single_boundary_reverse_confidence = single_boundary_reverse_confidence
        self.single_boundary_reverse_error = single_boundary_reverse_error
        self.single_boundary_reverse_steering = single_boundary_reverse_steering
        self.reacquiring_turn = False
        self.reverse_neutral_remaining = 0
        self.reverse_steps_remaining = 0
        self.last_lane_steering = 0.0

    def _start_reverse_recovery(self):
        # Reverse recovery is used when a sharp turn is detected but the lane
        # estimate is too weak to commit to a forward turn safely.
        self.reacquiring_turn = False
        self.reverse_neutral_remaining = self.reverse_neutral_steps
        self.reverse_steps_remaining = self.reverse_recovery_steps

    def _maybe_finish_reverse_recovery(self, tape_detection: TapeDetection) -> bool:
        if self.reverse_neutral_remaining <= 0 and self.reverse_steps_remaining <= 0:
            return False
        if tape_detection.found and tape_detection.target_x is not None and tape_detection.confidence >= self.sharp_turn_resume_confidence:
            self.reverse_neutral_remaining = 0
            self.reverse_steps_remaining = 0
            return True
        return False

    def plan(
        self,
        image_width: int,
        tape_detection: TapeDetection,
        obstacle_detection: ObstacleDetection,
    ) -> DriveCommand:
        if self.reverse_neutral_remaining > 0 or self.reverse_steps_remaining > 0:
            if self._maybe_finish_reverse_recovery(tape_detection):
                pass
            else:
                # Many ESCs need a short neutral window before reverse can engage.
                if self.reverse_neutral_remaining > 0:
                    self.reverse_neutral_remaining -= 1
                    return DriveCommand(0.0, 0.0, "reverse_arm")
                self.reverse_steps_remaining -= 1
                return DriveCommand(0.0, -self.reverse_recovery_speed, "reverse_reacquire")

        if not tape_detection.found or tape_detection.target_x is None:
            if abs(self.last_lane_steering) >= self.sharp_turn_threshold * 0.8:
                self._start_reverse_recovery()
                self.reverse_steps_remaining -= 1
                return DriveCommand(0.0, -self.reverse_recovery_speed, "reverse_reacquire")
            self.reacquiring_turn = False
            return DriveCommand(0.0, 0.0, "no_tape")

        image_center_x = image_width / 2.0
        target_x = float(tape_detection.target_x)
        throttle = self.nominal_speed * max(0.55, tape_detection.confidence)
        reason = "follow_tape"
        single_boundary_visible = bool(tape_detection.left_boundary) ^ bool(tape_detection.right_boundary)

        if obstacle_detection.found:
            if obstacle_detection.distance_m is not None and obstacle_detection.distance_m <= self.stop_distance_m:
                return DriveCommand(0.0, 0.0, "obstacle_stop")
            return DriveCommand(0.0, 0.0, "obstacle_stop")

        error = (target_x - image_center_x) / max(1.0, image_center_x)
        # Use a softened non-linear steering response so small errors do not
        # cause twitchy control, while larger errors still produce aggressive turns.
        steering = float(np.clip(np.sign(error) * (abs(error) ** 0.62) * self.steer_gain, -1.0, 1.0))
        curve_scale = 1.0 - min(1.0, abs(steering))
        # Slow down as steering demand increases.
        throttle = min(throttle, self.max_curve_speed + curve_scale * 0.16)
        if (
            single_boundary_visible
            and tape_detection.confidence < self.single_boundary_reverse_confidence
            and abs(error) >= self.single_boundary_reverse_error
            and abs(steering) >= self.single_boundary_reverse_steering
        ):
            # If only one boundary is visible and the planner is already asking
            # for a hard correction, back up before the car leaves the corridor.
            self._start_reverse_recovery()
            self.reverse_neutral_remaining -= 1
            return DriveCommand(0.0, 0.0, "reverse_arm")
        if self.reacquiring_turn:
            if tape_detection.confidence >= self.sharp_turn_resume_confidence:
                self.reacquiring_turn = False
            else:
                self._start_reverse_recovery()
                self.reverse_steps_remaining -= 1
                return DriveCommand(0.0, -self.reverse_recovery_speed, "reverse_reacquire")
        if abs(steering) >= self.sharp_turn_threshold and tape_detection.confidence < self.sharp_turn_stop_confidence:
            self.reacquiring_turn = True
            return DriveCommand(steering, 0.0, "reacquire_turn")
        if throttle > 0.0:
            # Keep throttle above the minimum drive threshold so the car can
            # overcome motor deadband on straight or lightly curved segments.
            throttle = max(throttle, self.min_drive_throttle)
        throttle = float(np.clip(throttle, 0.0, 1.0))
        self.last_lane_steering = steering
        return DriveCommand(steering, throttle, reason)
