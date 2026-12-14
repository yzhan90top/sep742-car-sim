from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .camera import CameraFrame


@dataclass
class PreprocessedFrame:
    rgb: np.ndarray
    blurred: np.ndarray
    hsv: np.ndarray
    roi_top: int
    roi_bottom: int
    depth: Optional[np.ndarray]


@dataclass
class TapeDetection:
    found: bool
    centerline: List[Tuple[int, int]]
    left_boundary: List[Tuple[int, int]]
    right_boundary: List[Tuple[int, int]]
    target_x: Optional[int]
    confidence: float
    mask: np.ndarray


@dataclass
class ObstacleDetection:
    found: bool
    distance_m: Optional[float]
    position: str
    mask: Optional[np.ndarray]
    roi_box: Optional[Tuple[int, int, int, int]]
    bbox: Optional[Tuple[int, int, int, int]]


class VisionPreprocessor:
    def __init__(
        self,
        roi_start_ratio: float = 0.32,
        roi_end_ratio: float = 0.72,
        blur_kernel: int = 5,
    ):
        self.roi_start_ratio = roi_start_ratio
        self.roi_end_ratio = roi_end_ratio
        self.blur_kernel = blur_kernel

    def run(self, frame: CameraFrame) -> PreprocessedFrame:
        rgb = frame.rgb
        height = rgb.shape[0]
        roi_top = int(height * self.roi_start_ratio)
        roi_bottom = int(height * self.roi_end_ratio)
        roi_bottom = max(roi_top + 1, min(height, roi_bottom))
        # Only keep the forward floor region that is useful for near-term
        # control. This removes ceiling/background clutter before lane fitting.
        roi = rgb[roi_top:roi_bottom, :]
        blurred = cv2.GaussianBlur(roi, (self.blur_kernel, self.blur_kernel), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        depth = None if frame.depth is None else frame.depth[roi_top:roi_bottom, :]
        return PreprocessedFrame(
            rgb=rgb,
            blurred=blurred,
            hsv=hsv,
            roi_top=roi_top,
            roi_bottom=roi_bottom,
            depth=depth,
        )


class TapeDetector:
    def __init__(
        self,
        band_count: int = 8,
        center_bias: float = 0.0,
        min_fallback_points: int = 2,
        white_lower: Tuple[int, int, int] = (0, 0, 145),
        white_upper: Tuple[int, int, int] = (179, 85, 255),
        prefer_left_boundary: bool = True,
        left_follow_offset_px: int = 180,
        right_follow_offset_px: int = 180,
    ):
        self.band_count = band_count
        self.center_bias = center_bias
        self.min_fallback_points = min_fallback_points
        self.white_lower = np.array(white_lower, dtype=np.uint8)
        self.white_upper = np.array(white_upper, dtype=np.uint8)
        self.close_kernel = np.ones((7, 7), np.uint8)
        self.open_kernel = np.ones((3, 3), np.uint8)
        self.prefer_left_boundary = prefer_left_boundary
        self.left_follow_offset_px = left_follow_offset_px
        self.right_follow_offset_px = right_follow_offset_px
        self.estimated_lane_width = None
        self.estimated_left_offset = None
        self.estimated_right_offset = None
        self.last_target_x = None

    def _classify_segments(self, lines, width):
        left_segments = []
        right_segments = []

        if lines is None:
            return left_segments, right_segments

        for line in lines:
            x1, y1, x2, y2 = line[0]
            dx = x2 - x1
            dy = y2 - y1
            if abs(dx) < 4 or abs(dy) < 4:
                continue

            slope = dy / float(dx)
            if abs(slope) < 0.2:
                continue

            mid_x = (x1 + x2) / 2.0
            segment = (x1, y1, x2, y2)
            # In image coordinates, left tape usually has negative slope and
            # right tape usually has positive slope.
            if slope < 0 and mid_x < width * 0.6:
                left_segments.append(segment)
            elif slope > 0 and mid_x > width * 0.4:
                right_segments.append(segment)

        return left_segments, right_segments

    def _segment_x_at_y(self, segment, y):
        x1, y1, x2, y2 = segment
        ymin = min(y1, y2)
        ymax = max(y1, y2)
        if y < ymin or y > ymax:
            return None

        if y2 == y1:
            return int((x1 + x2) / 2)

        t = (y - y1) / float(y2 - y1)
        return int(x1 + t * (x2 - x1))

    def _build_corridor(self, left_segments, right_segments, roi_width, roi_height):
        corridor_points = []
        left_boundary_points = []
        right_boundary_points = []
        band_edges = np.linspace(0, roi_height, self.band_count + 1).astype(int)
        lane_widths = []
        left_offsets = []
        right_offsets = []
        left_hits = 0
        right_hits = 0

        for idx in range(self.band_count):
            y0 = band_edges[idx]
            y1 = max(y0 + 1, band_edges[idx + 1])
            y_mid = int((y0 + y1) / 2)

            left_candidates = []
            for segment in left_segments:
                x = self._segment_x_at_y(segment, y_mid)
                if x is not None:
                    left_candidates.append(x)

            right_candidates = []
            for segment in right_segments:
                x = self._segment_x_at_y(segment, y_mid)
                if x is not None:
                    right_candidates.append(x)

            if left_candidates:
                left_hits += 1
            if right_candidates:
                right_hits += 1

            if self.prefer_left_boundary and left_candidates:
                left_x = max(left_candidates)
                # Clockwise course: the left boundary is the most stable visual
                # reference, so use a fixed offset from it instead of letting a
                # noisy right-side edge pull the target off the lane.
                center_x = int(left_x + self.left_follow_offset_px)
                center_x = int(np.clip(center_x, 0, roi_width - 1))
                left_offsets.append(self.left_follow_offset_px)
                if right_candidates:
                    right_x = min(right_candidates)
                    lane_width = right_x - left_x
                    if lane_width >= roi_width * 0.12:
                        lane_widths.append(lane_width)
                        if right_x > center_x:
                            right_offsets.append(right_x - center_x)
            elif left_candidates and right_candidates:
                left_x = max(left_candidates)
                right_x = min(right_candidates)
                lane_width = right_x - left_x
                if lane_width < roi_width * 0.12:
                    continue
                # When both boundaries are visible, build the centerline from
                # the measured lane geometry.
                center_x = int((left_x + right_x) / 2.0)
                center_x = int(center_x + lane_width * self.center_bias)
                center_x = int(np.clip(center_x, 0, roi_width - 1))
                lane_widths.append(lane_width)
                left_offsets.append(center_x - left_x)
                right_offsets.append(right_x - center_x)
            elif left_candidates and self.estimated_left_offset is not None:
                left_x = max(left_candidates)
                # Single-side fallback: infer the centerline from the last
                # stable left offset when the right boundary temporarily drops out.
                center_x = min(roi_width - 1, int(left_x + self.estimated_left_offset))
                lane_width = self.estimated_lane_width if self.estimated_lane_width is not None else self.estimated_left_offset * 2.0
                right_x = min(roi_width - 1, int(left_x + lane_width))
            elif right_candidates:
                right_x = min(right_candidates)
                # Right boundary is only a fallback for rare frames where the
                # preferred left boundary is not visible.
                right_offset = self.estimated_right_offset
                if right_offset is None:
                    right_offset = self.right_follow_offset_px
                center_x = max(0, int(right_x - right_offset))
                lane_width = self.estimated_lane_width if self.estimated_lane_width is not None else right_offset * 2.0
                left_x = max(0, int(right_x - lane_width))
            else:
                continue

            corridor_points.append((center_x, y_mid))
            if left_candidates:
                left_boundary_points.append((left_x, y_mid))
            if right_candidates:
                right_boundary_points.append((right_x, y_mid))

        if lane_widths:
            current_width = float(np.median(lane_widths))
            if self.estimated_lane_width is None:
                self.estimated_lane_width = current_width
            else:
                self.estimated_lane_width = 0.8 * self.estimated_lane_width + 0.2 * current_width
        if left_offsets:
            current_left_offset = float(np.median(left_offsets))
            if self.estimated_left_offset is None:
                self.estimated_left_offset = current_left_offset
            else:
                self.estimated_left_offset = 0.8 * self.estimated_left_offset + 0.2 * current_left_offset
        if right_offsets:
            current_right_offset = float(np.median(right_offsets))
            if self.estimated_right_offset is None:
                self.estimated_right_offset = current_right_offset
            else:
                self.estimated_right_offset = 0.8 * self.estimated_right_offset + 0.2 * current_right_offset

        return corridor_points, left_boundary_points, right_boundary_points, left_hits, right_hits

    def _build_tape_mask(self, frame: PreprocessedFrame) -> np.ndarray:
        white_mask = cv2.inRange(frame.hsv, self.white_lower, self.white_upper)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, self.close_kernel)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, self.open_kernel)
        return cv2.GaussianBlur(white_mask, (5, 5), 0)

    def detect(self, frame: PreprocessedFrame) -> TapeDetection:
        tape_mask = self._build_tape_mask(frame)
        gray = cv2.cvtColor(frame.blurred, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 40, 120)
        tape_edges = cv2.bitwise_and(edges, tape_mask)

        height, width = edges.shape
        edge_mask = np.zeros_like(edges)
        # Ignore the middle strip during Hough voting so the detector locks onto
        # left/right tape boundaries instead of unrelated center clutter.
        edge_mask[:, :int(width * 0.45)] = 255
        edge_mask[:, int(width * 0.55):] = 255
        masked_edges = cv2.bitwise_and(tape_edges, edge_mask)

        lines = cv2.HoughLinesP(
            masked_edges,
            rho=1,
            theta=np.pi / 180,
            threshold=25,
            minLineLength=25,
            maxLineGap=20,
        )
        left_segments, right_segments = self._classify_segments(lines, width)
        corridor_points, left_boundary_points, right_boundary_points, left_hits, right_hits = self._build_corridor(
            left_segments,
            right_segments,
            width,
            height,
        )
        centers = [(x, y + frame.roi_top) for x, y in corridor_points]
        left_boundary = [(x, y + frame.roi_top) for x, y in left_boundary_points]
        right_boundary = [(x, y + frame.roi_top) for x, y in right_boundary_points]

        # Only allow single-side fallback when one boundary is consistently visible.
        if (left_hits < self.min_fallback_points and right_hits < self.min_fallback_points) or len(centers) < 1:
            self.last_target_x = None
            return TapeDetection(
                found=False,
                centerline=[],
                left_boundary=[],
                right_boundary=[],
                target_x=None,
                confidence=0.0,
                mask=masked_edges,
            )

        # Bias the target toward farther points so steering starts earlier on
        # curves instead of waiting until the tape is directly in front of the car.
        lookahead_start = max(0, int(len(centers) * 0.25))
        lookahead_points = centers[lookahead_start:]
        weights = np.linspace(1.0, 4.0, num=len(lookahead_points), dtype=np.float32)
        target_x = int(np.average([point[0] for point in lookahead_points], weights=weights))
        confidence = min(1.0, len(centers) / float(self.band_count))
        if self.last_target_x is None:
            self.last_target_x = target_x
        else:
            # Smooth the target to reduce frame-to-frame steering jitter.
            self.last_target_x = 0.7 * self.last_target_x + 0.3 * target_x
        target_x = int(self.last_target_x)
        return TapeDetection(
            found=True,
            centerline=centers,
            left_boundary=left_boundary,
            right_boundary=right_boundary,
            target_x=target_x,
            confidence=confidence,
            mask=masked_edges,
        )


class ObstacleDetector:
    def __init__(
        self,
        stop_distance_m: float = 0.55,
        corridor_ratio: float = 0.30,
        min_blob_area: int = 80,
        use_lane_guidance: bool = False,
        roi_start_ratio: float = 0.05,
        roi_end_ratio: float = 0.78,
    ):
        self.stop_distance_m = stop_distance_m
        self.corridor_ratio = corridor_ratio
        self.min_blob_area = min_blob_area
        self.use_lane_guidance = use_lane_guidance
        self.roi_start_ratio = roi_start_ratio
        self.roi_end_ratio = roi_end_ratio

    def detect(self, frame: PreprocessedFrame, lane_target_x: Optional[int]) -> ObstacleDetection:
        if frame.depth is None:
            return ObstacleDetection(False, None, "unknown", None, None, None)

        depth_mm = frame.depth.astype(np.float32)
        valid = depth_mm > 0
        if not np.any(valid):
            return ObstacleDetection(False, None, "unknown", None, None, None)

        height, width = depth_mm.shape
        corridor_half_width = max(20, int(width * self.corridor_ratio))
        if self.use_lane_guidance and lane_target_x is not None:
            roi_center_x = int(np.clip(lane_target_x, corridor_half_width, width - corridor_half_width - 1))
        else:
            # Default to a forward safety corridor centered on the car.
            roi_center_x = width // 2
        x0 = max(0, roi_center_x - corridor_half_width)
        x1 = min(width, roi_center_x + corridor_half_width)
        y0 = int(height * self.roi_start_ratio)
        y1 = max(y0 + 1, min(height, int(height * self.roi_end_ratio)))
        roi_box = (x0, y0 + frame.roi_top, x1 - x0, y1 - y0)

        corridor = depth_mm[y0:y1, x0:x1]
        valid_corridor = corridor > 0
        close_mask = np.logical_and(valid_corridor, corridor < self.stop_distance_m * 1000.0)

        if not np.any(close_mask):
            return ObstacleDetection(False, None, "center", close_mask.astype(np.uint8) * 255, roi_box, None)

        mask_u8 = close_mask.astype(np.uint8) * 255
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8)
        best_idx = -1
        best_area = 0
        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area >= self.min_blob_area and area > best_area:
                best_idx = idx
                best_area = area

        bbox = None
        focus_mask = close_mask
        if best_idx != -1:
            # Keep only the largest connected obstacle blob for a stable debug box.
            bx = int(stats[best_idx, cv2.CC_STAT_LEFT])
            by = int(stats[best_idx, cv2.CC_STAT_TOP])
            bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
            bbox = (x0 + bx, frame.roi_top + y0 + by, bw, bh)
            focus_mask = labels == best_idx

        close_depths = corridor[focus_mask]
        min_distance_m = float(np.min(close_depths) / 1000.0)
        xs = np.where(focus_mask)[1]
        mean_x = float(np.mean(xs)) if xs.size else corridor.shape[1] / 2.0
        normalized_x = mean_x / max(1.0, corridor.shape[1] - 1)

        if normalized_x < 0.4:
            position = "left"
        elif normalized_x > 0.6:
            position = "right"
        else:
            position = "center"

        return ObstacleDetection(
            found=True,
            distance_m=min_distance_m,
            position=position,
            mask=mask_u8,
            roi_box=roi_box,
            bbox=bbox,
        )
