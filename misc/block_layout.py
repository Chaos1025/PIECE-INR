"""Deterministic lateral block layout planning with small-FOV compatibility."""

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from typing import Dict, Tuple
import warnings


@dataclass(frozen=True)
class AxisLayout:
    """Block starts and pairwise overlaps for one lateral axis."""

    length: int
    starts: Tuple[int, ...]
    overlaps: Tuple[int, ...]


@dataclass(frozen=True)
class LateralBlockLayout:
    """A fixed-block-size layout for both lateral stack axes."""

    height: int
    width: int
    lateral_view: int
    requested_overlap: int
    preferred_overlap: int
    overlap_bounds: Tuple[int, int]
    row_starts: Tuple[int, ...]
    col_starts: Tuple[int, ...]
    row_overlaps: Tuple[int, ...]
    col_overlaps: Tuple[int, ...]
    layout_signature: str
    is_nominal_uniform_layout: bool

    @property
    def grid_shape(self) -> Tuple[int, int]:
        return len(self.row_starts), len(self.col_starts)

    @classmethod
    def build(
        cls,
        height: int,
        width: int,
        lateral_view: int,
        requested_overlap: int,
    ) -> "LateralBlockLayout":
        if height <= 0 or width <= 0:
            raise ValueError("height and width must be positive")
        if lateral_view <= 0:
            raise ValueError("lateral_view must be positive")
        if min(height, width) < lateral_view:
            raise ValueError(
                "Each lateral dimension ({}, {}) must be at least lateral_view ({})".format(
                    height, width, lateral_view
                )
            )

        if lateral_view == 1:
            if requested_overlap != 0:
                raise ValueError("lateral_overlap must be 0 when lateral_view == 1")
            overlap_min, overlap_max, preferred_overlap = 0, 0, 0
            row_layout = AxisLayout(
                length=height,
                starts=tuple(range(height)),
                overlaps=(0,) * max(0, height - 1),
            )
            col_layout = AxisLayout(
                length=width,
                starts=tuple(range(width)),
                overlaps=(0,) * max(0, width - 1),
            )
        else:
            if max(height, width) == lateral_view and requested_overlap == 0:
                overlap_min = max(1, (lateral_view + 9) // 10)
                overlap_max = max(overlap_min, (3 * lateral_view) // 10)
                preferred_overlap = 0
            else:
                if requested_overlap <= 0 or requested_overlap >= lateral_view:
                    raise ValueError("lateral_overlap must satisfy 0 < overlap < lateral_view")
                overlap_min = max(1, (lateral_view + 9) // 10)
                overlap_max = max(overlap_min, min(lateral_view - 1, (3 * lateral_view) // 10))
                preferred_overlap = min(max(requested_overlap, overlap_min), overlap_max)
                if max(height, width) > lateral_view and preferred_overlap != requested_overlap:
                    warnings.warn(
                        "Requested lateral_overlap {} was clamped to {} within [{}, {}]".format(
                            requested_overlap,
                            preferred_overlap,
                            overlap_min,
                            overlap_max,
                        ),
                        UserWarning,
                    )

            row_layout = _plan_axis(
                height,
                lateral_view,
                preferred_overlap,
                overlap_min,
                overlap_max,
            )
            col_layout = _plan_axis(
                width,
                lateral_view,
                preferred_overlap,
                overlap_min,
                overlap_max,
            )

        signature_payload = {
            "height": height,
            "width": width,
            "lateral_view": lateral_view,
            "row_starts": row_layout.starts,
            "col_starts": col_layout.starts,
        }
        layout_signature = hashlib.sha256(
            json.dumps(
                signature_payload,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:12]

        all_overlaps = row_layout.overlaps + col_layout.overlaps
        is_nominal_uniform_layout = all(
            overlap == requested_overlap for overlap in all_overlaps
        )

        return cls(
            height=height,
            width=width,
            lateral_view=lateral_view,
            requested_overlap=requested_overlap,
            preferred_overlap=preferred_overlap,
            overlap_bounds=(overlap_min, overlap_max),
            row_starts=row_layout.starts,
            col_starts=col_layout.starts,
            row_overlaps=row_layout.overlaps,
            col_overlaps=col_layout.overlaps,
            layout_signature=layout_signature,
            is_nominal_uniform_layout=is_nominal_uniform_layout,
        )

    def to_dict(self, stack_shape: Tuple[int, int, int]) -> Dict[str, object]:
        return {
            "stack_shape": list(stack_shape),
            "lateral_view": self.lateral_view,
            "requested_overlap": self.requested_overlap,
            "preferred_overlap": self.preferred_overlap,
            "overlap_bounds": list(self.overlap_bounds),
            "row_starts": list(self.row_starts),
            "col_starts": list(self.col_starts),
            "row_overlaps": list(self.row_overlaps),
            "col_overlaps": list(self.col_overlaps),
            "grid_shape": list(self.grid_shape),
            "layout_signature": self.layout_signature,
            "is_nominal_uniform_layout": self.is_nominal_uniform_layout,
        }


def _plan_axis(
    length: int,
    lateral_view: int,
    preferred_overlap: int,
    overlap_min: int,
    overlap_max: int,
) -> AxisLayout:
    span = length - lateral_view
    if span == 0:
        return AxisLayout(length=length, starts=(0,), overlaps=())

    step_min = max(1, lateral_view - overlap_max)
    step_max = max(1, lateral_view - overlap_min)
    interval_min = (span + step_max - 1) // step_max
    interval_max = span // step_min

    if interval_min <= interval_max:
        preferred_step = lateral_view - preferred_overlap
        interval_count = min(
            range(interval_min, interval_max + 1),
            key=lambda count: (
                Fraction(abs(preferred_step * count - span), count),
                count,
            ),
        )
    else:
        interval_count = max(1, interval_min)
        starts = tuple(
            index * span // interval_count for index in range(interval_count + 1)
        )
        overlaps = tuple(
            lateral_view - (right - left)
            for left, right in zip(starts, starts[1:])
        )
        warnings.warn(
            "Small-FOV fallback along axis length {} (lateral_view={}): relaxed overlap upper bound "
            "above {} to {}".format(length, lateral_view, overlap_max, max(overlaps)),
            UserWarning,
        )
        return AxisLayout(length=length, starts=starts, overlaps=overlaps)

    starts = tuple(
        index * span // interval_count for index in range(interval_count + 1)
    )
    overlaps = tuple(
        lateral_view - (right - left)
        for left, right in zip(starts, starts[1:])
    )
    return AxisLayout(length=length, starts=starts, overlaps=overlaps)
