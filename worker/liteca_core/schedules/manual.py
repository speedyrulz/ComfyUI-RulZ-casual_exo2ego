# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Explicit anchor indices and schedule replay."""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class AnchorSteps:
    """An explicit schedule of zero-based full steps."""

    steps: Sequence[int]

    def __post_init__(self) -> None:
        steps = tuple(self.steps)
        if (
            not steps
            or any(type(step) is not int for step in steps)
            or steps[0] != 0
            or any(a >= b for a, b in zip(steps, steps[1:]))
        ):
            raise ValueError("anchor steps must be increasing integers starting at 0")
        object.__setattr__(self, "steps", steps)

    def validate_length(self, num_steps: int) -> None:
        if self.steps[-1] >= num_steps:
            raise ValueError("anchor steps must be within the sampling schedule")

    def is_anchor(self, step: int) -> bool:
        return step in self.steps
