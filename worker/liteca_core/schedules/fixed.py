# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Fixed warmup and refresh intervals."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AnchorSchedule:
    warmup_steps: int
    refresh_interval: int

    def __post_init__(self) -> None:
        if any(
            type(v) is not int or v < 1
            for v in (self.warmup_steps, self.refresh_interval)
        ):
            raise ValueError("schedule values must be positive integers")

    def is_anchor(self, step: int) -> bool:
        if type(step) is not int or step < 0:
            raise ValueError("step must be a nonnegative integer")
        return (
            step < self.warmup_steps
            or (step - self.warmup_steps + 1) % self.refresh_interval == 0
        )
