# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Cache scheduling policies (trimmed for ComfyUI-LiteCa-H3: fixed and manual only)."""

from .fixed import AnchorSchedule
from .manual import AnchorSteps

__all__ = [
    "AnchorSchedule",
    "AnchorSteps",
]
