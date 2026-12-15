# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""LiteCa settings (trimmed for ComfyUI-LiteCa-H3: the YAML loader is not bundled)."""

from .schema import AutoRankMode, LiteCaConfig, RankPolicyName

__all__ = [
    "AutoRankMode",
    "LiteCaConfig",
    "RankPolicyName",
]
