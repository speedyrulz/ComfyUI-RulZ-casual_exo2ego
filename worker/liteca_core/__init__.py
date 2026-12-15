# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Model-agnostic LiteCa maths bundled with ComfyUI-LiteCa-H3.

Copied unchanged from LiteCa commit 1dc8211 (src/liteca/{core,forecasters,config/schema.py,
schedules/fixed.py,schedules/manual.py,errors.py}); only the absolute ``liteca.`` imports were
rewritten as relative imports. The Diffusers backends, model adapters, YAML loader and dynamic
schedules are not bundled. This package __init__ and the trimmed config/schedules __init__
files are new.
"""
