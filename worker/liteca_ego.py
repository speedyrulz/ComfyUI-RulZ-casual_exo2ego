# SPDX-License-Identifier: MIT
"""LiteCa feature caching for casual_exo2ego's H3 sampling loop (arXiv 2612.06318, github.com/samynhn/LiteCa).

The algorithm itself is the unchanged `liteca_core` package next to this file (Apache-2.0). This module is the
glue between it and upstream's `generate()`. It follows the design of the ComfyUI-LiteCa-H3 pack, adapted to
upstream's own sampling loop, and it patches nothing in upstream's files: `install()` wraps a few functions at
class level in the running process, and `uninstall()` puts them back.

What is wrapped, and why:

* `MiniMaxH3Transformer.forward`: decides, step by step, whether the block stack runs (anchor step) or is
  replaced by LiteCa's forecast (skip step).
* `_prepare` and `_finalize`: the target rows' hidden state before and after the 50 blocks, on anchor steps.
* `MiniMaxH3TransformerBlock._gated_residual`: on anchor steps, accumulates LiteCa's K gate-weighted feature banks
  from every sublayer branch, and checks the live AdaLN gate against the precomputed one.
* `musubi_tuner.minimax_h3.inference.shifted_flow_schedule`: its returned timesteps are the run's schedule.

Only the target video rows are cached: they are the rows `decode()` keeps, and all of them share one AdaLN row,
so there is one gate class. A skip step runs the native `_prepare`, overwrites only those rows with the forecast,
and runs the native `_finalize`; no block runs.

Everything here must be called inside upstream's own context: `with torch.no_grad()`, and inside
`RGBOnlyDMD.route(...)` (the DMD hooks return their input untouched outside it).
"""

from __future__ import annotations

import collections
import contextlib
import json
import time
import weakref
from dataclasses import dataclass

import torch

import exo2ego_shared as shared
from liteca_core.config.schema import LiteCaConfig
from liteca_core.core.calibration import TTCCalibrator
from liteca_core.core.forecast import Forecaster
from liteca_core.core.precision import ReferenceForecaster
from liteca_core.core.rank_policy import create_rank_policy
from liteca_core.core.runtime import AnchorUpdate, LiteCaRuntime
from liteca_core.core.types import AnchorObservation, CacheNode, HistoryView, Query
from liteca_core.errors import NumericalConvergenceError
from liteca_core.schedules import AnchorSchedule

LOG = '[LiteCa]'
PREDICT_CHUNK_BYTES = 1 << 28  # fp32 working set per reconstruction chunk
PREDICT_MIN_ROWS = 64  # smallest reconstruction chunk
BANK_CHUNK_ROWS = 8192  # rows per bank update, which bounds the fp32 temporaries
READOUT_ROWS = 256  # LiteCa's TTC row sample


class LiteCaError(RuntimeError):
    """The model call does not look the way the LiteCa glue was written for; the run stops."""


# ---------------------------------------------------------------- settings

# LiteCa's MiniMax-H3 preset (models/minimax_h3/config.yaml): LiteCa-TS FE8/N5/O1, three directions.
PAPER = dict(gate_rank=3, warmup_steps=8, refresh_interval=5, forecast='taylor', max_order=1,
             correction='ttc', rank_policy='fixed')
PRESETS = {'paper': PAPER}
CACHE_DEVICES = ('gpu', 'cpu')


@dataclass(frozen=True)
class Settings:
    preset: str = 'paper'
    gate_rank: int = 3
    warmup_steps: int = 8
    refresh_interval: int = 5
    forecast: str = 'taylor'
    max_order: int = 1
    correction: str = 'ttc'
    rank_policy: str = 'fixed'
    cache_device: str = 'gpu'
    anchor_steps: object = None  # None, 'all' or a tuple of step numbers (testing and tuning only)

    @classmethod
    def from_preset(cls, preset='paper', cache_device='gpu', anchor_steps=None):
        if preset not in PRESETS:
            raise ValueError(f'Unknown LiteCa preset {preset!r}; known presets: {", ".join(PRESETS)}.')
        if cache_device not in CACHE_DEVICES:
            raise ValueError('LiteCa cache device must be gpu or cpu.')
        if isinstance(anchor_steps, str):
            anchor_steps = shared.parse_anchor_steps(anchor_steps)
        settings = cls(preset=preset, cache_device=cache_device, anchor_steps=anchor_steps, **PRESETS[preset])
        settings.config()  # validate now
        return settings

    def effective_warmup(self, steps=None):
        """Warmup the forecaster uses. With an explicit anchor list it is the leading run 0, 1, 2, ... of it."""
        if self.anchor_steps is None:
            return int(self.warmup_steps)
        if self.anchor_steps == 'all':
            return max(int(steps or 1), 1)
        run = 0
        for expected, step in enumerate(self.anchor_steps):
            if step != expected:
                break
            run += 1
        return max(run, 1)

    def config(self, steps=None):
        return LiteCaConfig(gate_rank=int(self.gate_rank), rank_scope='global', forecast=self.forecast,
                            max_order=int(self.max_order), warmup_steps=self.effective_warmup(steps),
                            refresh_interval=int(self.refresh_interval), correction=self.correction,
                            rank_policy=self.rank_policy)

    def history_size(self):
        return 1 if self.forecast == 'reuse' else int(self.max_order) + 1

    def anchor_flags(self, steps):
        """True for every step of a run of this length that runs the full block stack."""
        if self.anchor_steps == 'all':
            return [True] * steps
        if self.anchor_steps is not None:
            late = [s for s in self.anchor_steps if s >= steps]
            if late:
                raise LiteCaError(f'Anchor step {late[0]} is outside this run of {steps} steps.')
            chosen = set(self.anchor_steps)
            return [s in chosen for s in range(steps)]
        schedule = AnchorSchedule(int(self.warmup_steps), int(self.refresh_interval))
        return [schedule.is_anchor(s) for s in range(steps)]

    def as_dict(self):
        return dict(preset=self.preset, gate_rank=self.gate_rank, warmup_steps=self.warmup_steps,
                    refresh_interval=self.refresh_interval, forecast=self.forecast, max_order=self.max_order,
                    correction=self.correction, rank_policy=self.rank_policy, cache_device=self.cache_device,
                    anchor_steps=self.anchor_steps if isinstance(self.anchor_steps, (str, type(None)))
                    else list(self.anchor_steps))


def make_runtime(config):
    """One LiteCa runtime, wired as LiteCa's Assembly.create_runtime does for the packed precision profile."""
    forecaster = Forecaster(method=config.forecast, max_order=config.max_order,
                            warmup_steps=config.warmup_steps, ema_alpha=config.ema_alpha)
    reference = ReferenceForecaster(forecaster, 'packed')
    runtime = LiteCaRuntime(
        config=config,
        forecaster=reference,
        reconstruct=reference.reconstruct,
        calibrator=TTCCalibrator(bounds=config.coefficient_bounds, ridge=config.ridge, gram_dtype=torch.float32),
        rank_policy=create_rank_policy(config.rank_policy, mode=config.auto_rank_mode,
                                       tolerance=config.rank_tolerance),
    )
    return runtime, reference


def tolerance(dtype):
    """Relative tolerance for comparing two evaluations of the same bf16/fp16/fp32 computation: two ulp of the
    largest element. Identical operations on identically shaped inputs normally agree exactly; the margin is for
    kernel differences between a batch of 2n rows and a few hundred rows."""
    return max(2.0 * torch.finfo(dtype).eps, 1e-5)


def sample_offsets(n, samples=None, device=None):
    """LiteCa's TTC row sample: up to 256 evenly spaced rows of a stream."""
    samples = READOUT_ROWS if samples is None else samples
    return torch.linspace(0, n - 1, min(n, samples), device=device).long()


# ---------------------------------------------------------------- readout

class FinalLayerReadout:
    """TTC readout: the model's own final layer on the sampled target rows.

    `evaluate(x)` is `MiniMaxH3FinalLayer.forward` on rows x ([rows, hidden]) with the live (doubled) timestep
    embedding and those rows' live timestep indices, so the DMD hooks on the final layer apply. `jvp_at`
    linearises the final RMSNorm analytically (it needs only eps) and pushes the tangent through the rest, which is
    affine: J v = (f(u) - f(-u)) / 2 * rms(u) / c, with u = c * tangent scaled to unit RMS and f the real layer
    (its norm returns w * u / rms(u), then scale, shift and the output projection). The layer is fed in the
    model's compute dtype, as the real forward does; the tangent maths and the results are fp32.
    """

    def __init__(self, final_layer, embedding, timestep_indices, dtype, model_scope):
        self.final_layer = final_layer
        self.embedding = embedding
        self.timestep_indices = timestep_indices
        self.dtype = dtype
        self.model_scope = model_scope
        eps = getattr(final_layer.norm, 'eps', None)
        self.eps = float(torch.finfo(torch.float32).eps if eps is None else eps)
        rows = timestep_indices.numel()
        self.video_indices = torch.arange(rows, device=timestep_indices.device)
        self.audio_indices = self.video_indices.new_empty(0)

    def _forward(self, x):
        with self.model_scope():
            out = self.final_layer(x[None], self.embedding, self.timestep_indices, self.video_indices,
                                   self.audio_indices)
        return out.video[0].float()

    def evaluate(self, hidden):
        return self._forward(hidden.to(self.dtype)).flatten()

    def jvp_at(self, full_hidden, direction):
        x = full_hidden.to(torch.float32)
        v = direction.to(torch.float32)
        r = torch.sqrt(x.square().mean(-1, keepdim=True) + self.eps)
        xh = x / r
        tangent = (v - xh * (xh * v).mean(-1, keepdim=True)) / r
        ms = tangent.square().mean(-1, keepdim=True)
        live = ms > 0
        c = torch.where(live, torch.rsqrt(torch.where(live, ms, torch.ones_like(ms))), torch.zeros_like(ms))
        u = (tangent * c).to(self.dtype)  # what the layer is fed; its RMS is measured after rounding
        ru = torch.sqrt(u.float().square().mean(-1, keepdim=True) + self.eps)
        scale = torch.where(live, 0.5 * ru / torch.where(live, c, torch.ones_like(c)), torch.zeros_like(c))
        plus, minus = self._forward(u), self._forward(-u)
        return ((plus - minus) * scale).flatten()


# ---------------------------------------------------------------- banks

class Capture:
    """Accumulates LiteCa's K gate-weighted banks from every sublayer branch seen by `_gated_residual`, and checks
    the live gate of the target rows against the precomputed curve on the way."""

    def __init__(self, ctl, blocks, rows, row_token, step, banks, weights, gates):
        self.ctl = ctl
        self.blocks = blocks
        self.rows = rows
        self.row_token = row_token
        self.step = step
        self.banks = banks  # K fp32 tensors [target rows, hidden]
        self.weights = weights  # [modules, K, hidden] fp32
        self.gates = gates  # [modules, steps, hidden] in the model's dtype
        self.modules = 2 * len(blocks)
        self.count = 0
        self.errors, self.scales = [], []  # per-sublayer 0-d tensors on the device; read once per anchor

    @torch.no_grad()
    def add(self, block, gate, branch):
        m = self.count
        self.count += 1
        if m >= self.modules:
            raise LiteCaError(f'{LOG} the block stack ran {m + 1} gated residuals, more than the expected '
                              f'{self.modules} (two per block). Another change to the blocks cannot be seen by LiteCa.')
        if block is not self.blocks[m // 2]:
            raise LiteCaError(f'{LOG} gated residual {m} came from a different block than block {m // 2}; '
                              'the blocks did not run in order.')
        if branch.dim() != 3 or branch.shape[0] != 1:
            raise LiteCaError(f'{LOG} expected a [1, sequence, hidden] sublayer output, got {tuple(branch.shape)}.')
        with self.ctl.maths():
            live = gate[self.row_token] if gate.dim() == 2 else gate[0, self.row_token]
            self.ctl.note_gate(live, self.gates[m, self.step], self.errors, self.scales)
            w = self.weights[m]
            for c0 in range(0, self.rows.numel(), BANK_CHUNK_ROWS):
                c1 = min(self.rows.numel(), c0 + BANK_CHUNK_ROWS)
                x = branch[0].index_select(0, self.rows[c0:c1]).float()
                for k, bank in enumerate(self.banks):
                    bank[c0:c1].addcmul_(x, w[k])


# ---------------------------------------------------------------- the controller

def _node_bytes(node):
    return sum(t.numel() * t.element_size() for t in (node.residual, *node.banks))


class Controller:
    """State of one generation: schedule, gate basis, anchor history, and the per-step bookkeeping."""

    def __init__(self, settings):
        self.settings = settings
        self.model_ref = None
        self.reset_run()

    # -- lifecycle ------------------------------------------------------------------------------------
    def reset_run(self):
        self.timesteps = None  # float32 [steps] on the device of the schedule
        self.steps = 0
        self.flags = []
        self.noop = False
        self.step = 0
        self.step_now = 0
        self.hidden_dtype = None
        self.runtime = self.reference = None
        self.config = None
        self.mirror = collections.deque(maxlen=self.settings.history_size())
        self.layout = None
        self.gates = self.weights = self.coords = None
        self.live = 0
        self.phase = None
        self.capture = None
        self.state = None
        self.kwargs = None
        self.h_in = self.h_out = None
        self.native_sample = None
        self.autocast = None
        self.checked_readout = False
        self.freed = False
        self.anchors, self.skips = [], []
        self.peak_cache = 0
        self.gate_seconds = 0.0
        self.forward_seconds = 0.0
        self.readout_error = None
        self.gate_error = None
        self.t_embedding = self.t_indices = None
        self.ttc_failures = 0

    def begin_run(self, timesteps):
        """Called with the timesteps `shifted_flow_schedule` returned: the run's schedule."""
        model = self.model_ref() if self.model_ref is not None else None
        self.reset_run()
        self.model_ref = weakref.ref(model) if model is not None else None
        self.timesteps = timesteps.detach().clone().to(torch.float32)
        self.steps = int(self.timesteps.numel())
        self.flags = self.settings.anchor_flags(self.steps)
        self.noop = self.settings.anchor_steps is None and all(self.flags)
        if self.noop:
            print(f'{LOG} a {self.steps}-step run has no skipped steps with this preset (it needs more than '
                  f'{self.settings.warmup_steps} steps); every step runs in full.', flush=True)
            return
        self.config = self.settings.config(self.steps)
        self.runtime, self.reference = make_runtime(self.config)
        self.mirror = collections.deque(maxlen=self.settings.history_size())

    def free(self):
        """Drop every tensor (history, gate tables, basis, per-step state) and the model reference. The step
        records stay for the summary."""
        self.mirror.clear()
        if self.runtime is not None:
            self.runtime.reset()
        self.gates = self.weights = self.coords = None
        self.layout = None
        self.capture = self.state = self.kwargs = None
        self.t_embedding = self.t_indices = None
        self.h_in = self.h_out = self.native_sample = None
        self.model_ref = None
        self.freed = True

    def cache_bytes(self):
        return sum(_node_bytes(n) for n in self.mirror)

    def report(self):
        skips = list(self.skips)
        return dict(settings=self.settings.as_dict(), steps=self.steps, anchors=list(self.anchors), skips=skips,
                    skipped_steps=len(skips), full_passes=len(self.anchors),
                    peak_cache_bytes=self.peak_cache, cache_device=self.settings.cache_device,
                    gate_setup_seconds=round(self.gate_seconds, 3),
                    forward_seconds=round(self.forward_seconds, 3), noop=self.noop,
                    readout_check_relative_error=self.readout_error,
                    gate_check_relative_error=self.gate_error, ttc_fit_failures=self.ttc_failures)

    def summary(self):
        r = self.report()
        if self.noop:
            return f'{LOG} {r["steps"]} steps, none skipped (the run is too short for this preset).'
        if not r['steps']:
            return f'{LOG} no denoising steps ran.'
        return (f'{LOG} {r["steps"]} steps: {r["full_passes"]} full block-stack passes (anchors '
                f'{_ranges(r["anchors"])}), {r["skipped_steps"]} skipped; peak cache '
                f'{r["peak_cache_bytes"] / 2 ** 20:.0f} MiB on {r["cache_device"]}; gate setup '
                f'{r["gate_setup_seconds"]:.1f} s; time in the transformer {r["forward_seconds"]:.1f} s.')

    # -- numeric scopes -----------------------------------------------------------------------------
    @contextlib.contextmanager
    def maths(self):
        """LiteCa's own maths: autocast off, no grad."""
        with torch.no_grad(), torch.autocast(self.autocast[0], enabled=False):
            yield

    def model_scope(self):
        """The autocast state the surrounding forward had, for calls into the model's own modules."""
        device_type, enabled, dtype = self.autocast
        return torch.autocast(device_type, dtype=dtype, enabled=enabled)

    @staticmethod
    def note_gate(live, expected, errors, scales):
        """Queue one sublayer's gate comparison on the device; nothing is read back here."""
        live, expected = live.float(), expected.float()
        scales.append(torch.maximum(live.abs().max(), expected.abs().max()))
        errors.append((live - expected).abs().max())

    def check_gates(self, errors, scales):
        """One device-to-host transfer for the whole anchor. A NaN or inf anywhere fails the check."""
        if not errors:
            return
        error = torch.stack(errors).double().cpu()
        scale = torch.stack(scales).double().cpu().clamp_min(1e-12)
        relative = error / scale
        limit = tolerance(self.hidden_dtype)
        bad = ~(relative <= limit)  # NaN compares false, so it fails too
        finite = relative[torch.isfinite(relative)]
        if finite.numel():
            self.gate_error = max(self.gate_error or 0.0, float(finite.max()))
        if bool(bad.any()):
            module = int(bad.nonzero()[0])
            raise LiteCaError(
                f'{LOG} the live AdaLN gate of the target rows differs from the precomputed one at step '
                f'{self.step_now} in sublayer {module} (block {module // 2}, '
                f'{"attention" if module % 2 == 0 else "mlp"}): largest difference {float(error[module]):.3g} on '
                f'values up to {float(scale[module]):.3g}. LiteCa computes the gates itself, through the same '
                'modules and inside the DMD routing; a difference means that something else changes the modulation '
                '(a different DMD route, a LoRA that changes the AdaLN projection, or a changed timestep), or the '
                'gate is not finite.')

    # -- the wrapped functions ----------------------------------------------------------------------
    def owns(self, model):
        if self.timesteps is None:
            raise LiteCaError(f'{LOG} the transformer ran before the denoising schedule was recorded '
                              '(shifted_flow_schedule was not called first).')
        if self.model_ref is None:
            if self.freed:
                raise LiteCaError(f'{LOG} the transformer ran after the last step.')
            self.model_ref = weakref.ref(model)
            return True
        return self.model_ref() is model

    def forward(self, orig, model, args, kwargs):
        """The wrapped `MiniMaxH3Transformer.forward`."""
        if args:
            raise LiteCaError(f'{LOG} the transformer was called with positional arguments; upstream passes keywords.')
        if self.noop:
            return orig(model, **kwargs)
        step = self.step
        if step >= self.steps:
            raise LiteCaError(f'{LOG} the transformer ran {step + 1} times for a {self.steps}-step schedule.')
        if torch.is_grad_enabled():
            raise LiteCaError(f'{LOG} LiteCa needs gradients off (upstream runs generate() under torch.no_grad()).')
        if kwargs.get('target_video_indices') is None:
            raise LiteCaError(f'{LOG} the call has no target_video_indices (upstream passes them when the RGB '
                              'control window is enabled).')
        self.step += 1
        self.step_now = step
        device_type = kwargs['video_hidden_states'].device.type
        self.autocast = (device_type, torch.is_autocast_enabled(device_type),
                         torch.get_autocast_dtype(device_type))
        anchor = self.flags[step]
        if not anchor and not self.mirror:
            raise LiteCaError(f'{LOG} step {step} is a skip step but no anchor ran before it.')
        started = time.monotonic()
        self.phase = 'anchor' if anchor else 'skip'
        self.kwargs = kwargs
        try:
            out = self._anchor(orig, model, kwargs, step) if anchor else self._skip(model, kwargs, step)
        except BaseException:
            self.free()
            raise
        finally:
            self.phase = None
            self.capture = self.state = self.kwargs = None
            self.t_embedding = self.t_indices = None
            self.h_in = self.h_out = self.native_sample = None
            self.forward_seconds += time.monotonic() - started
        if step == self.steps - 1:
            self.free()
        return out

    def on_prepare(self, model, kwargs, state):
        """After the native `_prepare`: check the layout, take the input rows, build gates on the first call."""
        if self.phase is None:
            return
        with self.maths():
            layout = self._check_layout(model, kwargs, state)
            self._check_timestep(kwargs, layout)
            # keep only what the readout needs; the packed state itself must not outlive _finalize
            self.t_embedding, self.t_indices = state.timestep_embedding, state.timestep_indices
            hidden = state.hidden_states
            self.hidden_dtype = hidden.dtype
            if self.gates is None:
                self._build_gates(model, kwargs, state, layout)
            rows = layout['rows']
            self.h_in = hidden[0].index_select(0, rows)
            if self.phase == 'anchor':
                banks = [torch.zeros(self.h_in.shape, dtype=torch.float32, device=self.h_in.device)
                         for _ in range(self.config.gate_rank)]
                self.capture = Capture(self, model.blocks, rows, layout['token'], self.step_now, banks,
                                       self.weights, self.gates)

    def on_before_final(self, state):
        if self.phase == 'anchor':
            self.h_out = state.hidden_states[0].index_select(0, self.layout['rows'])

    def on_after_final(self, output):
        if self.phase == 'anchor' and not self.checked_readout:
            pos = self.layout['video_pos'][self.layout['sample']]
            self.native_sample = output.video[0].index_select(0, pos).float()

    def on_gated_residual(self, block, gate, branch):
        if self.capture is not None:
            self.capture.add(block, gate, branch)

    # -- layout checks ------------------------------------------------------------------------------
    def _check_layout(self, model, kwargs, state):
        rows = kwargs.get('target_video_indices')
        if rows is None:
            raise LiteCaError(f'{LOG} the call has no target_video_indices (upstream passes them when the RGB '
                              'control window is enabled).')
        if state.hidden_states.shape[0] != 1:
            raise LiteCaError(f'{LOG} LiteCa needs batch size 1, got {state.hidden_states.shape[0]}.')
        if state.audio_indices.numel() or kwargs['audio_indices'].numel():
            raise LiteCaError(f'{LOG} the call has audio target rows; LiteCa only caches video targets.')
        if rows.numel() == 0:
            raise LiteCaError(f'{LOG} the call has no target video rows.')
        previous = self.layout
        if previous is not None and torch.equal(previous['rows'], rows):
            layout = dict(previous)
        else:
            layout = self._new_layout(kwargs, state, rows)
        adaln = state.adaln_indices
        adaln = (adaln[0] if adaln.dim() == 2 else adaln).index_select(0, rows)
        row = int(adaln[0])
        if bool((adaln != row).any()):
            raise LiteCaError(f'{LOG} the target rows use more than one AdaLN row, so they do not form one gate '
                              'class (per-row timesteps are not supported).')
        if row % 3 != 0:
            raise LiteCaError(f'{LOG} the target rows carry AdaLN modality {row % 3}, expected video (0).')
        layout['adaln_row'] = row
        self.layout = layout
        return layout

    def _new_layout(self, kwargs, state, rows):
        video = kwargs['video_indices']
        position = torch.full((state.hidden_states.shape[1],), -1, dtype=torch.long, device=video.device)
        position[video] = torch.arange(video.numel(), device=video.device)
        video_pos = position[rows]
        if bool((video_pos < 0).any()):
            raise LiteCaError(f'{LOG} some target_video_indices are not video rows.')
        if video_pos.numel() > 1 and bool((video_pos[1:] != video_pos[:-1] + 1).any()):
            raise LiteCaError(f'{LOG} target_video_indices are not one consecutive run of the video rows, so '
                              'they cannot be the rows decode() keeps.')
        if bool((kwargs['token_tags'].index_select(-1, rows) != 0).any()):
            raise LiteCaError(f'{LOG} some target rows are not video tokens.')
        for start, end, _bank in kwargs.get('token_lora_ranges') or ():
            if bool(((rows >= start) & (rows < end)).any()):
                raise LiteCaError(f'{LOG} target rows overlap a body or lattice control range.')
        return dict(rows=rows.clone(), token=int(rows[0]), video_pos=video_pos,
                    sample=sample_offsets(rows.numel(), device=rows.device))

    def _check_timestep(self, kwargs, layout):
        index = kwargs['timestep_indices'][layout['token']]
        live = float(kwargs['timestep'][index])
        expected = float(self.timesteps[self.step_now])
        if abs(live - expected) > 1e-6:
            raise LiteCaError(f'{LOG} at step {self.step_now} the target rows have timestep {live:.7g}, but the '
                              f'recorded schedule says {expected:.7g}. LiteCa needs the same sigma schedule that '
                              'shifted_flow_schedule returned, one transformer call per step, in order.')

    # -- the gate basis -----------------------------------------------------------------------------
    def _build_gates(self, model, kwargs, state, layout):
        """Gate curves of every sublayer over the whole schedule, then the centred Gram basis.

        The curves come from one pass over the blocks, through `adaln_proj` itself (so int8 weights and the DMD
        delta match the live forward). The DMD hook raises unless a modulation input has exactly 2n rows and
        adds its delta to rows n..2n only, so each call has exactly the live row count R and the wanted times sit
        in the half that holds the live target row. Without DMD there is no hook and any row will do.
        """
        started = time.monotonic()
        steps = self.steps
        blocks = model.blocks
        modules = 2 * len(blocks)
        emb_live = state.timestep_embedding
        rows_live = emb_live.shape[0]
        half = rows_live // 2 if rows_live % 2 == 0 else rows_live
        target_row = layout['adaln_row'] // 3
        modality = layout['adaln_row'] % 3
        lo = (target_row // half) * half
        hidden = state.hidden_states.shape[-1]
        device = emb_live.device
        times = self.timesteps.to(device=device, dtype=kwargs['timestep'].dtype)
        with self.model_scope():
            emb_all = model._time_embedding(times)
        gates = torch.empty(modules, steps, hidden, dtype=state.hidden_states.dtype, device=device)
        swapped = bool(getattr(model, 'blocks_to_swap', 0))
        offloader = getattr(model, 'offloader', None) if swapped else None
        if swapped and offloader is None:
            raise LiteCaError(f'{LOG} the model swaps blocks but has no offloader.')
        for b, block in enumerate(blocks):
            if swapped:
                offloader.wait_for_block(b)
            for s0 in range(0, steps, half):
                count = min(half, steps - s0)
                batch = emb_all[min(s0, steps - 1)].expand(rows_live, -1).clone()
                batch[lo:lo + count] = emb_all[s0:s0 + count]
                with self.model_scope():
                    mod = block.adaln_proj(batch).view(-1, 6 * hidden).to(gates.dtype)
                picked = mod[(lo + torch.arange(count, device=device)) * 3 + modality]
                gates[2 * b, s0:s0 + count] = picked[:, 2 * hidden:3 * hidden]
                gates[2 * b + 1, s0:s0 + count] = picked[:, 5 * hidden:6 * hidden]
                del mod, picked, batch
            if swapped:
                offloader.submit_move_blocks_forward(blocks, b)
        self.gates = gates
        self.weights, self.coords = self._basis(gates)
        self.gate_seconds += time.monotonic() - started

    def _basis(self, gates):
        """LiteCa's pooled temporal basis of one gate class: eigen-decomposition of the T x T Gram of the centred
        curves, then per-sublayer weights = temporal^T centred / singular."""
        rank = self.config.gate_rank
        modules, steps, hidden = gates.shape
        device = gates.device
        gram = torch.zeros(steps, steps, dtype=torch.float64, device=device)
        for m in range(modules):
            c = gates[m].double()
            c = c - c.mean(0)
            gram.add_(c @ c.T)
        values, vectors = torch.linalg.eigh(gram.cpu())
        largest = float(values[-1].clamp_min(0))
        threshold = torch.finfo(torch.float64).eps * steps * max(largest, 1e-300)
        order = torch.argsort(values, descending=True)[:rank]
        order = order[values[order] > threshold]
        live = int(order.numel())
        self.live = live
        temporal = vectors[:, order]
        coords = torch.zeros(steps, rank, dtype=torch.float64)
        weights = torch.zeros(modules, rank, hidden, dtype=torch.float32, device=device)
        if live:
            pivots = temporal.abs().argmax(0)  # stable sign convention, as in LiteCa's build_basis
            temporal = temporal * temporal[pivots, torch.arange(live)].sign()
            singular = values[order].sqrt()
            coords[:, :live] = temporal * singular
            temporal_d = temporal.to(device)
            inverse = (1.0 / singular).to(device)
            for m in range(modules):
                c = gates[m].double()
                c = c - c.mean(0)
                weights[m, :live] = ((temporal_d.T @ c) * inverse[:, None]).float()
        return weights, coords.float().to(device)

    def alpha(self, step):
        return self.coords[step]

    # -- anchor steps -------------------------------------------------------------------------------
    def _anchor(self, orig, model, kwargs, step):
        out = orig(model, **kwargs)
        capture = self.capture
        with self.maths():
            if capture is None or self.h_in is None or self.h_out is None:
                raise LiteCaError(f'{LOG} the wrapped functions did not run for anchor step {step}.')
            if capture.count != capture.modules:
                raise LiteCaError(
                    f'{LOG} LiteCa saw {capture.count} gated residuals in the block stack, expected '
                    f'{capture.modules} (two per block). A fused kernel or another patch bypasses '
                    '_gated_residual, so the sublayer features cannot be captured.')
            self.check_gates(capture.errors, capture.scales)  # one transfer; before anything enters the history
            h_in, h_out = self.h_in, self.h_out
            self.h_in = self.h_out = None
            dtype = h_in.dtype
            sample = self.layout['sample']
            alpha = self.alpha(step)
            device = h_in.device if self.settings.cache_device == 'gpu' else torch.device('cpu')
            # The runtime holds only the sampled shadow rows, so the oldest full node is not read again.
            if len(self.mirror) == self.mirror.maxlen:
                self.mirror.popleft()
            residual = h_out - h_in
            shadow_in, shadow_out = h_in.index_select(0, sample), h_out.index_select(0, sample)
            del h_in
            shadow_residual = residual.index_select(0, sample)
            del h_out
            stored_residual = residual.to(device)
            del residual
            shadow_banks, stored_banks = [], []
            banks = capture.banks
            capture.banks = ()
            for k in range(len(banks)):  # one fp32 bank at a time, released before the next
                converted = banks[k].to(dtype)
                banks[k] = None
                shadow_banks.append(converted.index_select(0, sample))
                stored_banks.append(converted.to(device))
                del converted
            del banks
            shadow = CacheNode(step, alpha, shadow_residual, tuple(shadow_banks))
            readout = FinalLayerReadout(
                model.final_layer, self.t_embedding,
                self.t_indices.index_select(0, self.layout['rows'].index_select(0, sample)),
                dtype, self.model_scope)
            if not self.checked_readout:
                self._check_readout(readout, shadow_out)
            proposal = self.runtime.observe_anchor(
                Query(step, alpha), shadow_in, AnchorObservation(shadow_out, shadow), readout)
            self._commit(proposal)
            self.mirror.append(CacheNode(step, alpha, stored_residual, tuple(stored_banks)))
            if tuple(n.step for n in self.mirror) != self.runtime.history_steps:
                raise LiteCaError(f'{LOG} internal error: the cache history is out of step with the runtime.')
            self.anchors.append(step)
            self.peak_cache = max(self.peak_cache, self.cache_bytes())
        return out

    def _check_readout(self, readout, h_out_sample):
        mine = readout.evaluate(h_out_sample)
        native = self.native_sample.flatten()
        scale = max(float(native.abs().max()), 1e-12)
        error = float((mine - native).abs().max()) / scale
        self.readout_error = error
        self.checked_readout = True
        if error > tolerance(self.hidden_dtype):
            raise LiteCaError(
                f'{LOG} the TTC readout of the first anchor differs from the native final layer on the same rows: '
                f'relative difference {error:.3g}. The final layer must run inside the DMD routing with the live '
                'timestep embedding; something about it is different.')

    def _commit(self, proposal):
        runtime = self.runtime
        try:
            update = runtime.resolve_anchors((proposal,))[0]
        except (NumericalConvergenceError, ValueError) as error:
            # keep the previous coefficients, prefix fits and active rank exactly as they were
            self.ttc_failures += 1
            print(f'{LOG} the TTC fit at step {proposal.node.step} failed ({error}); keeping the previous '
                  'coefficients.', flush=True)
            update = AnchorUpdate(proposal.owner, proposal.history_version, proposal.node, runtime.coefficients,
                                  getattr(runtime, '_prefix_fits', None), runtime.active_rank)
        runtime.commit(update)

    # -- skip steps ---------------------------------------------------------------------------------
    def _skip(self, model, kwargs, step):
        state = model._prepare(**kwargs)  # the wrapper checks the layout and takes the input rows
        with self.maths():
            h = self.h_in
            forecast = self._predict(step, h)
            state.hidden_states.index_copy_(1, self.layout['rows'], forecast[None].to(state.hidden_states.dtype))
        self.skips.append(step)
        return model._finalize(state)

    def _predict(self, step, h):
        nodes = tuple(self.mirror)
        steps = tuple(n.step for n in nodes)
        if not nodes or self.runtime.history_steps != steps:
            raise LiteCaError(f'{LOG} internal error: LiteCa history out of sync ({self.runtime.history_steps} '
                              f'against {steps}).')
        if step <= steps[-1]:
            raise LiteCaError(f'{LOG} internal error: skip step {step} does not follow anchor {steps[-1]}.')
        query = Query(step, self.alpha(step))
        coefficients = self.runtime.coefficients
        rows, hidden = h.shape
        rank = len(nodes[-1].banks)
        chunk = max(PREDICT_MIN_ROWS, PREDICT_CHUNK_BYTES // (hidden * 4 * (len(nodes) * (1 + rank) + 4)))
        out = torch.empty_like(h)
        device = h.device
        for r0 in range(0, rows, chunk):
            r1 = min(rows, r0 + chunk)
            view = HistoryView(0, tuple(
                CacheNode(n.step, n.alpha, n.residual[r0:r1].to(device), tuple(b[r0:r1].to(device) for b in n.banks))
                for n in nodes))
            out[r0:r1] = self.reference.reconstruct(view, query, h[r0:r1], coefficients)
        return out


def _ranges(steps):
    """[0,1,2,3,7,8] -> '0-3,7-8'."""
    out, steps = [], list(steps)
    i = 0
    while i < len(steps):
        j = i
        while j + 1 < len(steps) and steps[j + 1] == steps[j] + 1:
            j += 1
        out.append(str(steps[i]) if i == j else f'{steps[i]}-{steps[j]}')
        i = j + 1
    return ','.join(out)


# ---------------------------------------------------------------- installing the wrappers

_ACTIVE = None
_PATCHES = []  # (owner, name, original)


def active():
    return _ACTIVE


def _wrap(owner, name, make):
    original = getattr(owner, name)
    wrapper = make(original)
    wrapper._liteca_original = original
    setattr(owner, name, wrapper)
    _PATCHES.append((owner, name, original))


def install(controller):
    """Wrap the functions the controller needs, at class/module level. Call `uninstall()` when done."""
    global _ACTIVE
    from musubi_tuner.minimax_h3 import inference as h3_inference
    from musubi_tuner.minimax_h3 import model as h3_model
    if _ACTIVE is not None:
        raise LiteCaError(f'{LOG} LiteCa is already installed in this process.')
    transformer, block = h3_model.MiniMaxH3Transformer, h3_model.MiniMaxH3TransformerBlock

    def forward(original):
        def wrapped(self, *args, **kwargs):
            ctl = _ACTIVE
            if ctl is None or not ctl.owns(self):
                return original(self, *args, **kwargs)
            return ctl.forward(original, self, args, kwargs)
        return wrapped

    def prepare(original):
        def wrapped(self, *args, **kwargs):
            state = original(self, *args, **kwargs)
            ctl = _ACTIVE
            if ctl is not None and ctl.phase is not None and ctl.model_ref is not None and ctl.model_ref() is self:
                ctl.on_prepare(self, kwargs, state)
            return state
        return wrapped

    def finalize(original):
        def wrapped(self, state):
            ctl = _ACTIVE
            if ctl is None or ctl.phase is None or ctl.model_ref is None or ctl.model_ref() is not self:
                return original(self, state)
            ctl.on_before_final(state)
            out = original(self, state)
            ctl.on_after_final(out)
            return out
        return wrapped

    def gated_residual(original):
        def wrapped(self, hidden_states, gate, branch):
            out = original(self, hidden_states, gate, branch)
            ctl = _ACTIVE
            if ctl is not None and ctl.capture is not None:
                ctl.on_gated_residual(self, gate, branch)
            return out
        return wrapped

    def schedule(original):
        def wrapped(*args, **kwargs):
            result = original(*args, **kwargs)
            ctl = _ACTIVE
            if ctl is not None:
                ctl.begin_run(result[1])
            return result
        return wrapped

    try:
        _wrap(transformer, 'forward', forward)
        _wrap(transformer, '_prepare', prepare)
        _wrap(transformer, '_finalize', finalize)
        _wrap(block, '_gated_residual', gated_residual)
        _wrap(h3_inference, 'shifted_flow_schedule', schedule)
    except BaseException:
        uninstall()
        raise
    _ACTIVE = controller
    return controller


def uninstall():
    """Put every wrapped function back and drop the controller."""
    global _ACTIVE
    while _PATCHES:
        owner, name, original = _PATCHES.pop()
        setattr(owner, name, original)
    ctl, _ACTIVE = _ACTIVE, None
    if ctl is not None:
        ctl.free()


def write_report(folder, controller, video_sha256=None):
    """liteca.json next to result.json. `video_sha256` ties it to the video it describes (the one result.json
    lists), so a report left over from another run is never taken for this one."""
    path = folder / 'liteca.json'
    tmp = folder / 'liteca.json.tmp'
    report = dict(controller.report(), video_sha256=video_sha256)
    tmp.write_text(json.dumps(report, sort_keys=True, indent=1), encoding='utf-8')
    tmp.replace(path)
    return path

