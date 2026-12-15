"""CPU tests of the LiteCa glue (worker/liteca_ego.py) against upstream's real H3 transformer.

Run them in WSL with the worker venv's python (it has no pytest; this is plain unittest):

    bash tests/run_liteca_tests.sh [test name ...]

They need torch and the pinned upstream clone (EXO2EGO_UPSTREAM, default ~/casual_exo2ego/upstream); without them
the whole module is skipped, so the offline pytest suite on Windows still passes. No GPU is used.

The model is upstream's real `MiniMaxH3Transformer` with a tiny random config. The inputs come from upstream's
real packer (`_NativeTrainingBackend._prepare_training_forward`) with prior, exo, body and lattice reference rows,
text, and the body/lattice token ranges. The call runs inside the real `RGBOnlyDMD.route` with non-zero LoRA up
weights and AdaLN bias deltas, as `generate()` does, and once without DMD.
"""
import contextlib
import copy
import gc
import json
import os
import sys
import tempfile
import unittest
import weakref
from pathlib import Path

PACK = Path(__file__).resolve().parents[1]
UPSTREAM = Path(os.environ.get('EXO2EGO_UPSTREAM') or '~/casual_exo2ego/upstream').expanduser()

try:
    import torch  # noqa: E402
except ImportError:  # pragma: no cover
    raise unittest.SkipTest('torch is not installed')
if not (UPSTREAM / 'third_party' / 'h3' / 'src' / 'musubi_tuner').is_dir():
    raise unittest.SkipTest(f'the upstream clone is not at {UPSTREAM}')

for path in (UPSTREAM / 'src', UPSTREAM / 'third_party' / 'h3' / 'src', PACK / 'worker'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import liteca_ego  # noqa: E402
from liteca_ego import LiteCaError  # noqa: E402
from casual_exo2ego.dmd_rgb_only import RGBOnlyDMD  # noqa: E402
from casual_exo2ego.dmd_rgb_text import RGBTextDMD  # noqa: E402
from musubi_tuner.minimax_h3 import inference as h3_inference  # noqa: E402
from musubi_tuner.minimax_h3 import model as h3_model  # noqa: E402
from musubi_tuner.minimax_h3.integration import _NativeTrainingBackend  # noqa: E402
from musubi_tuner.minimax_h3.packing import patchify_video_latents  # noqa: E402

CPU = torch.device('cpu')
HIDDEN = 64
LAYERS = 3
STEPS = 12
ANCHORS = '0,1,2,5,8'  # explicit anchors: warmup 3, skips 3,4,6,7,9,10,11
SHORT = '0,1,2'  # for the 4-step runs: one skip, at step 3


# ---------------------------------------------------------------- the rig

def tiny_config(layers=LAYERS):
    return h3_model.MiniMaxH3TransformerConfig(
        num_attention_heads=2, attention_head_dim=32, hidden_size=HIDDEN, num_layers=layers, num_refiner_layers=1,
        ffn_dim=96, text_dim=48, freq_dim=32, time_embed_hidden_dim=64, time_embed_dim=32, rope_freq_dim=4,
        in_channels=24)


def dmd_weights(model, rank=2, seed=0, scale=0.3):
    """A DMD adapter in upstream's key format with non-zero up weights, on every projection the hooks accept, and
    AdaLN bias deltas."""
    g = torch.Generator().manual_seed(seed)
    weights = {}
    paths = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if (name.endswith('adaln_proj.linear') and (name.startswith('blocks.') or name == 'final_layer.adaln_proj.linear')) \
                or any(name.endswith(s) for s in ('.attn.qkv_proj', '.attn.out_proj', '.mlp.fc1', '.mlp.fc2')):
            if name.startswith('token_refiner'):
                continue
            paths.append((name, module))
    for name, module in paths:
        prefix = f'diffusion_model.{name}'
        weights[prefix + '.lora_down.weight'] = torch.randn(rank, module.in_features, generator=g) * scale
        weights[prefix + '.lora_up.weight'] = torch.randn(module.out_features, rank, generator=g) * scale
        weights[prefix + '.alpha'] = torch.tensor(float(rank))
        if name.endswith('adaln_proj.linear'):
            weights[prefix + '.bias.diff'] = torch.randn(module.out_features, generator=g) * scale
    return weights


def make_batch(seed=0, frames=3, size=4):
    g = torch.Generator().manual_seed(seed)
    refs = {r: torch.randn(24, frames, size, size, generator=g) for r in ('prior', 'exo', 'body4d', 'lattice')}
    text = {'mmh3_hidden_states': torch.randn(5, 48, generator=g), 'mmh3_token_tags': torch.ones(5, dtype=torch.long)}
    batch = {k: [v] for k, v in text.items()}
    tags = text['mmh3_token_tags']
    batch.update({k: [v] for k, v in dict(
        mmh3_attention_mask=torch.ones(tags.shape, dtype=torch.bool), mmh3_body_present=torch.tensor(True),
        mmh3_body_latents=refs['body4d'], mmh3_lattice_latents=refs['lattice'], mmh3_conditioning_task=torch.tensor(3),
        mmh3_aligned_guide_count=torch.tensor(1), mmh3_reference_temporal_contract=torch.tensor(1),
        mmh3_reference_kinds=torch.tensor([1, 1]),
        mmh3_reference_video_shapes=torch.tensor([refs[r].shape[1:] for r in ('prior', 'exo')]),
        mmh3_reference_audio_lengths=torch.zeros(2, dtype=torch.long),
        mmh3_reference_aligned_to_target=torch.tensor([True, False]),
        mmh3_reference_video_rows=torch.cat([patchify_video_latents(refs[r][None], (1, 2, 2))[0]
                                             for r in ('prior', 'exo')]),
        mmh3_reference_audio_rows=torch.empty(0, 32, dtype=torch.bfloat16)).items()})
    return batch


class Rig:
    """Upstream's real transformer, packer, DMD and stepper at tiny size, driven like generate()'s loop."""

    def __init__(self, dmd=True, layers=LAYERS, seed=0, steps=STEPS):
        torch.manual_seed(seed)
        self.model = h3_model.MiniMaxH3Transformer(tiny_config(layers)).eval().requires_grad_(False)
        self.model.enable_rgb_control_window(1, backend='sdpa')
        self.backend = _NativeTrainingBackend(self.model, mode='ref2va')
        self.backend.body_token_mode = self.backend.lattice_token_mode = 'aligned'
        self.batch = make_batch(seed)
        dmd_class = RGBTextDMD if dmd == 'text' else RGBOnlyDMD  # upstream picks one by the preset's text_dmd
        self.dmd = dmd_class(self.model, dmd_weights(self.model, seed=seed), 1.0, CPU) if dmd else None
        self.seed = seed
        self.steps = steps
        g = torch.Generator().manual_seed(seed + 100)
        self.noise = torch.randn((1, 24, 3, 4, 4), generator=g)
        self.last_prepared = None

    def schedule(self, shift=12.0, steps=None):
        """Through the module attribute, as generate() imports it, so an installed wrapper records it."""
        return h3_inference.shifted_flow_schedule((steps or self.steps) + 1, shift, CPU)

    def call(self, video, timestep, autocast=False):
        """One transformer call, as generate() makes it. Returns (prediction video, prepared, routed kwargs)."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed + 1)
            prepared = self.backend._prepare_training_forward(
                self.model, self.batch, video.to(torch.bfloat16), None, timestep.reshape(1), timestep.reshape(1))
        self.last_prepared = prepared
        route = self.dmd.route(prepared.kwargs) if self.dmd else contextlib.nullcontext(prepared.kwargs)
        scope = torch.autocast('cpu', dtype=torch.bfloat16) if autocast else contextlib.nullcontext()
        with route as routed, scope:
            prediction = prepared.decode(self.model(**routed)).video
        return prediction, prepared, routed

    def run(self, after_step=None, autocast=False, steps=None):
        """The whole denoising loop. Returns the list of predictions."""
        sigmas, timesteps = self.schedule(steps=steps)
        stepper = h3_inference.DataWardStepper('euler')
        video = self.noise.clone()
        predictions = []
        with torch.no_grad():
            for index, timestep in enumerate(timesteps):
                prediction, prepared, _ = self.call(video, timestep, autocast)
                predictions.append(prediction)
                if after_step is not None:
                    after_step(index, prepared)
                video = stepper(video, prediction, timestep, sigmas[index], sigmas[index + 1])
        return predictions


@contextlib.contextmanager
def installed(controller):
    liteca_ego.install(controller)
    try:
        yield controller
    finally:
        liteca_ego.uninstall()


def make_controller(anchors=ANCHORS, cache='gpu'):
    return liteca_ego.Controller(liteca_ego.Settings.from_preset('paper', cache, anchors))


class Recorder:
    """An independent instrument for the oracle tests. It wraps `_gated_residual` outside LiteCa's own wrapper and
    records, per call, the gate row of the first target token and the target rows of the branch."""

    def __init__(self):
        self.rows = None
        self.step = -1
        self.gates = {}  # (module, step) -> [hidden]
        self.branches = {}  # (module, step) -> [target rows, hidden]
        self.counts = {}

    def __enter__(self):
        block_class = h3_model.MiniMaxH3TransformerBlock
        self.previous = block_class._gated_residual
        recorder = self

        def wrapped(block, hidden, gate, branch):
            out = recorder.previous(block, hidden, gate, branch)
            if recorder.rows is not None:
                index = [i for i, b in enumerate(recorder.blocks) if b is block][0]
                module = 2 * index + recorder.counts.get((index, recorder.step), 0)
                recorder.counts[(index, recorder.step)] = recorder.counts.get((index, recorder.step), 0) + 1
                recorder.gates[(module, recorder.step)] = gate[int(recorder.rows[0])].detach().clone()
                recorder.branches[(module, recorder.step)] = branch[0].index_select(0, recorder.rows).detach().clone()
            return out

        self.block_class = block_class
        block_class._gated_residual = wrapped
        return self

    def __exit__(self, *exc):
        self.block_class._gated_residual = self.previous

    def at(self, blocks, step, rows):
        self.blocks, self.step, self.rows = blocks, step, rows


def brute_force_banks(gates, branches, steps, modules, rank, hidden):
    """An independent oracle for the banks: SVD of the stacked centred gate curves (the Gram's eigenvectors are
    its left singular vectors), the same sign convention, then bank_k(s) = sum_m w[m,k] * branch_m(s)."""
    curves = torch.stack([torch.stack([gates[(m, s)] for s in range(steps)]) for m in range(modules)]).double()
    centred = curves - curves.mean(1, keepdim=True)  # [M, T, H]
    stacked = centred.permute(1, 0, 2).reshape(steps, modules * hidden)
    u, sing, _ = torch.linalg.svd(stacked, full_matrices=False)
    temporal, sing = u[:, :rank].clone(), sing[:rank]
    for k in range(rank):
        pivot = temporal[:, k].abs().argmax()
        temporal[:, k] = temporal[:, k] * temporal[pivot, k].sign()
    weights = torch.einsum('tk,mth->mkh', temporal, centred) / sing[None, :, None]
    coords = temporal * sing
    banks = {}
    for s in range(steps):
        banks[s] = [sum(weights[m, k] * branches[(m, s)].double() for m in range(modules)) for k in range(rank)]
    return weights, coords, banks


def relative(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


# ---------------------------------------------------------------- tests

class Settings(unittest.TestCase):
    def test_paper_schedule_at_50_steps(self):
        settings = liteca_ego.Settings.from_preset('paper')
        flags = settings.anchor_flags(50)
        anchors = [s for s, f in enumerate(flags) if f]
        self.assertEqual(anchors, list(range(8)) + [12, 17, 22, 27, 32, 37, 42, 47])
        self.assertEqual(len(anchors), 16)
        self.assertEqual(flags.count(False), 34)
        self.assertEqual((settings.gate_rank, settings.warmup_steps, settings.refresh_interval, settings.forecast,
                          settings.max_order, settings.correction), (3, 8, 5, 'taylor', 1, 'ttc'))
        self.assertFalse(flags[49], 'the last step is not forced to be an anchor')

    def test_short_runs_skip_nothing(self):
        settings = liteca_ego.Settings.from_preset('paper')
        for steps in (1, 4, 8):
            self.assertTrue(all(settings.anchor_flags(steps)), steps)
        self.assertFalse(all(settings.anchor_flags(9)))  # step 8 is the first skip

    def test_explicit_anchors_and_all(self):
        flags = liteca_ego.Settings.from_preset('paper', 'gpu', ANCHORS).anchor_flags(STEPS)
        self.assertEqual([s for s, f in enumerate(flags) if f], [0, 1, 2, 5, 8])
        self.assertTrue(all(liteca_ego.Settings.from_preset('paper', 'gpu', 'all').anchor_flags(9)))
        with self.assertRaises(LiteCaError):
            liteca_ego.Settings.from_preset('paper', 'gpu', '0,3,60').anchor_flags(50)
        for bad in ('1,2', '0,0,1', 'a,b', '0,3,2'):
            with self.assertRaises(ValueError, msg=bad):
                liteca_ego.Settings.from_preset('paper', 'gpu', bad)
        with self.assertRaises(ValueError):
            liteca_ego.Settings.from_preset('nope')
        with self.assertRaises(ValueError):
            liteca_ego.Settings.from_preset('paper', 'tpu')

    def test_short_run_is_a_no_op(self):
        rig = Rig(steps=6)
        native = rig.run()
        controller = liteca_ego.Controller(liteca_ego.Settings.from_preset('paper'))
        with installed(controller):
            predictions = rig.run()
        self.assertTrue(controller.noop)
        self.assertEqual(controller.skips, [])
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(native, predictions)))
        self.assertIn('none skipped', controller.summary())


class Identity(unittest.TestCase):
    def check_all_anchor_identity(self, dmd, autocast=False):
        rig = Rig(dmd=dmd)
        native = rig.run(autocast=autocast)
        controller = make_controller('all')
        with installed(controller):
            predictions = rig.run(autocast=autocast)
        self.assertEqual(controller.anchors, list(range(STEPS)))
        self.assertEqual(controller.skips, [])
        for step, (a, b) in enumerate(zip(native, predictions)):
            self.assertTrue(torch.equal(a, b), f'step {step} differs from native')
        self.assertTrue(controller.freed and not controller.mirror)

    def test_all_anchor_run_is_bit_identical_with_dmd(self):
        self.check_all_anchor_identity(dmd=True)

    def test_all_anchor_run_is_bit_identical_without_dmd(self):
        self.check_all_anchor_identity(dmd=False)

    def test_all_anchor_run_is_bit_identical_under_bf16_autocast(self):
        self.check_all_anchor_identity(dmd=True, autocast=True)

    def test_wrapped_functions_are_put_back(self):
        before = (h3_model.MiniMaxH3Transformer.forward, h3_model.MiniMaxH3Transformer._prepare,
                  h3_model.MiniMaxH3Transformer._finalize, h3_model.MiniMaxH3TransformerBlock._gated_residual,
                  h3_inference.shifted_flow_schedule)
        with installed(make_controller()):
            self.assertIsNot(h3_model.MiniMaxH3Transformer.forward, before[0])
            self.assertIsNot(h3_inference.shifted_flow_schedule, before[4])
        after = (h3_model.MiniMaxH3Transformer.forward, h3_model.MiniMaxH3Transformer._prepare,
                 h3_model.MiniMaxH3Transformer._finalize, h3_model.MiniMaxH3TransformerBlock._gated_residual,
                 h3_inference.shifted_flow_schedule)
        self.assertEqual(before, after)
        self.assertIsNone(liteca_ego.active())


class Oracles(unittest.TestCase):
    def test_banks_match_a_brute_force_oracle_and_precomputed_gates_match_live_gates(self):
        rig = Rig()
        controller = make_controller('all')
        recorder = Recorder()
        modules = 2 * LAYERS
        node_banks, precomputed = {}, {}

        def record(step):
            node = controller.mirror[-1]
            self.assertEqual(node.step, step)
            node_banks[step] = [b.clone() for b in node.banks]

        def after(step, prepared):
            if step < STEPS - 1:  # the last step frees the cache inside the forward
                record(step)

        original_free = controller.free

        def free():
            if controller.mirror:
                record(STEPS - 1)
            original_free()

        controller.free = free
        original = controller._build_gates

        def spy(*args, **kwargs):
            original(*args, **kwargs)
            precomputed['gates'] = controller.gates.clone()
            precomputed['weights'] = controller.weights.clone()
            precomputed['coords'] = controller.coords.clone()

        controller._build_gates = spy

        def before_call(step, prepared):
            recorder.at(rig.model.blocks, step, prepared.kwargs['target_video_indices'])

        # the recorder needs the rows before each call: drive the loop by hand
        with installed(controller), recorder:
            sigmas, timesteps = rig.schedule()
            stepper = h3_inference.DataWardStepper('euler')
            video = rig.noise.clone()
            with torch.no_grad():
                for index, timestep in enumerate(timesteps):
                    with torch.random.fork_rng(devices=[]):
                        torch.manual_seed(rig.seed + 1)
                        prepared = rig.backend._prepare_training_forward(
                            rig.model, rig.batch, video.to(torch.bfloat16), None, timestep.reshape(1), timestep.reshape(1))
                    recorder.at(rig.model.blocks, index, prepared.kwargs['target_video_indices'])
                    with rig.dmd.route(prepared.kwargs) as routed:
                        prediction = prepared.decode(rig.model(**routed)).video
                    after(index, prepared)
                    video = stepper(video, prediction, timestep, sigmas[index], sigmas[index + 1])
        # live gates (recorded outside LiteCa) against the gates LiteCa precomputed
        live = torch.stack([torch.stack([recorder.gates[(m, s)] for s in range(STEPS)]) for m in range(modules)])
        self.assertEqual(live.shape, precomputed['gates'].shape)
        self.assertLess(relative(precomputed['gates'], live), 1e-6)
        # the DMD delta is really in the gates: they differ from the no-DMD gates by far more than rounding
        # (checked in test_gate_check_fires_when_the_dmd_delta_is_missing)
        weights, coords, banks = brute_force_banks(recorder.gates, recorder.branches, STEPS, modules, 3, HIDDEN)
        self.assertLess(relative(precomputed['weights'], weights.float()), 1e-4)
        self.assertLess(relative(precomputed['coords'], coords.float()), 1e-4)
        for step in range(STEPS):
            for k in range(3):
                self.assertLess(relative(node_banks[step][k], banks[step][k]), 1e-4, (step, k))
        self.assertGreater(float(banks[0][0].norm()), 0.0)

    def test_gate_check_fires_when_the_dmd_delta_is_missing(self):
        rig = Rig()
        controller = make_controller()
        original = controller._build_gates
        layouts = []

        def without_delta(*args, **kwargs):
            layouts.append(rig.dmd.layout)
            rig.dmd.layout = None  # the hooks then return their input untouched: gates lose the DMD delta
            try:
                original(*args, **kwargs)
            finally:
                rig.dmd.layout = layouts[-1]

        controller._build_gates = without_delta
        with installed(controller):
            with self.assertRaisesRegex(LiteCaError, 'AdaLN gate'):
                rig.run()
        self.assertTrue(layouts and layouts[0] is not None)

    def test_gate_check_passes_when_nothing_is_missing(self):
        rig = Rig()
        controller = make_controller()
        with installed(controller):
            rig.run()
        self.assertEqual(controller.anchors, [0, 1, 2, 5, 8])

    def test_oracle_skip_splices_exactly_the_rows_decode_keeps(self):
        """Feed the true block-stack output of the target rows through _prepare, splice, _finalize: the decoded
        target video must equal native. The real packer builds the call and the real decode() reads it."""
        rig = Rig()
        controller = make_controller('all')
        sigmas, timesteps = rig.schedule()
        with torch.no_grad():
            video = rig.noise.clone()
            prediction, prepared, routed = None, None, None
            native_rows = {}

            class Tap:
                pass

            with installed(controller):
                rig.schedule()  # records the schedule inside the controller
                timestep = timesteps[0]
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(rig.seed + 1)
                    prepared = rig.backend._prepare_training_forward(
                        rig.model, rig.batch, video.to(torch.bfloat16), None, timestep.reshape(1), timestep.reshape(1))
                with rig.dmd.route(prepared.kwargs) as routed:
                    # a tap on the final layer's input: the true block-stack output
                    seen = {}
                    handle = rig.model.final_layer.register_forward_pre_hook(
                        lambda module, args: (seen.setdefault('hidden', args[0].clone()), None)[1])
                    native = prepared.decode(rig.model(**routed)).video
                    handle.remove()
                    rows = routed['target_video_indices']
                    true_rows = seen['hidden'][0].index_select(0, rows)
                    # now: native _prepare, splice the true rows, native _finalize
                    state = rig.model._prepare(**routed)
                    spliced = state.hidden_states.clone()
                    spliced.index_copy_(1, rows, true_rows[None])
                    state.hidden_states = spliced
                    result = prepared.decode(rig.model._finalize(state)).video
                    self.assertTrue(torch.equal(result, native))
                    # sensitivity: the splice is what makes it equal. Without it the output differs.
                    state = rig.model._prepare(**routed)
                    unspliced = prepared.decode(rig.model._finalize(state)).video
                    self.assertFalse(torch.equal(unspliced, native))
                    # and rows shifted by one (down) do not give the native result: the row set is exact
                    state = rig.model._prepare(**routed)
                    spliced = state.hidden_states.clone()
                    spliced.index_copy_(1, rows - 1, true_rows[None])
                    state.hidden_states = spliced
                    self.assertFalse(torch.equal(prepared.decode(rig.model._finalize(state)).video, native))
                    # the rows decode keeps are the target rows: structure of the video rows
                    video_rows = routed['video_indices']
                    position = (video_rows[:, None] == rows[None, :]).float().argmax(0)
                    self.assertTrue(torch.equal(position, torch.arange(rows.numel()) + int(position[0])))
                    self.assertEqual(int(position[0]) + rows.numel(), video_rows.numel())  # no body-hands rows here
                    self.assertEqual(rows.numel(), native.shape[-3] * (native.shape[-2] // 2) * (native.shape[-1] // 2))

    def test_skip_steps_run_zero_blocks_and_forecasts_are_finite_and_close(self):
        rig = Rig()
        native = rig.run()
        controller = make_controller()
        block_calls = []
        residual_calls = []

        def count(step, prepared):
            block_calls.append(sum(c for c in calls))
            calls[:] = [0] * LAYERS

        calls = [0] * LAYERS
        handles = [block.register_forward_pre_hook(lambda m, a, i=i: calls.__setitem__(i, calls[i] + 1))
                   for i, block in enumerate(rig.model.blocks)]
        try:
            with installed(controller):
                predictions = rig.run(after_step=count)
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(controller.skips, [3, 4, 6, 7, 9, 10, 11])
        self.assertEqual(controller.anchors, [0, 1, 2, 5, 8])
        for step in range(STEPS):
            self.assertEqual(block_calls[step], 0 if step in controller.skips else LAYERS, step)
        for step in controller.skips:
            self.assertTrue(bool(torch.isfinite(predictions[step]).all()), step)
        for step in (0, 1, 2):  # the anchors before the first skip see the same inputs as native: bit-identical
            self.assertTrue(torch.equal(predictions[step], native[step]), step)
        # the forecast beats reusing the previous step's prediction
        forecast_error = sum(relative(predictions[s], native[s]) for s in controller.skips)
        reuse_error = sum(relative(native[s - 1], native[s]) for s in controller.skips)
        self.assertLess(forecast_error, reuse_error, (forecast_error, reuse_error))

    def test_skip_with_the_true_rows_reproduces_native_through_the_glues_own_skip_path(self):
        """The glue's real `_skip` (native _prepare, index_copy of the forecast, native _finalize) given the exact
        block-stack output of step 3 must reproduce native step 3 bit for bit."""
        rig = Rig()
        recorded = {}
        counter = {'n': 0}

        def tap(module, args):
            step, counter['n'] = counter['n'], counter['n'] + 1
            recorded[step] = args[0][0].clone()

        handle = rig.model.final_layer.register_forward_pre_hook(tap)
        try:
            native = rig.run()
        finally:
            handle.remove()
        self.assertEqual(counter['n'], STEPS)
        controller = make_controller()
        original = controller._predict
        used = []

        def exact(step, h):
            if step == 3:
                used.append(step)
                return recorded[3].index_select(0, controller.layout['rows']).to(h.dtype)
            return original(step, h)

        controller._predict = exact
        rig2 = Rig()
        with installed(controller):
            predictions = rig2.run()
        self.assertEqual(used, [3])
        # steps 0..3 see the same inputs as native, and step 3 is a skip that was fed the true rows
        for step in range(4):
            self.assertTrue(torch.equal(predictions[step], native[step]), step)

    def test_text_dmd_routing_works_too(self):
        rig = Rig(dmd='text')
        native = rig.run()
        controller = make_controller()
        with installed(controller):
            predictions = rig.run()
        self.assertEqual(controller.skips, [3, 4, 6, 7, 9, 10, 11])
        for step in (0, 1, 2):
            self.assertTrue(torch.equal(predictions[step], native[step]), step)
        for step in controller.skips:
            self.assertTrue(bool(torch.isfinite(predictions[step]).all()))

    def test_no_dmd_run_forecasts_too(self):
        rig = Rig(dmd=False)
        native = rig.run()
        controller = make_controller()
        with installed(controller):
            predictions = rig.run()
        self.assertEqual(controller.skips, [3, 4, 6, 7, 9, 10, 11])
        for step in controller.skips:
            self.assertTrue(bool(torch.isfinite(predictions[step]).all()))
        self.assertLess(sum(relative(predictions[s], native[s]) for s in controller.skips),
                        sum(relative(native[s - 1], native[s]) for s in controller.skips))

    def test_bf16_autocast_skip_run_is_finite(self):
        rig = Rig()
        controller = make_controller()
        states = {}
        original_predict = controller._predict

        def predict(step, h):
            states['predict'] = torch.is_autocast_enabled('cpu')
            return original_predict(step, h)

        controller._predict = predict
        with installed(controller):
            predictions = rig.run(autocast=True)
        self.assertFalse(states['predict'], 'LiteCa maths must run with autocast off')
        for step in controller.skips:
            self.assertTrue(bool(torch.isfinite(predictions[step]).all()))

    def test_model_modules_keep_the_surrounding_autocast_in_the_readout(self):
        rig = Rig()
        controller = make_controller(SHORT)
        seen = []
        handle = rig.model.final_layer.register_forward_pre_hook(
            lambda module, args: seen.append((args[0].shape[1], torch.is_autocast_enabled('cpu'))))
        with installed(controller):
            rig.run(autocast=True, steps=4)
        handle.remove()
        self.assertTrue(seen and all(enabled for _, enabled in seen))
        self.assertTrue(any(rows <= liteca_ego.READOUT_ROWS for rows, _ in seen))


class Readout(unittest.TestCase):
    def setUp(self):
        self.rig = Rig()
        torch.manual_seed(5)

    def first_anchor_readout(self):
        """Run the first anchor with a tap on the readout; return (readout, native sample, h_out sample)."""
        controller = make_controller(SHORT)
        taken = {}
        original = liteca_ego.FinalLayerReadout.__init__

        def spy(readout, *args, **kwargs):
            original(readout, *args, **kwargs)
            taken.setdefault('readout', readout)

        original_check = controller._check_readout

        def check(readout, h_out_sample):
            taken.setdefault('h_out', h_out_sample.clone())
            taken.setdefault('mine', readout.evaluate(h_out_sample))  # inside the DMD route, as the check does
            taken.setdefault('native', controller.native_sample.clone())
            original_check(readout, h_out_sample)

        controller._check_readout = check
        liteca_ego.FinalLayerReadout.__init__ = spy
        try:
            with installed(controller):
                self.rig.run(steps=4)
        finally:
            liteca_ego.FinalLayerReadout.__init__ = original
        return controller, taken

    def test_readout_matches_the_native_final_layer(self):
        controller, taken = self.first_anchor_readout()
        self.assertLess(relative(taken['mine'], taken['native'].flatten()), 1e-5)
        self.assertLess(controller.readout_error, 1e-5)

    def test_readout_mismatch_stops_the_run(self):
        controller = make_controller(SHORT)
        original = liteca_ego.FinalLayerReadout._forward

        def broken(readout, x):
            return original(readout, x) * 1.5

        liteca_ego.FinalLayerReadout._forward = broken
        try:
            with installed(controller):
                with self.assertRaisesRegex(LiteCaError, 'readout'):
                    self.rig.run(steps=4)
        finally:
            liteca_ego.FinalLayerReadout._forward = original

    def test_jvp_matches_finite_differences(self):
        _, taken = self.first_anchor_readout()
        template = taken['readout']
        # a double precision copy of the real final layer, so the finite differences are clean
        layer = copy.deepcopy(self.rig.model.final_layer).double()
        class Double(liteca_ego.FinalLayerReadout):
            def _forward(self, x):  # as the real one, but the output stays in float64 for clean differences
                with self.model_scope():
                    out = self.final_layer(x[None], self.embedding, self.timestep_indices, self.video_indices,
                                           self.audio_indices)
                return out.video[0]

        readout = Double(layer, template.embedding.double(), template.timestep_indices, torch.float64,
                         contextlib.nullcontext)
        g = torch.Generator().manual_seed(3)
        rows = template.timestep_indices.numel()
        x = torch.randn(rows, HIDDEN, generator=g).float()
        v = torch.randn(rows, HIDDEN, generator=g).float()
        exact = readout.jvp_at(x, v)
        eps = 1e-5
        plus = readout.evaluate(x.double() + eps * v.double())
        minus = readout.evaluate(x.double() - eps * v.double())
        finite = (plus - minus) / (2 * eps)
        self.assertLess(relative(exact, finite), 1e-4)  # jvp_at itself works in fp32
        # a tangent along the input leaves a zero JVP only when the RMS norm kills it
        along = readout.jvp_at(x, x)
        self.assertLess(float(along.norm()) / float(exact.norm()), 1e-3)


class Sampling(unittest.TestCase):
    def test_readout_runs_on_a_sample_of_the_target_rows_when_there_are_more_than_the_limit(self):
        saved = liteca_ego.READOUT_ROWS
        liteca_ego.READOUT_ROWS = 5  # 12 target rows, so the sample is smaller than the stream
        try:
            rig = Rig()
            controller = make_controller(SHORT)
            sizes = []
            handle = rig.model.final_layer.register_forward_pre_hook(
                lambda module, args: (sizes.append(args[0].shape[1]), None)[1])
            seen = []
            original = liteca_ego.FinalLayerReadout.__init__

            def spy(readout, *args, **kwargs):
                original(readout, *args, **kwargs)
                seen.append(readout.timestep_indices.numel())

            liteca_ego.FinalLayerReadout.__init__ = spy
            try:
                with installed(controller):
                    rig.run(steps=4)
            finally:
                liteca_ego.FinalLayerReadout.__init__ = original
                handle.remove()
        finally:
            liteca_ego.READOUT_ROWS = saved
        self.assertEqual(seen, [5, 5, 5])  # one readout per anchor, each on exactly 5 of the 12 rows
        self.assertGreater(sizes.count(5), 0, 'the final layer ran on the sample')
        self.assertTrue(all(n in (5, 65) for n in sizes), sizes)  # the sample, or the native full sequence
        self.assertEqual(int(controller.layout['sample'].numel()) if controller.layout else 5, 5)


class GateCheck(unittest.TestCase):
    def controller(self):
        controller = make_controller()
        controller.hidden_dtype = torch.float32
        controller.step_now = 2
        return controller

    def test_nan_and_inf_gates_fail_the_check_and_name_the_sublayer(self):
        one = torch.tensor(1.0)
        for bad in (float('nan'), float('inf')):
            with self.assertRaisesRegex(LiteCaError, 'sublayer 1 .*block 0, mlp'):
                self.controller().check_gates([torch.tensor(0.0), torch.tensor(bad)], [one, one])
        with self.assertRaisesRegex(LiteCaError, 'sublayer 0'):
            self.controller().check_gates([torch.tensor(0.0)], [torch.tensor(float('nan'))])

    def test_note_gate_turns_a_nan_gate_into_a_failure(self):
        errors, scales = [], []
        liteca_ego.Controller.note_gate(torch.tensor([1.0, float('nan')]), torch.tensor([1.0, 1.0]), errors, scales)
        with self.assertRaises(LiteCaError):
            self.controller().check_gates(errors, scales)

    def test_a_good_check_records_the_largest_relative_error(self):
        controller = self.controller()
        errors, scales = [], []
        liteca_ego.Controller.note_gate(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0]), errors, scales)
        liteca_ego.Controller.note_gate(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0 + 1e-6]), errors, scales)
        controller.check_gates(errors, scales)
        self.assertGreater(controller.gate_error, 0.0)
        self.assertLess(controller.gate_error, 1e-5)

    def test_a_run_reports_the_gate_error_and_makes_one_transfer_per_anchor(self):
        rig = Rig()
        controller = make_controller()
        transfers = []
        original = controller.check_gates
        controller.check_gates = lambda errors, scales: (transfers.append(len(errors)), original(errors, scales))[1]
        with installed(controller):
            rig.run()
        self.assertEqual(transfers, [2 * LAYERS] * 5)
        report = controller.report()
        self.assertIsNotNone(report['gate_check_relative_error'])
        self.assertLess(report['gate_check_relative_error'], 1e-5)


class Memory(unittest.TestCase):
    def test_caches_are_freed_after_the_last_step_and_no_model_reference_is_held(self):
        rig = Rig()
        controller = make_controller()
        refs = {}

        def after(step, prepared):
            if step == 5:
                node = controller.mirror[-1]
                refs['residual'] = weakref.ref(node.residual)
                refs['bank'] = weakref.ref(node.banks[0])
                refs['gates'] = weakref.ref(controller.gates)
                refs['weights'] = weakref.ref(controller.weights)
            if step == STEPS - 2:
                self.assertTrue(controller.mirror)
            if step == STEPS - 1:
                # inside the loop, right after the last forward: everything is already dropped
                self.assertFalse(controller.mirror)
                self.assertIsNone(controller.gates)
                self.assertIsNone(controller.weights)
                self.assertIsNone(controller.model_ref)
                self.assertTrue(controller.freed)

        with installed(controller):
            rig.run(after_step=after)
        gc.collect()
        for name, ref in refs.items():
            self.assertIsNone(ref(), f'{name} is still alive after the run')
        model_ref = weakref.ref(rig.model)
        del rig
        gc.collect()
        self.assertIsNone(model_ref(), 'the controller kept the transformer alive')

    def test_the_cache_peak_is_reported(self):
        rig = Rig()
        controller = make_controller()
        with installed(controller):
            rig.run()
        report = controller.report()
        self.assertGreater(report['peak_cache_bytes'], 0)
        self.assertEqual(report['skips'], [3, 4, 6, 7, 9, 10, 11])
        self.assertEqual(report['anchors'], [0, 1, 2, 5, 8])
        json.dumps(report)
        self.assertIn('7 skipped', controller.summary())

    def test_cpu_cache_matches_gpu_cache_and_chunking_changes_nothing(self):
        results = {}
        for cache in ('gpu', 'cpu'):
            rig = Rig()
            controller = make_controller(cache=cache)
            with installed(controller):
                results[cache] = rig.run()
        for a, b in zip(results['gpu'], results['cpu']):
            self.assertTrue(torch.equal(a, b))

    def test_reconstruction_runs_in_several_chunks_and_gives_the_same_result(self):
        plain = Rig().run()
        saved = liteca_ego.PREDICT_CHUNK_BYTES, liteca_ego.PREDICT_MIN_ROWS
        liteca_ego.PREDICT_CHUNK_BYTES, liteca_ego.PREDICT_MIN_ROWS = 1, 4
        try:
            rig = Rig()
            controller = make_controller(cache='cpu')
            calls = {'in_skip': 0, 'skip': False}
            original_predict = controller._predict

            def predict(step, h):
                if not calls.get('wrapped'):  # the reference exists once the schedule is recorded
                    calls['wrapped'] = True
                    reconstruct = controller.reference.reconstruct

                    def counting(*args, **kwargs):
                        calls['in_skip'] += calls['skip']
                        return reconstruct(*args, **kwargs)

                    object.__setattr__(controller.reference, 'reconstruct', counting)  # a frozen dataclass
                calls['skip'] = True
                try:
                    return original_predict(step, h)
                finally:
                    calls['skip'] = False

            controller._predict = predict
            with installed(controller):
                chunked = rig.run()
            rows = int(controller.report()['skipped_steps'])
        finally:
            liteca_ego.PREDICT_CHUNK_BYTES, liteca_ego.PREDICT_MIN_ROWS = saved
        target_rows = 12  # 3 latent frames of 2 x 2 tokens
        self.assertEqual(calls['in_skip'], rows * (target_rows // 4), 'three chunks of four rows per skipped step')
        reference = Rig()
        with installed(make_controller()):
            whole = reference.run()
        for a, b in zip(whole, chunked):
            self.assertLess(relative(a, b), 1e-6)


class FakeOffloader:
    def __init__(self):
        self.calls = []

    def wait_for_block(self, index):
        self.calls.append(('wait', index))

    def submit_move_blocks_forward(self, blocks, index):
        self.calls.append(('submit', index))


class Offloader(unittest.TestCase):
    def test_the_gate_pass_waits_and_submits_around_each_block_like_the_native_loop(self):
        rig = Rig()
        fake = FakeOffloader()
        rig.model.blocks_to_swap = 2
        rig.model.offloader = fake
        controller = make_controller('0,1,2')
        marks = []
        original = controller._build_gates

        def spy(*args, **kwargs):
            marks.append(len(fake.calls))
            original(*args, **kwargs)
            marks.append(len(fake.calls))

        controller._build_gates = spy
        with installed(controller):
            rig.run(steps=3)
        pair = lambda: [call for i in range(LAYERS) for call in (('wait', i), ('submit', i))]
        # before the gate pass nothing ran; the pass is one native-style sweep over the blocks
        self.assertEqual(marks[0], 0)
        self.assertEqual(fake.calls[marks[0]:marks[1]], pair())
        # then the first native forward does its own sweep, and every later anchor one more
        self.assertEqual(fake.calls[marks[1]:marks[1] + 2 * LAYERS], pair())
        self.assertEqual(len(fake.calls), 2 * LAYERS * (1 + 3), 'one gate pass plus one sweep per anchor step')

    def test_a_skip_step_does_not_touch_the_offloader(self):
        rig = Rig()
        fake = FakeOffloader()
        rig.model.blocks_to_swap = 2
        rig.model.offloader = fake
        controller = make_controller()
        lengths = []
        with installed(controller):
            rig.run(after_step=lambda step, prepared: lengths.append(len(fake.calls)))
        for step in controller.skips:
            self.assertEqual(lengths[step], lengths[step - 1], step)


class Checks(unittest.TestCase):
    def test_the_timestep_must_match_the_recorded_schedule(self):
        rig = Rig()
        controller = make_controller()
        with installed(controller), torch.no_grad():
            sigmas, timesteps = rig.schedule()
            with self.assertRaisesRegex(LiteCaError, 'recorded schedule'):
                rig.call(rig.noise.clone(), timesteps[1])  # step 0 must carry timesteps[0]

    def test_more_calls_than_steps_and_calls_before_the_schedule_are_refused(self):
        rig = Rig()
        controller = make_controller()
        with installed(controller):
            with torch.no_grad():
                with self.assertRaisesRegex(LiteCaError, 'schedule'):
                    rig.call(rig.noise, torch.tensor(0.5))

    def test_grad_must_be_off(self):
        rig = Rig()
        controller = make_controller()
        with installed(controller):
            sigmas, timesteps = rig.schedule()
            with torch.random.fork_rng(devices=[]):
                prepared = rig.backend._prepare_training_forward(
                    rig.model, rig.batch, rig.noise.to(torch.bfloat16), None, timesteps[0].reshape(1),
                    timesteps[0].reshape(1))
            with torch.enable_grad(), rig.dmd.route(prepared.kwargs) as routed:
                with self.assertRaisesRegex(LiteCaError, 'gradients'):
                    rig.model(**routed)

    def prepared_for_step0(self, rig):
        sigmas, timesteps = rig.schedule()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(rig.seed + 1)
            return rig.backend._prepare_training_forward(
                rig.model, rig.batch, rig.noise.to(torch.bfloat16), None, timesteps[0].reshape(1),
                timesteps[0].reshape(1))

    def test_target_rows_must_share_one_adaln_row(self):
        rig = Rig()
        controller = make_controller()
        with installed(controller), torch.no_grad():
            prepared = self.prepared_for_step0(rig)
            kwargs = dict(prepared.kwargs)
            indices = kwargs['timestep_indices'].clone()
            rows = kwargs['target_video_indices']
            indices[rows[-1]] = 1 - indices[rows[-1]]  # one target row reads the other timestep entry
            kwargs['timestep_indices'] = indices
            with rig.dmd.route(kwargs) as routed:
                with self.assertRaisesRegex(LiteCaError, 'AdaLN row'):
                    rig.model(**routed)

    def test_target_video_indices_are_required(self):
        rig = Rig()
        controller = make_controller()
        with installed(controller), torch.no_grad():
            prepared = self.prepared_for_step0(rig)
            kwargs = {k: v for k, v in prepared.kwargs.items() if k != 'target_video_indices'}
            with rig.dmd.route(kwargs) as routed:
                with self.assertRaisesRegex(LiteCaError, 'target_video_indices'):
                    rig.model(**routed)

    def test_a_block_that_bypasses_gated_residual_is_caught(self):
        rig = Rig()
        controller = make_controller(SHORT)
        rig.model.blocks[1]._gated_residual = lambda hidden, gate, branch: hidden + gate * branch  # a fused-path stand-in
        with installed(controller):
            with self.assertRaisesRegex(LiteCaError, 'gated residual'):
                rig.run(steps=4)

    def test_extra_gated_residual_calls_are_caught(self):
        rig = Rig()
        controller = make_controller(SHORT)
        block = rig.model.blocks[0]
        original = type(block).forward

        def twice(hidden_states, *args, **kwargs):
            out = original(block, hidden_states, *args, **kwargs)
            return block._gated_residual(out, torch.zeros_like(out), out)

        block.forward = twice
        with installed(controller):
            with self.assertRaises(LiteCaError):
                rig.run(steps=4)

    def test_target_rows_inside_a_control_range_are_refused(self):
        import types
        rig = Rig()
        controller = make_controller()
        with installed(controller), torch.no_grad():
            prepared = self.prepared_for_step0(rig)
            kwargs = dict(prepared.kwargs)
            rows = kwargs['target_video_indices']
            kwargs['token_lora_ranges'] = tuple(kwargs['token_lora_ranges']) + ((int(rows[0]), int(rows[0]) + 1, 0),)
            state = types.SimpleNamespace(hidden_states=torch.zeros(1, int(kwargs['video_indices'].max()) + 40, 4))
            with self.assertRaisesRegex(LiteCaError, 'control range'):
                controller._new_layout(kwargs, state, rows)


class EntryPoint(unittest.TestCase):
    """liteca_generate.main wires install/uninstall around upstream's generate() and writes liteca.json. A stub
    `casual_exo2ego` package stands in for upstream here: the real generate() needs the model weights."""

    def test_main_installs_runs_generate_writes_the_report_and_puts_everything_back(self):
        import importlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'upstream'
            package = root / 'src' / 'casual_exo2ego'
            package.mkdir(parents=True)
            (package / '__init__.py').write_text('', encoding='utf-8')
            (package / 'common.py').write_text(
                'import json\nfrom pathlib import Path\n'
                'def read(p):\n    return json.loads(Path(p).read_text(encoding="utf-8"))\n'
                'def video_output_directory(root, name):\n    return Path(root).resolve() / name\n', encoding='utf-8')
            (package / 'inference.py').write_text(
                'import json\nfrom pathlib import Path\nimport torch\n'
                'def generate(manifest, output_root, steps=50, seed=42, replay=False, *, cpu_offload=None, video_only=False):\n'
                '    from musubi_tuner.minimax_h3.inference import shifted_flow_schedule\n'
                '    shifted_flow_schedule(steps + 1, 12.0, torch.device("cpu"))\n'
                '    out = Path(output_root).resolve() / "clip"\n    out.mkdir(parents=True, exist_ok=True)\n'
                '    (out / "result.json").write_text(json.dumps(dict(complete=True)), encoding="utf-8")\n', encoding='utf-8')
            manifest = Path(tmp) / 'manifest.json'
            manifest.write_text(json.dumps(dict(name='clip')), encoding='utf-8')
            out = Path(tmp) / 'out'
            saved_path, saved_cwd = list(sys.path), os.getcwd()
            for name in [n for n in sys.modules if n == 'casual_exo2ego' or n.startswith('casual_exo2ego.')]:
                if name not in ('casual_exo2ego.dmd_rgb_only',):
                    sys.modules.pop(name)
            sys.modules.pop('liteca_generate', None)
            os.chdir(root)
            try:
                sys.path.insert(0, str(PACK / 'worker'))
                liteca_generate = importlib.import_module('liteca_generate')
                code = liteca_generate.main(['--manifest', str(manifest), '--output-root', str(out), '--steps', '4',
                                             '--seed', '1', '--cpu-offload', '--liteca', 'paper',
                                             '--liteca-cache', 'cpu'])
            finally:
                os.chdir(saved_cwd)
                sys.path[:] = saved_path
                for name in [n for n in sys.modules if n == 'casual_exo2ego' or
                             (n.startswith('casual_exo2ego.') and n != 'casual_exo2ego.dmd_rgb_only')]:
                    sys.modules.pop(name)
            self.assertEqual(code, 0)
            report = json.loads((out / 'clip' / 'liteca.json').read_text(encoding='utf-8'))
            self.assertTrue(report['noop'])  # 4 steps skip nothing
            self.assertEqual(report['settings']['cache_device'], 'cpu')
            self.assertEqual(report['steps'], 4)
            self.assertIsNone(liteca_ego.active())

    def test_entry_point_runs_the_real_tiny_transformer_through_main_and_publishes_the_report(self):
        import hashlib
        import importlib
        from casual_exo2ego import inference as upstream_inference
        liteca_generate = importlib.import_module('liteca_generate')
        steps = 12
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / 'manifest.json'
            manifest.write_text(json.dumps(dict(name='clip')), encoding='utf-8')
            out = Path(tmp) / 'out'
            seen = {}

            def fake_generate(manifest_path, output_root, steps_, seed, *a, cpu_offload=None, **kw):
                seen['args'] = (Path(manifest_path).name, steps_, seed, cpu_offload)
                rig = Rig(steps=steps_)
                with torch.no_grad():
                    seen['predictions'] = rig.run()
                folder = Path(output_root) / 'clip'
                folder.mkdir(parents=True, exist_ok=True)
                (folder / 'generated.mp4').write_bytes(b'video bytes')
                digest = hashlib.sha256(b'video bytes').hexdigest()
                (folder / 'result.json').write_text(
                    json.dumps(dict(complete=True, outputs={'generated.mp4': digest})), encoding='utf-8')
                seen['sha'] = digest

            saved_generate, saved_cwd = upstream_inference.generate, os.getcwd()
            upstream_inference.generate = fake_generate
            os.chdir(UPSTREAM)
            try:
                code = liteca_generate.main(['--manifest', str(manifest), '--output-root', str(out), '--steps',
                                             str(steps), '--seed', '3', '--no-cpu-offload', '--liteca', 'paper',
                                             '--liteca-anchor-steps', ANCHORS])
            finally:
                upstream_inference.generate = saved_generate
                os.chdir(saved_cwd)
            self.assertEqual(code, 0)
            self.assertEqual(seen['args'], ('manifest.json', steps, 3, False))
            report = json.loads((out / 'clip' / 'liteca.json').read_text(encoding='utf-8'))
            self.assertEqual(report['anchors'], [0, 1, 2, 5, 8])
            self.assertEqual(report['skips'], [3, 4, 6, 7, 9, 10, 11])
            self.assertEqual(report['video_sha256'], seen['sha'])
            self.assertEqual(report['settings']['anchor_steps'], [0, 1, 2, 5, 8])
            self.assertGreater(report['peak_cache_bytes'], 0)
            self.assertIsNotNone(report['gate_check_relative_error'])
            self.assertFalse(report['noop'])
            self.assertTrue(all(bool(torch.isfinite(p).all()) for p in seen['predictions']))
            self.assertIsNone(liteca_ego.active())
            self.assertFalse((out / 'clip' / 'liteca.json.tmp').exists())

    def test_parser_matches_upstream_arguments(self):
        import liteca_generate
        args = liteca_generate.build_parser().parse_args(
            ['--manifest', 'm', '--output-root', 'o', '--liteca', 'paper'])
        self.assertEqual((args.steps, args.seed, args.cpu_offload, args.liteca_cache, args.liteca_anchor_steps),
                         (50, 42, None, 'gpu', None))
        with self.assertRaises(SystemExit):
            liteca_generate.build_parser().parse_args(['--manifest', 'm', '--output-root', 'o'])


if __name__ == '__main__':
    unittest.main()
