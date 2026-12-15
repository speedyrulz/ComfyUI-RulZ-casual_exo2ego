#!/usr/bin/env python
"""Worker for the ComfyUI-RulZ-casual_exo2ego node pack.

Runs inside <home>/venv with the current directory set to <home>/upstream (the patched clone of
https://github.com/ShihMengLi/casual_exo2ego). It reuses upstream's own entry points: the demo's person
detection and tracking, then `pipeline.prepare` and `pipeline.infer`, which start each stage as its own
subprocess. Every subcommand ends by printing one line:  EXO2EGO_RESULT <json>

The environment (PYTHONPATH, cache folders, thread caps and so on) is set up by the node, as upstream's
run.sh does. Nothing heavy is imported at module level so the helpers can be tested without upstream.
"""
import argparse
import gc
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exo2ego_shared as shared  # noqa: E402

DEMO_MAX_LONG_SIDE = 1920  # the demo's resize target, kept; the demo's 100-frame cap is not applied


class WorkerError(ValueError):
    """A problem with the input or setup that the user can fix; shown without a traceback."""


# ---------------------------------------------------------------- small helpers

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def check_profile(profile):
    """The profile is chosen by environment variable inside upstream; it must match the argument."""
    if profile not in shared.PROFILES:
        raise WorkerError(f'Unknown profile {profile!r}.')
    actual = os.environ.get('EXO2EGO_PROFILE') or 'bf16'
    if actual != profile:
        raise WorkerError(f'EXO2EGO_PROFILE is {actual!r} but the command asked for {profile!r}.')


def check_clip(info):
    """The demo's input checks without its 100-frame cap."""
    if info['frames'] < shared.MIN_FRAMES:
        raise WorkerError(f'Use a clip with at least {shared.MIN_FRAMES} frames.')
    if min(info['width'], info['height']) < 64:
        raise WorkerError('Use a video at least 64 pixels wide and tall.')


def required_weights(command, profile):
    """Paths under weights/ that a command reads."""
    base = {
        'detect': ['body/sam3/sam3.pt'],
        'prepare': ['body/sam3/sam3.pt', 'body/moge-2-vitl-normal/model.pt',
                    'body/sam-3d-body-dinov3/model.ckpt', 'body/sam-3d-body-dinov3/model_config.yaml',
                    'body/sam-3d-body-dinov3/assets/mhr_model.pt',
                    'body-models/smplx/SMPLX_NEUTRAL.npz', 'body-models/smplx_vert_segmentation.json',
                    'pi3x/config.json', 'pi3x/model.safetensors', 'h3/minimax_h3_video_vae_fp16.safetensors'],
        'generate': ['ego_adapter.safetensors', 'h3/minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors',
                     'h3/minimax_h3_video_vae_fp16.safetensors'],
    }
    base_model = ('h3/minimax_h3_ref2va_pruned_int8_convrot.safetensors' if profile == 'quantized'
                  else 'h3/minimax_h3_ref2va_pruned_bf16.safetensors')
    qwen = ('h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors' if profile == 'quantized'
            else 'h3/qwen3vl_32b_minimax_h3_bf16.safetensors')
    files = list(base[command])
    if command == 'prepare':
        files.append(qwen)
    if command == 'generate':
        files.append(base_model)
    return files


def check_weights(weights, command, profile):
    missing = [p for p in required_weights(command, profile) if not (Path(weights) / p).is_file()]
    if missing:
        raise WorkerError('Missing model files under ' + str(weights) + ': ' + ', '.join(missing) +
                          '. Run install.sh again to see where to get each one.')


DETECT_META = 'detect_meta.json'


def checkpoint_identity(path):
    """Size and mtime_ns of a checkpoint, so a replaced SAM 3 file invalidates cached tracking."""
    st = os.stat(path)
    return dict(size=st.st_size, mtime_ns=st.st_mtime_ns)


def write_detect_meta(folder, settings, checkpoint):
    tmp = Path(folder) / (DETECT_META + '.tmp')
    tmp.write_text(json.dumps(dict(settings=settings, sam3=checkpoint), sort_keys=True), encoding='utf-8')
    tmp.replace(Path(folder) / DETECT_META)


def cached_detection(folder, implementation, settings_fn=None, checkpoint_fn=None):
    """Return selection.json when it and the tracking cache are valid for this clip, else None.

    Valid means: same clip bytes, upstream's tracking schema and implementation, the masks file matches its
    receipt, the receipt's settings equal the current ones, and the SAM 3 checkpoint is the one that made the
    cache (size and mtime_ns, recorded in a sidecar after a successful detect).
    """
    folder = Path(folder)
    clip, selection_path = folder / 'clip.mp4', folder / 'selection.json'
    receipt_path, masks = folder / 'tracking.json', folder / 'tracking.npz'
    if not all(p.is_file() for p in (clip, selection_path, receipt_path, masks, folder / 'frame.png')):
        return None
    try:
        selection, receipt = read_json(selection_path), read_json(receipt_path)
        clip_sha = file_sha256(clip)
        if selection.get('source_sha256') != clip_sha or receipt.get('source_sha256') != clip_sha:
            return None
        if receipt.get('schema') != 'casual_sam3_tracking_v1' or receipt.get('implementation') != implementation():
            return None
        if receipt.get('masks_sha256') != file_sha256(masks):
            return None
        if settings_fn is not None or checkpoint_fn is not None:
            meta = read_json(folder / DETECT_META) if (folder / DETECT_META).is_file() else None
            if meta is None:
                return None
            if settings_fn is not None and (receipt.get('settings') != settings_fn() or meta.get('settings') != settings_fn()):
                return None
            if checkpoint_fn is not None and meta.get('sam3') != checkpoint_fn():
                return None
    except (OSError, ValueError, KeyError):
        return None
    return selection


@contextmanager
def job_lock(folder, shared_lock=False, message='Waiting for another run on this clip...', name='.lock'):
    """flock on <folder>/<name>: exclusive for writers, shared for readers.

    Lock order, always: the job lock (<job>/.lock) first, then the data-root lock (<job>/<data_root>.lock), then
    upstream's own preparation_lock inside the prepared folder.
    """
    import fcntl
    path = Path(folder) / name
    with open(path, 'a') as handle:
        mode = fcntl.LOCK_SH if shared_lock else fcntl.LOCK_EX
        try:
            fcntl.flock(handle, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            print(message, flush=True)
            fcntl.flock(handle, mode)
        yield


def start_parent_watch(parent_pid, on_dead, interval=1.0):
    """Daemon thread: call on_dead() once when parent_pid no longer exists (compare demo guard_parent)."""
    def alive():
        try:
            os.kill(parent_pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def watch():
        while alive():
            time.sleep(interval)
        on_dead()

    thread = threading.Thread(target=watch, name='exo2ego-parent-watch', daemon=True)
    thread.start()
    return thread


def group_members(pgid, own):
    """Pids of the other processes in process group pgid (Linux: scan /proc/*/stat)."""
    pids = []
    for entry in os.listdir('/proc'):
        if not entry.isdigit() or int(entry) == own:
            continue
        try:
            stat = Path('/proc', entry, 'stat').read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        fields = stat[stat.rindex(')') + 2:].split()  # state, ppid, pgrp, ...
        if len(fields) > 2 and fields[0] != 'Z' and int(fields[2]) == pgid:
            pids.append(int(entry))
    return pids


def kill_own_group(grace=10.0, exit_fn=os._exit):
    """The parent is gone: end the stage subprocesses of this worker (one process group), then ourselves.

    Runs in a watcher thread, where signal.signal() is not allowed, so it never touches our own handlers: it
    signals every other member of the group by pid and ends the process with os._exit.
    """
    own = os.getpid()
    print('The ComfyUI process is gone; stopping the worker.', flush=True)
    if os.getpgrp() == own:  # we lead our own group: take the stage subprocesses down with us
        members = group_members(own, own)
        for pid in members:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline and any(p in group_members(own, own) for p in members):
            time.sleep(0.1)
        for pid in group_members(own, own):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    exit_fn(1)  # not our own group (manual run): only ourselves


# ---------------------------------------------------------------- upstream setup

def setup_upstream():
    """Make upstream's packages importable (run.sh sets PYTHONPATH; this also covers a manual run)."""
    root = Path.cwd()
    if not (root / 'src' / 'casual_exo2ego').is_dir():
        raise WorkerError(f'Run the worker from the upstream clone (src/casual_exo2ego not found in {root}).')
    for path in (root / 'src', root / 'demo'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return root


def demo_module():
    """Upstream's demo person_worker, with the demo's frame cap replaced."""
    setup_upstream()
    import person_worker
    person_worker.check_video = check_clip
    return person_worker


def selection_summary(folder, selection):
    source = selection['source']
    return dict(folder=str(folder), clip=str(folder / 'clip.mp4'), frame=str(folder / 'frame.png'),
                selection=str(folder / 'selection.json'), people=selection['people'],
                seed_frame=selection['seed_frame'], tracking_image_hw=selection['tracking_image_hw'],
                frames=source['frames'], width=source['width'], height=source['height'],
                fps=source.get('fps'), resized=bool(selection.get('resized')))


# ---------------------------------------------------------------- subcommands

def current_tracking_id(folder):
    return shared.tracking_id(file_sha256(Path(folder) / 'tracking.json'), file_sha256(Path(folder) / 'tracking.npz'))


def current_settings():
    from casual_exo2ego import tracking
    from EgoX.datasets.davis.body4d import run
    return tracking.settings(run.parse_args([]))


def validated_detection(folder, root):
    """selection.json of a valid cached detection, or None. Uses upstream's own implementation id and settings."""
    from casual_exo2ego import tracking
    return cached_detection(folder, tracking.implementation, current_settings,
                            lambda: checkpoint_identity(root / 'weights' / 'body' / 'sam3' / 'sam3.pt'))


def cmd_detect(args):
    folder = Path(args.folder).resolve()
    if not (folder / 'clip.mp4').is_file():
        raise WorkerError(f'{folder / "clip.mp4"} not found.')
    root = setup_upstream()
    check_weights(root / 'weights', 'detect', 'bf16')
    with job_lock(folder):  # two ComfyUI servers may share this install
        selection = validated_detection(folder, root)
        if selection is not None:
            print('Detection and tracking are cached for this clip.', flush=True)
        else:
            for name in ('selection.json', 'tracking.json', 'tracking.npz', 'frame.png', DETECT_META):
                (folder / name).unlink(missing_ok=True)
            worker = demo_module()
            resources = worker.detect(folder)
            print('People detected; tracking all of them with SAM 3.', flush=True)
            worker.track_upload(folder, resources)
            del resources
            gc.collect()
            write_detect_meta(folder, current_settings(),
                              checkpoint_identity(root / 'weights' / 'body' / 'sam3' / 'sam3.pt'))
            selection = read_json(folder / 'selection.json')
        tid = current_tracking_id(folder)
    return dict(command='detect', tracking_id=tid, **selection_summary(folder, selection))


def cmd_prepare(args):
    check_profile(args.profile)
    folder = Path(args.folder).resolve()
    root = setup_upstream()
    check_weights(root / 'weights', 'prepare', args.profile)
    if not (folder / 'selection.json').is_file():
        raise WorkerError('Run "Exo2Ego detect people" on this clip first.')
    clip = folder / 'clip.mp4'
    worker = demo_module()
    from casual_exo2ego.common import read
    from casual_exo2ego.pipeline import prepare
    # A shared lock keeps a detection on the same clip from replacing the tracking cache while it is read.
    with job_lock(folder, shared_lock=True):
        selection = validated_detection(folder, root)
        if selection is None:
            raise WorkerError('The detection for this clip is missing or out of date. Run "Exo2Ego detect people" again.')
        if args.person not in [p['track_id'] for p in selection['people']]:
            found = ', '.join(str(p['track_id']) for p in selection['people'])
            raise WorkerError(f'Person {args.person} was not detected. Detected people: {found}.')
        frames = shared.choose_frames(selection['source']['frames'], args.start, args.frames)
        tid = current_tracking_id(folder)
        data_root = folder / shared.data_root_name(args.person, args.start, frames, args.profile, tid)
        options = dict(track=args.person, start=args.start, frames=frames, max_frames=shared.MAX_FRAMES,
                       cpu_offload=args.cpu_offload, tracking_cache=folder)  # body then does not load SAM 3 again
        # Two prepares of the same request must not run together: one exclusive lock per data root, taken
        # after the job lock (see job_lock for the order).
        with job_lock(folder, name=data_root.name + '.lock',
                      message='Waiting for another preparation of this person and range...'):
            # As the demo does: reconstruct the body first, check it is still the same person, then finish.
            prepare(clip, data_root, until='body', **options)
            prepared = data_root / shared.CLIP_NAME
            worker.verify_person(selection, read(prepared / 'body' / shared.CLIP_NAME / 'people.json'), args.person)
            manifest = prepare(clip, data_root, **options)
    manifest_data = read(manifest)
    if manifest_data['sample'] != f'{shared.CLIP_NAME}/track_{args.person}':
        raise RuntimeError('Prepared conditioning does not belong to the selected person.')
    renders = prepared / 'renders'
    return dict(command='prepare', profile=args.profile, person=args.person, start=args.start, frames=frames,
                data_root=str(data_root), prepared=str(prepared), manifest=str(manifest), tracking_id=tid,
                overlay=str(prepared / 'body' / shared.CLIP_NAME / 'overlay.jpg'),
                renders={'prior': str(renders / 'prior.mp4'), 'body': str(renders / 'body4d.mp4'),
                         'lattice': str(renders / 'lattice.mp4'),
                         'camera_frustum': str(renders / 'camera_frustum.mp4')},
                fps=manifest_data.get('fps'))


def cpu_offload_flags(value):
    """upstream's cpu_offload_args: nothing for 'upstream default', else the matching flag."""
    return [] if value is None else ['--cpu-offload' if value else '--no-cpu-offload']


def liteca_command(args, manifest, out, python=None):
    """The command that runs upstream's generate() with LiteCa, in place of `infer`'s own subprocess: the same
    interpreter and the same upstream arguments, plus the LiteCa ones."""
    command = [python or sys.executable, '-B', str(Path(__file__).resolve().parent / 'liteca_generate.py'),
               '--manifest', str(manifest), '--output-root', str(out), '--steps', str(args.steps),
               '--seed', str(args.seed), *cpu_offload_flags(args.cpu_offload),
               '--liteca', args.liteca, '--liteca-cache', args.liteca_cache]
    if args.liteca_anchor_steps:
        command += ['--liteca-anchor-steps', args.liteca_anchor_steps]
    return command


def liteca_report(output, receipt, preset):
    """liteca.json, only if it belongs to the video in result.json (upstream releases its lock before the report is
    written, so an interrupted rerun could leave an old report beside a new video)."""
    report = output / 'liteca.json'
    try:
        data = read_json(report) if report.is_file() else None
    except ValueError:
        data = None
    wanted = (receipt.get('outputs') or {}).get('generated.mp4')
    if isinstance(data, dict) and wanted and data.get('video_sha256') == wanted:
        data['report'] = str(report)
        return data
    print('[LiteCa] warning: no LiteCa report matches this video, so none is attached.', flush=True)
    return dict(settings=dict(preset=preset), report_missing=True)


def cmd_generate(args):
    if args.liteca == 'off' and (args.liteca_cache != 'gpu' or args.liteca_anchor_steps):
        raise WorkerError('--liteca-cache and --liteca-anchor-steps need --liteca paper.')
    if args.liteca_anchor_steps:
        shared.parse_anchor_steps(args.liteca_anchor_steps)  # a bad list stops here, before any model loads
    import fcntl
    check_profile(args.profile)
    root = setup_upstream()
    check_weights(root / 'weights', 'generate', args.profile)
    manifest, out = Path(args.manifest).resolve(), Path(args.out).resolve()
    if not manifest.is_file():
        raise WorkerError(f'{manifest} not found. Run "Exo2Ego prepare guides" first.')
    from casual_exo2ego.common import read
    from casual_exo2ego.pipeline import infer, preparation_lock
    data_root = Path(args.data_root).resolve()
    # Lock order: data-root lock (shared), then upstream's preparation_lock (shared) as its `infer` command does.
    with job_lock(data_root.parent, shared_lock=True, name=data_root.name + '.lock',
                  message='Waiting for a preparation of this clip to finish...'):
        with preparation_lock(manifest.parent, fcntl.LOCK_SH):
            if args.liteca == 'off':
                infer(manifest, out, steps=args.steps, seed=args.seed, cpu_offload=args.cpu_offload)
            else:
                # Same locks, same process group and environment as `infer`'s subprocess.
                subprocess.run(liteca_command(args, manifest, out), check=True)
    output = out / shared.CLIP_NAME
    receipt = read(output / 'result.json')
    if not receipt.get('complete'):
        raise RuntimeError('Generation did not complete.')
    result = dict(command='generate', profile=args.profile, output=str(output), video=str(output / 'generated.mp4'),
                  result=str(output / 'result.json'), latents=str(output / 'generated.safetensors'),
                  fps=receipt['fps'], frames=receipt['frames'], seconds=receipt.get('seconds'),
                  peak_gpu_bytes=receipt.get('peak_gpu_bytes'), steps=args.steps, seed=args.seed)
    if args.liteca != 'off':
        result['liteca'] = liteca_report(output, receipt, args.liteca)
    return result


# ---------------------------------------------------------------- command line

def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    def offload(p):
        p.add_argument('--cpu-offload', action=argparse.BooleanOptionalAction, default=None,
                       help="Stream Qwen and H3 blocks from RAM (default: upstream's setting, off).")

    d = sub.add_parser('detect', help='Find the people in <folder>/clip.mp4 and track them with SAM 3.')
    d.add_argument('--folder', required=True, type=Path)

    p = sub.add_parser('prepare', help='Reconstruct the chosen person and write the conditioning.')
    p.add_argument('--folder', required=True, type=Path)
    p.add_argument('--person', required=True, type=int, choices=(1, 2, 3))
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--frames', default='auto', help='auto, or one of ' + ', '.join(map(str, shared.FRAME_WINDOWS)))
    p.add_argument('--profile', required=True, choices=shared.PROFILES)
    offload(p)

    g = sub.add_parser('generate', help='Run the denoising from a prepared manifest.')
    g.add_argument('--manifest', required=True, type=Path)
    g.add_argument('--data-root', required=True, type=Path, help='The preparation folder (for its lock).')
    g.add_argument('--out', required=True, type=Path)
    g.add_argument('--steps', type=int, default=50)
    g.add_argument('--seed', type=int, default=42)
    g.add_argument('--profile', required=True, choices=shared.PROFILES)
    offload(g)
    g.add_argument('--liteca', choices=('off',) + shared.LITECA_PRESETS, default='off',
                   help='LiteCa feature caching: skips most block-stack runs; faster, with softer fine texture.')
    g.add_argument('--liteca-cache', choices=shared.LITECA_CACHES, default='gpu',
                   help='Where the LiteCa history lives.')
    g.add_argument('--liteca-anchor-steps', default=None,
                   help="Testing and tuning only: 'all' or an explicit comma list such as 0,1,2,5,8 "
                        "instead of the preset's schedule. Give each list its own --out folder: only the node "
                        "derives folder names, and a second run in the same folder overwrites the first.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass
    parent = os.environ.get('EXO2EGO_PARENT_PID')
    if parent and os.name == 'posix' and parent.isdigit():
        start_parent_watch(int(parent), kill_own_group)
    try:
        result = {'detect': cmd_detect, 'prepare': cmd_prepare, 'generate': cmd_generate}[args.command](args)
    except Exception as exc:  # noqa: BLE001 - every failure must end in one parseable line
        traceback.print_exc()
        print(shared.ERROR_PREFIX + json.dumps(dict(message=str(exc) or type(exc).__name__,
                                                    kind=type(exc).__name__)), flush=True)
        return 2 if isinstance(exc, (WorkerError, ValueError)) else 1
    print(shared.format_result(result), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
