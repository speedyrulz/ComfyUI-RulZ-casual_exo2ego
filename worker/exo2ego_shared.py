"""Pure helpers shared by the ComfyUI nodes and the worker. Standard library only.

The worker runs in its own venv and the nodes run in ComfyUI, so anything both sides must agree
on (folder names, frame windows, the result line) lives here and imports nothing heavy.
"""
import json
import os
from pathlib import Path

PROFILES = ('bf16', 'quantized')
DEFAULT_PROFILE = 'quantized'

# Upstream accepts windows of 17n + 5 frames. The demo caps them at 100 source frames; the CLI allows 107.
MAX_FRAMES = 107
MIN_FRAMES = 22
FRAME_WINDOWS = tuple(range(MIN_FRAMES, MAX_FRAMES + 1, 17))  # 22, 39, 56, 73, 90, 107

# LiteCa (feature caching in generate): the presets and cache devices the worker accepts.
LITECA_PRESETS = ('paper',)
LITECA_CACHES = ('gpu', 'cpu')

STAGES = ('body', 'scene', 'camera', 'render', 'vae', 'qwen', 'validate')

RESULT_PREFIX = 'EXO2EGO_RESULT '
ERROR_PREFIX = 'EXO2EGO_ERROR '

# The pinned upstream commit that profile.patch applies to.
UPSTREAM_COMMIT = 'e792f71323f488ec0744756e2df82d7a1e5faf1d'

# Upstream's name for the working copy of the clip. The data folder holds <data_root>/clip/...
CLIP_NAME = 'clip'


def resolve_home(environ=None):
    """The worker home: EXO2EGO_HOME, else ~/casual_exo2ego."""
    environ = os.environ if environ is None else environ
    return Path(environ.get('EXO2EGO_HOME') or '~/casual_exo2ego').expanduser()


def choose_frames(total, start, frames):
    """Resolve 'auto' or a number to a frame count, with upstream's rules for a 17n + 5 window."""
    total, start = int(total), int(start)
    if start < 0:
        raise ValueError('Start frame must not be negative.')
    windows = ', '.join(map(str, FRAME_WINDOWS))
    if frames in (None, 'auto'):
        frames = min(MAX_FRAMES, 5 + 17 * ((total - start - 5) // 17))
        if frames < MIN_FRAMES:
            raise ValueError(f'Starting at frame {start} leaves too few frames: the clip has {total} and '
                             f'at least {MIN_FRAMES} are needed.')
    frames = int(frames)
    if frames not in FRAME_WINDOWS:
        raise ValueError(f'Frames must be one of {windows}.')
    if start + frames > total:
        raise ValueError(f'{frames} frames from frame {start} do not fit in a clip of {total} frames.')
    return frames


def tracking_id(tracking_json_sha256, tracking_npz_sha256):
    """12 hex characters identifying the tracking cache: upstream's sample.json stores the sha256 of both files."""
    import hashlib
    return hashlib.sha256((tracking_json_sha256 + tracking_npz_sha256).encode('ascii')).hexdigest()[:12]


def data_root_name(person, start, frames, profile, tid):
    """Folder name for one preparation. Upstream refuses to reuse a root whose selection changed (its sample.json
    stores the tracking-cache hashes) and its stage receipts do not record the model profile, so every parameter
    that matters is in the name, including a 12 hex character id of both tracking cache files."""
    if profile not in PROFILES:
        raise ValueError(f'Unknown profile {profile!r}')
    tid = str(tid)
    if len(tid) != 12 or any(c not in '0123456789abcdef' for c in tid):
        raise ValueError(f'Expected a 12 hex character tracking id, got {tid!r}')
    return f'data_p{int(person)}_s{int(start)}_f{int(frames)}_{profile}_t{tid}'


def parse_anchor_steps(text):
    """None (the preset's own schedule), 'all', or a tuple of increasing step numbers that starts at 0.
    For testing and tuning LiteCa only."""
    text = (text or '').strip()
    if not text:
        return None
    if text.lower() == 'all':
        return 'all'
    try:
        steps = tuple(int(part) for part in text.replace(';', ',').split(',') if part.strip())
    except ValueError:
        steps = ()
    if not steps or steps[0] != 0 or any(a >= b for a, b in zip(steps, steps[1:])):
        raise ValueError("LiteCa anchor steps must be 'all' or increasing comma-separated step numbers that "
                         "start at 0, for example '0,1,2,5,8'.")
    return steps


def output_name(data_root, steps, seed, cpu_offload, liteca='off', liteca_cache='gpu', liteca_anchors=None):
    """Folder name for one generation under the job folder. Offload is in the name so two runs that differ
    only in it never share a folder. With LiteCa on, a suffix names the preset, the cache device and (for tests)
    the explicit anchor list, so a LiteCa run never reuses or overwrites a plain run's folder; with it off the
    name is exactly what it always was."""
    name = f'out_{Path(data_root).name}_s{int(steps)}_seed{int(seed)}_off{1 if cpu_offload else 0}'
    if liteca in (None, '', 'off'):
        return name
    if liteca not in LITECA_PRESETS:
        raise ValueError(f'Unknown LiteCa preset {liteca!r}')
    if liteca_cache not in LITECA_CACHES:
        raise ValueError(f'Unknown LiteCa cache device {liteca_cache!r}')
    name += f'_lc{liteca}-{liteca_cache}'
    anchors = parse_anchor_steps(liteca_anchors) if isinstance(liteca_anchors, str) else liteca_anchors
    if anchors:
        import hashlib
        text = anchors if anchors == 'all' else ','.join(str(int(s)) for s in anchors)
        name += '-a' + hashlib.sha256(text.encode('ascii')).hexdigest()[:8]
    return name


def format_result(result):
    return RESULT_PREFIX + json.dumps(result, sort_keys=True)


def parse_result_line(line):
    """Return the dict in an EXO2EGO_RESULT line, or None for any other line."""
    line = line.strip()
    if not line.startswith(RESULT_PREFIX.strip()):
        return None
    payload = line[len(RESULT_PREFIX.strip()):].strip()
    try:
        value = json.loads(payload)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def parse_error_line(line):
    line = line.strip()
    if not line.startswith(ERROR_PREFIX.strip()):
        return None
    try:
        value = json.loads(line[len(ERROR_PREFIX.strip()):].strip())
    except ValueError:
        return None
    return value.get('message') if isinstance(value, dict) else None
