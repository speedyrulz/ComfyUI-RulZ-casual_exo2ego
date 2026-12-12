"""Runs the casual_exo2ego worker as a subprocess for the ComfyUI nodes.

Nothing here imports torch or ComfyUI at module level, so the pack imports on Windows and the
logic can be tested offline. ComfyUI calls are made through small helpers that import lazily.
"""
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from .worker import exo2ego_shared as shared

IS_POSIX = os.name == 'posix'

# Rough free RAM (GB) a command needs. "prepare" and "generate" assume CPU offload for bf16, as in the
# brief. Without offload nothing is subtracted, and VRAM is never checked. Measured numbers replace these.
RAM_ESTIMATES_GB = {
    ('detect', None): 10,
    ('prepare', 'quantized'): 24,
    ('prepare', 'bf16'): 64,
    ('generate', 'quantized'): 30,
    ('generate', 'bf16'): 50,
}

KILL_GRACE_SECONDS = 10.0
LOG_TAIL_LINES = 60

_DENOISE = re.compile(r'Denoising\s+(\d+)\s*/\s*(\d+)')
_RENDERED = re.compile(r'Rendered\s+(\d+)\s*/\s*(\d+)')


class Interrupted(Exception):
    """The user cancelled while the worker was running."""


class WorkerFailed(RuntimeError):
    pass


# ---------------------------------------------------------------- environment

def check_install(home):
    """Return (venv python, upstream folder) or raise a clear error."""
    home = Path(home)
    python = home / 'venv' / 'bin' / 'python'
    upstream = home / 'upstream'
    if not python.exists() or not (upstream / 'src' / 'casual_exo2ego').is_dir():
        raise RuntimeError(
            f'The casual_exo2ego worker is not installed at {home}. Run install.sh in the pack folder '
            f'(bash install.sh), or set EXO2EGO_HOME to the folder it installed into.')
    return python, upstream


def map_cuda_device(index, visible=None, order=None):
    """Map ComfyUI's torch device index to the value the child needs in CUDA_VISIBLE_DEVICES.

    ComfyUI's --cuda-device sets CUDA_VISIBLE_DEVICES in its own process, so torch's index 0 is the
    first entry of that list. The child gets the entry itself (an index or a UUID).
    """
    index = int(index or 0)
    visible = (visible or '').strip()
    if not visible:
        return str(index)
    entries = [e.strip() for e in visible.split(',') if e.strip()]
    if index >= len(entries):
        raise RuntimeError(f'ComfyUI uses device {index} but CUDA_VISIBLE_DEVICES lists only {len(entries)}.')
    return entries[index]


def comfy_cuda_device(environ=None):
    """The CUDA_VISIBLE_DEVICES value for ComfyUI's actual device (and its CUDA_DEVICE_ORDER, if set)."""
    environ = os.environ if environ is None else environ
    import comfy.model_management as mm
    device = mm.get_torch_device()
    if getattr(device, 'type', None) != 'cuda':
        raise RuntimeError(f'ComfyUI is using {device}; the Exo2Ego worker needs an NVIDIA GPU (CUDA).')
    index = device.index
    if index is None:  # torch.device('cuda') without an index means the current device
        import torch
        index = torch.cuda.current_device()
    return map_cuda_device(index, environ.get('CUDA_VISIBLE_DEVICES'))


SAFE_PATH_DIRS = ('/usr/bin', '/bin', '/usr/local/bin', '/usr/sbin', '/sbin')


def build_env(home, profile, cuda_device=None, base_env=None, blocks_to_swap=None, parent_pid=None):
    """The environment of upstream's run.sh, with its cache and scratch folders under the worker home."""
    home = Path(home)
    upstream = home / 'upstream'
    scratch = home / 'scratch'
    cache = scratch / 'cache'
    tmp = scratch / 'tmp'
    env = dict(os.environ if base_env is None else base_env)
    venv_bin = str(home / 'venv' / 'bin')
    # Do not leak ComfyUI's own interpreter into the worker. Its bin folder is dropped from PATH only when
    # ComfyUI runs in a venv or conda env (otherwise it is the system folder), and system folders always stay.
    conda = env.get('CONDA_PREFIX')
    in_env = sys.prefix != getattr(sys, 'base_prefix', sys.prefix) or bool(conda)
    drop = set()
    if in_env:
        drop.add(os.path.join(sys.prefix, 'bin'))
        if conda:
            drop.add(os.path.join(conda, 'bin'))
    drop -= set(SAFE_PATH_DIRS)
    for name in ('PYTHONHOME', 'PYTHONPATH', 'PYTHONSTARTUP', 'CONDA_PREFIX', 'PYTHONUSERBASE'):
        env.pop(name, None)
    sep = os.pathsep
    parts = [p for p in env.get('PATH', '').split(sep) if p and p not in drop]
    env['PATH'] = sep.join([venv_bin] + parts)
    env['VIRTUAL_ENV'] = str(home / 'venv')
    env.update({
        'TMPDIR': str(tmp), 'TMP': str(tmp), 'TEMP': str(tmp),
        'XDG_CACHE_HOME': str(cache), 'XDG_CONFIG_HOME': str(cache / 'config'),
        'HF_HOME': str(cache / 'huggingface'), 'TORCH_HOME': str(cache / 'torch'),
        'NUMBA_CACHE_DIR': str(cache / 'numba'), 'MPLCONFIGDIR': str(cache / 'matplotlib'),
        'CUDA_CACHE_PATH': str(cache / 'cuda'), 'TORCHINDUCTOR_CACHE_DIR': str(cache / 'inductor'),
        'TRITON_CACHE_DIR': str(cache / 'triton'),
        'PYTHONPATH': str(upstream / 'src'), 'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1',
        'PYTHONUNBUFFERED': '1',
        'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
        'MOMENTUM_ENABLED': '0', 'TOKENIZERS_PARALLELISM': 'false', 'HF_HUB_OFFLINE': '1',
        'H3_CONTROL_ATTENTION_BACKEND': 'sdpa', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'PYTHONHASHSEED': '0',
        'EXO2EGO_PROFILE': profile,
    })
    if cuda_device is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(cuda_device)
    # 0 or None keeps upstream's own number of swapped H3 blocks (26).
    env.pop('EXO2EGO_BLOCKS_TO_SWAP', None)
    if blocks_to_swap:
        env['EXO2EGO_BLOCKS_TO_SWAP'] = str(int(blocks_to_swap))
    # The worker stops itself (and its stage subprocesses) when this process disappears.
    env['EXO2EGO_PARENT_PID'] = str(parent_pid if parent_pid is not None else os.getpid())
    return env


def make_scratch(home):
    scratch = Path(home) / 'scratch'
    for sub in ('tmp', 'cache'):
        (scratch / sub).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- RAM preflight

def mem_available_gb(meminfo='/proc/meminfo'):
    """MemAvailable in GB, or None when it cannot be read (not Linux)."""
    try:
        with open(meminfo, encoding='ascii') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) / (1024 * 1024)
    except (OSError, ValueError, IndexError):
        pass
    return None


def ram_needed_gb(command, profile, cpu_offload=True):
    key = (command, None if command == 'detect' else profile)
    need = RAM_ESTIMATES_GB[key]
    return need


def ram_preflight(command, profile, skip=False, available_gb=None, cpu_offload=True):
    """Raise a clear error when free RAM is below the estimate. Returns (needed, available)."""
    needed = ram_needed_gb(command, profile, cpu_offload)
    if skip:
        return needed, None
    available = mem_available_gb() if available_gb is None else available_gb
    if available is None:
        return needed, None
    if available < needed:
        raise RuntimeError(
            f'Exo2Ego {command} ({profile}) needs about {needed} GB of free RAM and only {available:.1f} GB is '
            f'available. Close other programs, or turn on "skip_ram_check" to try anyway.')
    return needed, available


# ---------------------------------------------------------------- progress and logs

def parse_progress(line):
    """('denoise'|'render', current, total) for progress lines, else None."""
    m = _DENOISE.search(line)
    if m:
        return 'denoise', int(m.group(1)), int(m.group(2))
    m = _RENDERED.search(line)
    if m:
        return 'render', int(m.group(1)), int(m.group(2))
    return None


def stage_fraction(command, stage_index, kind, current, total):
    """Overall progress 0..1 for the progress bar."""
    frac = (current / total) if total else 0.0
    if command == 'generate':
        return frac if kind == 'denoise' else 0.0
    if command == 'prepare':
        n = len(shared.STAGES)
        return min(1.0, (stage_index + (frac if kind == 'render' else 0.0)) / n)
    return 0.0


class LogFollower:
    """Follows the newest *.log in a folder (upstream writes stage progress there, not to stdout).

    Logs that exist when the follower is created and have not changed since belong to an earlier run and are
    ignored. When a followed log shrinks, upstream reopened it with 'w' for the next stage run: start again.
    """

    def __init__(self, folder_fn):
        self.folder_fn = folder_fn
        self.path = None
        self.offset = 0
        self.stage_index = 0
        self.last_path = None
        self.snapshot = {path: sig for path, sig in self._signatures()}

    def _signatures(self):
        folder = self.folder_fn() if self.folder_fn else None
        if not folder:
            return []
        out = []
        try:
            for p in Path(folder).glob('*.log'):
                st = p.stat()
                out.append((p, (st.st_mtime_ns, st.st_size)))
        except OSError:
            return []
        return out

    def poll(self):
        """New complete lines from the newest log of this run; also remembers which stage it is."""
        fresh = [(p, sig) for p, sig in self._signatures() if self.snapshot.get(p) != sig]
        if not fresh:
            return []
        newest, sig = max(fresh, key=lambda item: item[1][0])
        if newest != self.path:
            self.path, self.offset = newest, 0
            self.last_path = newest
            if newest.stem in shared.STAGES:
                self.stage_index = shared.STAGES.index(newest.stem)
        if sig[1] < self.offset:
            self.offset = 0
        try:
            with open(newest, 'rb') as f:
                f.seek(self.offset)
                data = f.read()
        except OSError:
            return []
        end = data.rfind(b'\n')
        if end < 0:
            return []
        self.offset += end + 1
        return data[:end].decode('utf-8', 'replace').splitlines()

    def tail(self, count=LOG_TAIL_LINES):
        path = self.last_path
        if not path:
            return ''
        try:
            lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
        except OSError:
            return ''
        return f'--- last lines of {path.name} ---\n' + '\n'.join(lines[-count:])


# ---------------------------------------------------------------- process control

def group_alive(pgid):
    if not IS_POSIX:
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def terminate_group(proc, grace=KILL_GRACE_SECONDS, kill_wait=5.0):
    """SIGTERM the worker's whole process group, then SIGKILL after the grace period and wait until it is gone."""
    if not IS_POSIX:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(grace)
            except subprocess.TimeoutExpired:
                proc.kill()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            pass
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    deadline = time.monotonic() + grace
    while group_alive(proc.pid) and time.monotonic() < deadline:
        proc.poll()  # reap the leader so a zombie does not keep the group "alive"
        time.sleep(0.1)
    if group_alive(proc.pid):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        deadline = time.monotonic() + kill_wait
        while group_alive(proc.pid) and time.monotonic() < deadline:
            proc.poll()
            time.sleep(0.05)
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:
        pass


def run_process(cmd, env, cwd, *, prefix='[exo2ego] ', on_line=None, interrupted=None, log_follower=None,
                poll_seconds=0.25, grace=KILL_GRACE_SECONDS, echo=True, drain_seconds=2.0):
    """Run cmd, streaming its output. Returns (returncode, output lines).

    interrupted() is polled; when it returns True the whole process group is terminated and
    Interrupted is raised. on_line(line, source) sees stdout lines and followed log lines.
    """
    kwargs = {}
    if IS_POSIX:
        kwargs['start_new_session'] = True
    proc = subprocess.Popen([str(c) for c in cmd], cwd=str(cwd), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                            bufsize=1, **kwargs)
    lines = []
    q = queue.Queue()

    def pump():
        try:
            for raw in proc.stdout:
                q.put(raw.rstrip('\r\n'))
        except (OSError, ValueError):  # the pipe was closed under us after the worker exited
            pass
        q.put(None)

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()

    def handle(line, source):
        if echo:
            print(prefix + line, flush=True)
        if on_line:
            on_line(line, source)

    done = False
    exited_at = None
    try:
        while not done:
            if proc.poll() is not None:
                # A descendant may have inherited our pipe and keep it open: after the worker has exited, read
                # what is queued for a short while and stop waiting for EOF.
                exited_at = exited_at or time.monotonic()
                if time.monotonic() - exited_at > drain_seconds:
                    break
            if interrupted is not None and interrupted():
                terminate_group(proc, grace)
                raise Interrupted()
            try:
                item = q.get(timeout=poll_seconds)
            except queue.Empty:
                item = ''
            while item is not None:
                if item != '':
                    lines.append(item)
                    handle(item, 'stdout')
                try:
                    item = q.get_nowait()
                except queue.Empty:
                    item = ''
                    break
            if item is None:
                done = True
            if log_follower is not None:
                for line in log_follower.poll():
                    handle(line, 'log')
        proc.wait()
        while True:  # whatever was queued when we stopped reading
            try:
                item = q.get_nowait()
            except queue.Empty:
                break
            if item:
                lines.append(item)
                handle(item, 'stdout')
        if log_follower is not None:
            for line in log_follower.poll():
                handle(line, 'log')
    except BaseException:
        if proc.poll() is None:
            terminate_group(proc, grace)
        raise
    finally:
        # Upstream's stage subprocesses write to log files, not to our pipe, so a dead worker can leave a
        # stage running on the GPU: end the whole group whatever way the worker finished.
        if IS_POSIX and group_alive(proc.pid):
            terminate_group(proc, grace)
        try:
            proc.stdout.close()
        except (OSError, ValueError):
            pass
    return proc.returncode, lines


def finish(returncode, lines, log_follower=None, label='worker'):
    """Pick the result dict out of the output or raise with the most useful message."""
    result = None
    error = None
    for line in lines:
        value = shared.parse_result_line(line)
        if value is not None:
            result = value
        message = shared.parse_error_line(line)
        if message:
            error = message
    if returncode == 0 and result is not None:
        return result
    parts = [f'Exo2Ego {label} failed' + (f' (exit code {returncode})' if returncode else '') + '.']
    if error:
        parts.append(error)
    tail = log_follower.tail() if log_follower is not None else ''
    if tail:
        parts.append(tail)
    elif not error:
        parts.append('--- last lines of output ---\n' + '\n'.join(lines[-LOG_TAIL_LINES:]))
    if returncode == 0 and result is None:
        parts.append('The worker finished without reporting a result.')
    raise WorkerFailed('\n'.join(parts))


# ---------------------------------------------------------------- the ComfyUI-facing runner

def _mm():
    import comfy.model_management as mm
    return mm


def run_worker(command, worker_args, *, profile, label, log_dir_fn=None, free_comfy_vram=True,
               skip_ram_check=False, cpu_offload=True, progress=None, home=None, blocks_to_swap=None):
    """Run one worker subcommand for a node and return its result dict.

    worker_args are the arguments after the subcommand name. log_dir_fn returns the folder whose
    newest *.log is followed (the data root's logs folder), or None.
    """
    home = Path(home) if home else shared.resolve_home()
    python, upstream = check_install(home)
    ram_preflight(command, profile, skip=skip_ram_check, cpu_offload=cpu_offload)
    mm = _mm()
    cuda = comfy_cuda_device()
    if free_comfy_vram:
        mm.unload_all_models()
        mm.soft_empty_cache()
    make_scratch(home)
    env = build_env(home, profile, cuda_device=cuda, blocks_to_swap=blocks_to_swap)
    if os.environ.get('CUDA_DEVICE_ORDER'):
        env['CUDA_DEVICE_ORDER'] = os.environ['CUDA_DEVICE_ORDER']
    cmd = [python, '-B', Path(__file__).resolve().parent / 'worker' / 'run.py', command, *worker_args]
    follower = LogFollower(log_dir_fn) if log_dir_fn else None
    state = {'last': -1.0}

    def on_line(line, source):
        p = parse_progress(line)
        if p and progress is not None:
            kind, cur, total = p
            fraction = stage_fraction(command, follower.stage_index if follower else 0, kind, cur, total)
            if fraction > state['last'] or kind == 'denoise':
                state['last'] = fraction
                progress(fraction)

    print(f'[exo2ego] starting {command} ({profile}) on CUDA_VISIBLE_DEVICES={cuda}', flush=True)
    try:
        code, lines = run_process(cmd, env, upstream, on_line=on_line, interrupted=mm.processing_interrupted,
                                  log_follower=follower)
    except Interrupted:
        raise mm.InterruptProcessingException()
    result = finish(code, lines, follower, label=command)
    if progress is not None:
        progress(1.0)
    return result
