import hashlib
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

PACK = Path(__file__).resolve().parents[1]
# Core node types the example workflow uses. LoadVideo and SaveVideo are in comfy_extras/nodes_video.py,
# PreviewImage in nodes.py of ComfyUI 0.48; Note is a frontend node.
CORE_TYPES = {'LoadVideo', 'SaveVideo', 'PreviewImage', 'Note'}
RUN_SH_VARIABLES = [
    'TMPDIR', 'TMP', 'TEMP', 'XDG_CACHE_HOME', 'XDG_CONFIG_HOME', 'HF_HOME', 'TORCH_HOME', 'NUMBA_CACHE_DIR',
    'MPLCONFIGDIR', 'CUDA_CACHE_PATH', 'TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR', 'PYTHONPATH',
    'PYTHONNOUSERSITE', 'PYTHONDONTWRITEBYTECODE', 'PYTHONUNBUFFERED', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'MOMENTUM_ENABLED', 'TOKENIZERS_PARALLELISM', 'HF_HUB_OFFLINE',
    'H3_CONTROL_ATTENTION_BACKEND', 'CUBLAS_WORKSPACE_CONFIG', 'PYTHONHASHSEED',
]


# ---------------------------------------------------------------- device mapping

def test_map_cuda_device_without_visible_devices(client):
    assert client.map_cuda_device(0) == '0'
    assert client.map_cuda_device(1, None) == '1'
    assert client.map_cuda_device(1, '') == '1'


def test_map_cuda_device_with_visible_devices(client):
    assert client.map_cuda_device(0, '2,3') == '2'
    assert client.map_cuda_device(1, '2, 3') == '3'
    assert client.map_cuda_device(0, 'GPU-1234') == 'GPU-1234'
    with pytest.raises(RuntimeError):
        client.map_cuda_device(2, '0,1')


def test_comfy_cuda_device_uses_torch_device(client, mm):
    mm.device = type(mm.device)(1)
    assert client.comfy_cuda_device({'CUDA_VISIBLE_DEVICES': '4,5'}) == '5'
    assert client.comfy_cuda_device({}) == '1'
    mm.device.type = 'cpu'
    with pytest.raises(RuntimeError):
        client.comfy_cuda_device({})
    mm.device.type = 'cuda'


# ---------------------------------------------------------------- naming

def test_data_root_name_includes_profile_and_tracking_hash(shared):
    a = shared.data_root_name(1, 0, 56, 'quantized', 'abcdef01')
    b = shared.data_root_name(1, 0, 56, 'bf16', 'abcdef01')
    assert a != b and '_quantized_' in a and '_bf16_' in b
    assert a == 'data_p1_s0_f56_quantized_tabcdef01'
    assert shared.data_root_name(2, 5, 56, 'bf16', 'abcdef01') != b
    assert shared.data_root_name(1, 0, 56, 'quantized', '01234567') != a   # re-detection gives a new root
    with pytest.raises(ValueError):
        shared.data_root_name(1, 0, 56, 'fp8', 'abcdef01')
    with pytest.raises(ValueError):
        shared.data_root_name(1, 0, 56, 'bf16', 'xyz')


def test_output_name_includes_offload(shared):
    on = shared.output_name('/x/job/data_p1_s0_f56_quantized_tabcdef01', 50, 42, True)
    off = shared.output_name('/x/job/data_p1_s0_f56_quantized_tabcdef01', 50, 42, False)
    assert on == 'out_data_p1_s0_f56_quantized_tabcdef01_s50_seed42_off1'
    assert off.endswith('_off0') and on != off


def test_choose_frames(shared):
    assert shared.choose_frames(100, 0, 'auto') == 90
    assert shared.choose_frames(200, 0, 'auto') == 107
    assert shared.choose_frames(100, 0, '56') == 56
    assert shared.choose_frames(22, 0, 'auto') == 22
    with pytest.raises(ValueError):
        shared.choose_frames(30, 20, 'auto')
    with pytest.raises(ValueError):
        shared.choose_frames(100, 0, '50')
    with pytest.raises(ValueError):
        shared.choose_frames(60, 20, '56')
    assert shared.FRAME_WINDOWS == (22, 39, 56, 73, 90, 107)


# ---------------------------------------------------------------- RAM preflight

def test_ram_preflight(client):
    with pytest.raises(RuntimeError, match='free RAM'):
        client.ram_preflight('prepare', 'bf16', available_gb=30)
    assert client.ram_preflight('prepare', 'bf16', skip=True, available_gb=1)[0] == 64
    assert client.ram_preflight('prepare', 'quantized', available_gb=30) == (24, 30)
    assert client.ram_preflight('generate', 'bf16', available_gb=50)[0] == 50
    with pytest.raises(RuntimeError):
        client.ram_preflight('detect', 'quantized', available_gb=5)
    assert client.RAM_ESTIMATES_GB[('detect', None)] == 10
    assert client.RAM_ESTIMATES_GB[('generate', 'quantized')] == 30


def test_mem_available_gb(client, tmp_path):
    info = tmp_path / 'meminfo'
    info.write_text('MemTotal: 100 kB\nMemAvailable:   41943040 kB\n')
    assert client.mem_available_gb(str(info)) == 40.0
    assert client.mem_available_gb(str(tmp_path / 'missing')) is None


# ---------------------------------------------------------------- result lines and failures

def test_parse_result_line(shared):
    line = shared.format_result({'command': 'detect', 'frames': 40})
    assert line.startswith('EXO2EGO_RESULT ')
    assert shared.parse_result_line('  ' + line + '\n') == {'command': 'detect', 'frames': 40}
    assert shared.parse_result_line('Denoising 1/50') is None
    assert shared.parse_result_line('EXO2EGO_RESULT not-json') is None
    assert shared.parse_error_line('EXO2EGO_ERROR {"message": "bad"}') == 'bad'


def test_parse_progress(client):
    assert client.parse_progress('Denoising 3/50 (12.0s)') == ('denoise', 3, 50)
    assert client.parse_progress('Rendered 11/56') == ('render', 11, 56)
    assert client.parse_progress('Loading H3') is None
    assert client.stage_fraction('generate', 0, 'denoise', 25, 50) == 0.5
    assert client.stage_fraction('prepare', 3, 'render', 5, 10) == pytest.approx(3.5 / 7)


def test_finish_returns_result_or_raises_with_log_tail(client, shared, tmp_path):
    ok = shared.format_result({'a': 1})
    assert client.finish(0, ['noise', ok]) == {'a': 1}
    logs = tmp_path / 'logs'
    logs.mkdir()
    follower = client.LogFollower(lambda: logs)
    (logs / 'render.log').write_text('\n'.join(f'line {i}' for i in range(100)) + '\n')
    follower.poll()
    with pytest.raises(client.WorkerFailed) as err:
        client.finish(1, ['EXO2EGO_ERROR {"message": "boom"}'], follower, label='prepare')
    text = str(err.value)
    assert 'boom' in text and 'line 99' in text and 'line 10\n' not in text and 'render.log' in text
    with pytest.raises(client.WorkerFailed, match='without reporting'):
        client.finish(0, ['nothing'])


def test_log_follower_follows_newest_log(client, tmp_path):
    logs = tmp_path / 'logs'
    logs.mkdir()
    follower = client.LogFollower(lambda: logs)
    assert follower.poll() == []
    a = logs / 'body.log'
    a.write_text('first\npartial')
    assert follower.poll() == ['first']
    with open(a, 'a') as f:
        f.write(' done\n')
    assert follower.poll() == ['partial done']
    time.sleep(0.05)
    b = logs / 'scene.log'
    b.write_text('Rendered 1/10\n')
    os.utime(b, (time.time() + 5, time.time() + 5))
    assert follower.poll() == ['Rendered 1/10']
    assert follower.stage_index == 1


def test_log_follower_ignores_old_logs_and_handles_truncation(client, tmp_path):
    logs = tmp_path / 'logs'
    logs.mkdir()
    old = logs / 'body.log'
    old.write_text('from an earlier run\n')
    follower = client.LogFollower(lambda: logs)
    assert follower.poll() == [] and follower.tail() == ''          # unchanged old log: ignored
    new = logs / 'scene.log'
    new.write_text('line one\nline two\n')
    assert follower.poll() == ['line one', 'line two']
    new.write_text('x\n')                                           # upstream reopens with 'w'
    assert follower.poll() == ['x']
    assert 'from an earlier run' not in follower.tail()
    old.write_text('rewritten by this run, longer\n')               # a changed old log counts as this run's
    os.utime(old, (time.time() + 9, time.time() + 9))
    assert follower.poll() == ['rewritten by this run, longer']


# ---------------------------------------------------------------- environment

def test_build_env_has_every_run_sh_variable(client, tmp_path):
    env = client.build_env(tmp_path, 'quantized', cuda_device='3', base_env={'PATH': '/usr/bin', 'PYTHONPATH': 'x'})
    for name in RUN_SH_VARIABLES:
        assert name in env, name
    scratch = str(tmp_path / 'scratch')
    for name in ('TMPDIR', 'XDG_CACHE_HOME', 'HF_HOME', 'TRITON_CACHE_DIR'):
        assert env[name].startswith(scratch)
    assert env['PYTHONPATH'] == str(tmp_path / 'upstream' / 'src')
    assert env['EXO2EGO_PROFILE'] == 'quantized'
    assert env['CUDA_VISIBLE_DEVICES'] == '3'
    assert env['HF_HUB_OFFLINE'] == '1' and env['MOMENTUM_ENABLED'] == '0'
    assert env['H3_CONTROL_ATTENTION_BACKEND'] == 'sdpa' and env['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    assert env['PYTHONHASHSEED'] == '0' and env['OMP_NUM_THREADS'] == '4'
    assert env['PATH'].split(os.pathsep)[0] == str(tmp_path / 'venv' / 'bin')


def test_build_env_blocks_to_swap_and_parent_pid(client, tmp_path):
    env = client.build_env(tmp_path, 'bf16', base_env={'PATH': '/usr/bin', 'EXO2EGO_BLOCKS_TO_SWAP': '9'}, parent_pid=4242)
    assert 'EXO2EGO_BLOCKS_TO_SWAP' not in env and env['EXO2EGO_PARENT_PID'] == '4242'
    env = client.build_env(tmp_path, 'quantized', blocks_to_swap=40, base_env={'PATH': '/usr/bin'})
    assert env['EXO2EGO_BLOCKS_TO_SWAP'] == '40' and env['EXO2EGO_PARENT_PID'] == str(os.getpid())


def test_build_env_path_stripping(client, tmp_path, monkeypatch):
    own = os.path.join(sys.prefix, 'bin')
    base = {'PATH': os.pathsep.join([own, '/usr/bin', '/bin', '/usr/local/bin', '/opt/x'])}
    monkeypatch.setattr(sys, 'base_prefix', sys.prefix)            # not a venv: the folder is kept
    assert own in client.build_env(tmp_path, 'bf16', base_env=base)['PATH'].split(os.pathsep)
    monkeypatch.setattr(sys, 'base_prefix', sys.prefix + '-base')  # a venv: ComfyUI's bin goes
    parts = client.build_env(tmp_path, 'bf16', base_env=base)['PATH'].split(os.pathsep)
    assert own not in parts and '/usr/bin' in parts and '/bin' in parts and '/usr/local/bin' in parts
    # a system prefix is never removed, even in a venv or conda env
    monkeypatch.setattr(sys, 'prefix', '/usr')
    parts = client.build_env(tmp_path, 'bf16', base_env={'PATH': os.pathsep.join(['/usr/bin', '/bin']), 'CONDA_PREFIX': '/usr'})['PATH'].split(os.pathsep)
    assert '/usr/bin' in parts and '/bin' in parts
    conda = client.build_env(tmp_path, 'bf16', base_env={'PATH': os.pathsep.join(['/opt/conda/bin', '/usr/bin']), 'CONDA_PREFIX': '/opt/conda'})
    assert os.path.join('/opt/conda', 'bin') not in conda['PATH'].split(os.pathsep) and 'CONDA_PREFIX' not in conda


def test_unindexed_cuda_device_uses_current_device(client, mm, monkeypatch):
    import types
    fake = types.ModuleType('torch')
    fake.cuda = types.SimpleNamespace(current_device=lambda: 1)
    monkeypatch.setitem(sys.modules, 'torch', fake)
    mm.device = type(mm.device)(None)
    assert client.comfy_cuda_device({'CUDA_VISIBLE_DEVICES': '4,5'}) == '5'
    mm.device = type(mm.device)(0)


def test_check_install_error_mentions_install_sh(client, tmp_path):
    with pytest.raises(RuntimeError, match='install.sh'):
        client.check_install(tmp_path / 'nothing')


# ---------------------------------------------------------------- overlay and clip

def test_draw_people_marks_boxes(media):
    from PIL import Image
    image = Image.new('RGB', (640, 360), (0, 0, 0))
    people = [{'track_id': 1, 'seed_box_xyxy': [100, 100, 300, 340]},
              {'track_id': 2, 'seed_box_xyxy': [350, 120, 600, 340]}]
    out = media.draw_people(image, people, (360, 640))
    assert out.size == image.size and out is not image
    assert out.getpixel((100, 200)) != (0, 0, 0)       # left edge of person 1
    assert out.getpixel((350, 200)) != (0, 0, 0)       # left edge of person 2
    assert out.getpixel((200, 200)) == (0, 0, 0)       # inside stays untouched
    assert image.getpixel((100, 200)) == (0, 0, 0)     # input not modified
    scaled = media.draw_people(image, people, (180, 320))   # tracking image half the size: boxes scale up
    assert scaled.getpixel((200, 400 // 2 + 40)) != (0, 0, 0) or scaled.getpixel((200, 200)) != (0, 0, 0)


def test_materialize_clip_copies_original_bytes(media, tmp_path):
    payload = b'\x00\x00\x00\x18ftypisom' + b'not really an mp4' * 1000
    src = tmp_path / 'in.mp4'
    src.write_bytes(payload)

    class FileVideo:
        def get_stream_source(self):
            return str(src)

        def get_active_trim_window(self):
            return 0.0, 0.0

        def get_active_crop_rect(self):
            return None

    folder, digest = media.materialize_clip(FileVideo(), tmp_path / 'jobs')
    assert digest == hashlib.sha256(payload).hexdigest()
    assert folder.name == digest[:16]
    assert (folder / 'clip.mp4').read_bytes() == payload
    (folder / 'clip.mp4').write_bytes(b'resized by the worker')
    folder2, _ = media.materialize_clip(FileVideo(), tmp_path / 'jobs')
    assert folder2 == folder and (folder / 'clip.mp4').read_bytes() == b'resized by the worker'
    assert not list((tmp_path / 'jobs').glob('.incoming*'))


def test_is_mp4_family_checks_the_ftyp_box(media, tmp_path):
    mp4 = tmp_path / 'a.mp4'
    mp4.write_bytes(b'\x00\x00\x00\x18ftypisom' + b'0' * 20)
    fake = tmp_path / 'b.mp4'
    fake.write_bytes(b'\x1aE\xdf\xa3matroska-webm-data')
    assert media.is_mp4_family(mp4) and not media.is_mp4_family(fake)
    assert media.is_mp4_family(b'\x00\x00\x00\x20ftypqt  ') and not media.is_mp4_family(b'RIFF....AVI ')


def test_non_mp4_file_is_encoded_and_bytesio_cursor_kept(media, tmp_path, monkeypatch):
    import types
    api = types.ModuleType('comfy_api')
    latest = types.ModuleType('comfy_api.latest')
    latest.Types = types.SimpleNamespace(VideoContainer=types.SimpleNamespace(MP4='mp4'),
                                         VideoCodec=types.SimpleNamespace(AUTO='auto'))
    monkeypatch.setitem(sys.modules, 'comfy_api', api)
    monkeypatch.setitem(sys.modules, 'comfy_api.latest', latest)
    webm = tmp_path / 'clip.mp4'                       # an mp4 suffix proves nothing
    webm.write_bytes(b'\x1aE\xdf\xa3webm')

    class V:
        def __init__(self, source):
            self.source = source

        def get_stream_source(self):
            return self.source

        def save_to(self, path, **kw):
            Path(path).write_bytes(b'encoded')

    assert media.video_to_file(V(str(webm)), tmp_path / 'o1.mp4') == 'encoded'
    import io
    good = io.BytesIO(b'\x00\x00\x00\x18ftypisom' + b'1' * 30)
    good.seek(5)
    assert media.video_to_file(V(good), tmp_path / 'o2.mp4') == 'copied'
    assert good.tell() == 5 and (tmp_path / 'o2.mp4').read_bytes() == good.getvalue()
    assert media.video_to_file(V(io.BytesIO(b'not mp4')), tmp_path / 'o3.mp4') == 'encoded'


def test_materialize_clip_keeps_existing_clip_and_uses_unique_staging(media, tmp_path):
    payload = b'\x00\x00\x00\x18ftypisom' + b'v' * 100

    class V:
        def get_stream_source(self):
            src = tmp_path / 'in.mp4'
            src.write_bytes(payload)
            return str(src)

    seen = []
    real = media.tempfile.NamedTemporaryFile

    def spy(*a, **k):
        handle = real(*a, **k)
        seen.append(handle.name)
        return handle

    media.tempfile.NamedTemporaryFile = spy
    try:
        f1, _ = media.materialize_clip(V(), tmp_path / 'jobs')
        (f1 / 'clip.mp4').write_bytes(b'kept')
        f2, _ = media.materialize_clip(V(), tmp_path / 'jobs')
    finally:
        media.tempfile.NamedTemporaryFile = real
    assert f1 == f2 and (f1 / 'clip.mp4').read_bytes() == b'kept'
    assert len(set(seen)) == 2 and all(Path(n).name.startswith('.incoming-') for n in seen)
    assert not list((tmp_path / 'jobs').glob('.incoming*'))


def test_trimmed_video_is_not_copied_as_file(media, tmp_path, monkeypatch):
    src = tmp_path / 'in.mp4'
    src.write_bytes(b'x')
    saved = []

    class Trimmed:
        def get_stream_source(self):
            return str(src)

        def get_active_trim_window(self):
            return 1.0, 2.0

        def save_to(self, path, **kw):
            saved.append(path)
            Path(path).write_bytes(b'encoded')

    import types
    api = types.ModuleType('comfy_api')
    latest = types.ModuleType('comfy_api.latest')
    latest.Types = types.SimpleNamespace(VideoContainer=types.SimpleNamespace(MP4='mp4'),
                                         VideoCodec=types.SimpleNamespace(AUTO='auto'))
    monkeypatch.setitem(sys.modules, 'comfy_api', api)
    monkeypatch.setitem(sys.modules, 'comfy_api.latest', latest)
    assert media.video_to_file(Trimmed(), tmp_path / 'out.mp4') == 'encoded'
    assert (tmp_path / 'out.mp4').read_bytes() == b'encoded' and saved


# ---------------------------------------------------------------- interrupt

@pytest.mark.skipif(os.name != 'posix', reason='process groups are Linux-only')
def test_interrupt_kills_process_group(client, tmp_path):
    pidfile = tmp_path / 'child.pid'
    script = tmp_path / 'parent.py'
    script.write_text(textwrap.dedent(f'''
        import subprocess, sys, time
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        open({str(pidfile)!r}, "w").write(str(child.pid))
        print("started", flush=True)
        time.sleep(120)
    '''))
    start = time.monotonic()
    state = {'n': 0}

    def interrupted():
        state['n'] += 1
        return pidfile.exists() and state['n'] > 8

    with pytest.raises(client.Interrupted):
        client.run_process([sys.executable, str(script)], os.environ.copy(), tmp_path, interrupted=interrupted,
                           grace=3, echo=False)
    assert time.monotonic() - start < 30
    child_pid = int(pidfile.read_text())
    time.sleep(0.3)
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


@pytest.mark.skipif(os.name != 'posix', reason='process groups are Linux-only')
def test_run_process_ends_orphaned_group_after_worker_exit(client, tmp_path):
    pidfile = tmp_path / 'orphan.pid'
    script = tmp_path / 'leaver.py'
    script.write_text(textwrap.dedent(f'''
        import subprocess, sys
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        open({str(pidfile)!r}, "w").write(str(child.pid))
    '''))
    code, _ = client.run_process([sys.executable, str(script)], os.environ.copy(), tmp_path, grace=3, echo=False)
    assert code == 0
    pid = int(pidfile.read_text())
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_run_process_collects_output_and_code(client, tmp_path):
    seen = []
    code, lines = client.run_process([sys.executable, '-c', 'print("a"); print("b")'], os.environ.copy(), tmp_path,
                                     on_line=lambda line, src: seen.append(line), echo=False)
    assert code == 0 and lines == ['a', 'b'] and seen == ['a', 'b']
    code, _ = client.run_process([sys.executable, '-c', 'import sys; sys.exit(3)'], os.environ.copy(), tmp_path, echo=False)
    assert code == 3


# ---------------------------------------------------------------- nodes

def test_node_mappings(pack):
    assert set(pack.NODE_CLASS_MAPPINGS) == {'RulZExo2EgoDetectPeople', 'RulZExo2EgoPrepareGuides', 'RulZExo2EgoGenerate'}
    assert set(pack.NODE_DISPLAY_NAME_MAPPINGS) == set(pack.NODE_CLASS_MAPPINGS)
    for key, cls in pack.NODE_CLASS_MAPPINGS.items():
        assert cls.CATEGORY == 'RulZ/Exo2Ego'
        assert hasattr(cls, cls.FUNCTION) and len(cls.RETURN_TYPES) == len(cls.RETURN_NAMES)
        name = pack.NODE_DISPLAY_NAME_MAPPINGS[key]
        assert name.startswith('Exo2Ego ') and name.isascii()
    gen_in = pack.NODE_CLASS_MAPPINGS['RulZExo2EgoGenerate'].INPUT_TYPES()['required']
    assert gen_in['blocks_to_swap'][0] == 'INT' and gen_in['blocks_to_swap'][1] == {**gen_in['blocks_to_swap'][1], 'min': 0, 'max': 48, 'default': 0}
    detect = pack.NODE_CLASS_MAPPINGS['RulZExo2EgoDetectPeople'].INPUT_TYPES()['required']
    assert detect['free_comfy_vram'][1]['default'] is True and detect['skip_ram_check'][1]['default'] is False
    prep = pack.NODE_CLASS_MAPPINGS['RulZExo2EgoPrepareGuides'].INPUT_TYPES()['required']
    assert prep['frames'][0] == ['auto', '22', '39', '56', '73', '90', '107']
    assert prep['profile'][0] == ['quantized', 'bf16'] and prep['profile'][1]['default'] == 'quantized'
    assert prep['person_id'][1]['min'] == 1 and prep['person_id'][1]['max'] == 3
    gen = pack.NODE_CLASS_MAPPINGS['RulZExo2EgoGenerate'].INPUT_TYPES()['required']
    assert gen['steps'][1]['default'] == 50 and gen['seed'][1]['default'] == 42


def test_prepare_rejects_unknown_person(pack):
    node = pack.NODE_CLASS_MAPPINGS['RulZExo2EgoPrepareGuides']()
    clip = {'people': [{'track_id': 1}], 'folder': '/x', 'frames': 60}
    with pytest.raises(ValueError, match='Person 2'):
        node.run(clip, 2, 0, 'auto', 'quantized')


def test_generate_node_passes_blocks_to_swap_and_names_output_by_offload(pack, monkeypatch):
    import types
    nodes = sys.modules['exo2ego_pack.nodes']
    calls = []

    def fake_run_worker(command, args, **kw):
        calls.append((command, args, kw))
        return {'video': '/x/generated.mp4', 'fps': 24.0}

    monkeypatch.setattr(nodes.worker_client, 'run_worker', fake_run_worker)
    monkeypatch.setattr(nodes.media, 'decode_video', lambda p: 'frames')
    latest = types.ModuleType('comfy_api.latest')
    latest.InputImpl = types.SimpleNamespace(VideoFromFile=lambda p: ('video', p))
    monkeypatch.setitem(sys.modules, 'comfy_api', types.ModuleType('comfy_api'))
    monkeypatch.setitem(sys.modules, 'comfy_api.latest', latest)
    prepared = {'profile': 'quantized', 'job': '/jobs/abc', 'data_root': '/jobs/abc/data_p1_s0_f22_quantized_tabcdef01',
                'manifest': '/m.json'}
    node = pack.NODE_CLASS_MAPPINGS['RulZExo2EgoGenerate']()
    node.run(prepared, 50, 42, True, 40)
    node.run(prepared, 50, 42, False, 0)
    (_, a1, k1), (_, a2, k2) = calls
    assert a1[a1.index('--out') + 1] != a2[a2.index('--out') + 1]
    assert a1[a1.index('--out') + 1].endswith('_off1') and a2[a2.index('--out') + 1].endswith('_off0')
    assert k1['blocks_to_swap'] == 40 and k2['blocks_to_swap'] == 0
    assert '--cpu-offload' in a1 and '--no-cpu-offload' in a2


# ---------------------------------------------------------------- workflow

def _widget_count(cls):
    count = 0
    for name, spec in cls.INPUT_TYPES()['required'].items():
        kind = spec[0]
        if isinstance(kind, list) or kind in ('INT', 'FLOAT', 'STRING', 'BOOLEAN'):
            count += 1
            if name == 'seed':
                count += 1  # the frontend's control_after_generate value
    return count


def test_workflow_json(pack):
    wf = json.loads((PACK / 'example_workflows' / 'casual_exo2ego.json').read_text(encoding='utf-8'))
    nodes = {n['id']: n for n in wf['nodes']}
    assert len(nodes) == len(wf['nodes'])
    allowed = set(pack.NODE_CLASS_MAPPINGS) | CORE_TYPES
    assert {n['type'] for n in wf['nodes']} <= allowed
    assert set(pack.NODE_CLASS_MAPPINGS) <= {n['type'] for n in wf['nodes']}
    ids = [link[0] for link in wf['links']]
    assert len(ids) == len(set(ids)) and wf['last_link_id'] == max(ids)
    assert wf['last_node_id'] == max(nodes)
    for link_id, src, src_slot, dst, dst_slot, kind in wf['links']:
        assert link_id in nodes[src]['outputs'][src_slot]['links']
        assert nodes[src]['outputs'][src_slot]['type'] == kind
        assert nodes[dst]['inputs'][dst_slot]['link'] == link_id
        assert nodes[dst]['inputs'][dst_slot]['type'] == kind
    for node in nodes.values():
        for slot in node['outputs']:
            for link_id in slot['links']:
                assert link_id in ids
        for slot in node['inputs']:
            assert slot['link'] in ids
        cls = pack.NODE_CLASS_MAPPINGS.get(node['type'])
        if cls:
            assert len(node['widgets_values']) == _widget_count(cls), node['type']
            assert [o['type'] for o in node['outputs']] == list(cls.RETURN_TYPES)
    chain = [n['type'] for n in wf['nodes']]
    for needed in ('LoadVideo', 'SaveVideo', 'Note'):
        assert needed in chain


# ---------------------------------------------------------------- worker script

def test_worker_help_for_every_subcommand():
    script = str(PACK / 'worker' / 'run.py')
    for args in ([], ['detect'], ['prepare'], ['generate']):
        out = subprocess.run([sys.executable, '-B', script, *args, '--help'], capture_output=True, text=True, timeout=60)
        assert out.returncode == 0, out.stderr
        assert 'usage' in out.stdout.lower()


def test_worker_profile_check(worker_run, monkeypatch):
    monkeypatch.setenv('EXO2EGO_PROFILE', 'quantized')
    worker_run.check_profile('quantized')
    with pytest.raises(worker_run.WorkerError):
        worker_run.check_profile('bf16')
    monkeypatch.delenv('EXO2EGO_PROFILE')
    worker_run.check_profile('bf16')


def test_worker_required_weights(worker_run):
    q = worker_run.required_weights('generate', 'quantized')
    b = worker_run.required_weights('generate', 'bf16')
    assert 'h3/minimax_h3_ref2va_pruned_int8_convrot.safetensors' in q and 'h3/minimax_h3_ref2va_pruned_bf16.safetensors' in b
    assert 'h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors' in worker_run.required_weights('prepare', 'quantized')
    assert 'h3/qwen3vl_32b_minimax_h3_bf16.safetensors' in worker_run.required_weights('prepare', 'bf16')


def test_worker_cached_detection(worker_run, tmp_path):
    clip = tmp_path / 'clip.mp4'
    clip.write_bytes(b'video')
    sha = hashlib.sha256(b'video').hexdigest()
    (tmp_path / 'frame.png').write_bytes(b'png')
    (tmp_path / 'tracking.npz').write_bytes(b'masks')
    (tmp_path / 'selection.json').write_text(json.dumps({'source_sha256': sha}))
    settings = {'input_long_side': 1024, 'person_score': 0.5}
    receipt = {'schema': 'casual_sam3_tracking_v1', 'source_sha256': sha, 'implementation': 'impl',
               'masks_sha256': hashlib.sha256(b'masks').hexdigest(), 'settings': settings}
    (tmp_path / 'tracking.json').write_text(json.dumps(receipt))
    assert worker_run.cached_detection(tmp_path, lambda: 'impl') == {'source_sha256': sha}
    assert worker_run.cached_detection(tmp_path, lambda: 'other') is None
    # settings and checkpoint identity need the sidecar written after a successful detect
    ckpt = {'size': 10, 'mtime_ns': 99}
    args = (tmp_path, lambda: 'impl', lambda: settings, lambda: ckpt)
    assert worker_run.cached_detection(*args) is None
    worker_run.write_detect_meta(tmp_path, settings, ckpt)
    assert worker_run.cached_detection(*args) == {'source_sha256': sha}
    assert worker_run.cached_detection(tmp_path, lambda: 'impl', lambda: dict(settings, person_score=0.9), lambda: ckpt) is None
    assert worker_run.cached_detection(tmp_path, lambda: 'impl', lambda: settings, lambda: dict(ckpt, mtime_ns=100)) is None
    clip.write_bytes(b'changed')
    assert worker_run.cached_detection(*args) is None


def test_checkpoint_identity(worker_run, tmp_path):
    f = tmp_path / 'sam3.pt'
    f.write_bytes(b'12345')
    ident = worker_run.checkpoint_identity(f)
    assert ident['size'] == 5 and isinstance(ident['mtime_ns'], int)


@pytest.mark.skipif(os.name != 'posix', reason='flock is Linux-only')
def test_job_lock_is_exclusive_and_shared(worker_run, tmp_path):
    import fcntl
    with worker_run.job_lock(tmp_path):
        with open(tmp_path / '.lock', 'a') as other:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_SH | fcntl.LOCK_NB)
    with worker_run.job_lock(tmp_path, shared_lock=True):
        with open(tmp_path / '.lock', 'a') as other:
            fcntl.flock(other, fcntl.LOCK_SH | fcntl.LOCK_NB)   # shared readers coexist
            fcntl.flock(other, fcntl.LOCK_UN)
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.skipif(os.name != 'posix', reason='uses os.kill(pid, 0) semantics of Linux')
def test_parent_watch_fires_when_parent_is_gone(worker_run):
    import threading
    proc = subprocess.Popen([sys.executable, '-c', 'pass'])
    proc.wait()
    fired = threading.Event()
    thread = worker_run.start_parent_watch(proc.pid, fired.set, interval=0.05)
    assert fired.wait(5)
    alive = threading.Event()
    worker_run.start_parent_watch(os.getpid(), alive.set, interval=0.05)
    time.sleep(0.3)
    assert not alive.is_set()


def test_worker_check_clip_has_no_frame_cap(worker_run):
    worker_run.check_clip({'frames': 300, 'width': 1920, 'height': 1080})
    with pytest.raises(worker_run.WorkerError):
        worker_run.check_clip({'frames': 21, 'width': 1920, 'height': 1080})
    with pytest.raises(worker_run.WorkerError):
        worker_run.check_clip({'frames': 40, 'width': 63, 'height': 1080})


# ---------------------------------------------------------------- patch and files

def test_patch_touches_only_expected_files():
    text = (PACK / 'patches' / 'profile.patch').read_text(encoding='utf-8')
    files = sorted(line.split(' b/')[1] for line in text.splitlines() if line.startswith('diff --git'))
    assert files == ['src/casual_exo2ego/common.py', 'src/casual_exo2ego/dmd_rgb_only.py',
                     'src/casual_exo2ego/inference.py', 'src/casual_exo2ego/stages.py']
    assert 'EXO2EGO_PROFILE' in text and 'int8_convrot=profile()' in text and 'nvfp4_awq' in text
    assert 'EXO2EGO_BLOCKS_TO_SWAP' in text and 'blocks_to_swap = swap_blocks()' in text
    assert (PACK / 'patches' / 'old' / 'profile-v1.patch').is_file()
    assert '\r' not in text


def test_text_files_use_lf():
    for path in PACK.rglob('*'):
        if path.is_file() and path.suffix in {'.py', '.sh', '.md', '.json', '.toml', '.patch', '.txt'} \
                and '.pytest_cache' not in path.parts and '__pycache__' not in path.parts:
            assert b'\r' not in path.read_bytes(), path
