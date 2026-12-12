"""Offline test setup: stub ComfyUI's modules and load the pack as a package. No GPU, no ComfyUI."""
import importlib.util
import sys
import types
from pathlib import Path

import pytest

PACK = Path(__file__).resolve().parents[1]


class FakeDevice:
    type = 'cuda'

    def __init__(self, index=0):
        self.index = index


class FakeInterrupt(BaseException):
    pass


def _install_stubs():
    comfy = types.ModuleType('comfy')
    mm = types.ModuleType('comfy.model_management')
    mm.device = FakeDevice(0)
    mm.interrupted = False
    mm.calls = []
    mm.get_torch_device = lambda: mm.device
    mm.processing_interrupted = lambda: mm.interrupted
    mm.unload_all_models = lambda: mm.calls.append('unload_all_models')
    mm.soft_empty_cache = lambda: mm.calls.append('soft_empty_cache')
    mm.InterruptProcessingException = FakeInterrupt
    utils = types.ModuleType('comfy.utils')

    class ProgressBar:
        def __init__(self, total, node_id=None):
            self.total, self.updates = total, []

        def update_absolute(self, value, total=None, preview=None):
            self.updates.append(value)

    utils.ProgressBar = ProgressBar
    comfy.model_management, comfy.utils = mm, utils
    folder_paths = types.ModuleType('folder_paths')
    folder_paths.models_dir = '/tmp/models'
    folder_paths.get_temp_directory = lambda: '/tmp/temp'
    folder_paths.get_output_directory = lambda: '/tmp/output'
    server = types.ModuleType('server')
    for name, module in (('comfy', comfy), ('comfy.model_management', mm), ('comfy.utils', utils),
                         ('folder_paths', folder_paths), ('server', server)):
        sys.modules[name] = module
    return mm


@pytest.fixture(scope='session')
def mm():
    return _install_stubs()


@pytest.fixture(scope='session')
def pack(mm):
    spec = importlib.util.spec_from_file_location('exo2ego_pack', PACK / '__init__.py',
                                                  submodule_search_locations=[str(PACK)])
    module = importlib.util.module_from_spec(spec)
    sys.modules['exo2ego_pack'] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='session')
def client(pack):
    return sys.modules['exo2ego_pack.worker_client']


@pytest.fixture(scope='session')
def shared(pack):
    return sys.modules['exo2ego_pack.worker.exo2ego_shared']


@pytest.fixture(scope='session')
def media(pack):
    return sys.modules['exo2ego_pack.media']


@pytest.fixture(scope='session')
def worker_run():
    spec = importlib.util.spec_from_file_location('exo2ego_worker_run', PACK / 'worker' / 'run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
