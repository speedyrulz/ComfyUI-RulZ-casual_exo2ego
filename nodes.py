"""ComfyUI nodes for casual_exo2ego. Nothing heavy is imported here and no upstream code is ever imported
into the ComfyUI process: the work is done by worker/run.py in its own venv."""
from pathlib import Path

from . import media, worker_client
from .worker import exo2ego_shared as shared

CATEGORY = 'RulZ/Exo2Ego'
CLIP_TYPE = 'EXO2EGO_CLIP'
PREPARED_TYPE = 'EXO2EGO_PREPARED'


def _progress_bar(total=1000):
    from comfy.utils import ProgressBar
    bar = ProgressBar(total)
    return lambda fraction: bar.update_absolute(int(max(0.0, min(1.0, fraction)) * total), total)


def _offload_args(cpu_offload):
    return ['--cpu-offload' if cpu_offload else '--no-cpu-offload']


def _jobs_dir():
    return shared.resolve_home() / 'jobs'


class RulZExo2EgoDetectPeople:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'video': ('VIDEO', {'tooltip': 'A third-person clip with one to three people. On a 16 GB card keep it to about 56 frames: the scene step reads the whole clip.'}),
            'free_comfy_vram': ('BOOLEAN', {'default': True, 'tooltip': "Unload ComfyUI's models before the worker starts."}),
            'skip_ram_check': ('BOOLEAN', {'default': False, 'tooltip': 'Start even when free RAM is below the estimate.'}),
        }}

    RETURN_TYPES = ('IMAGE', CLIP_TYPE, 'STRING')
    RETURN_NAMES = ('people_preview', 'clip', 'info')
    FUNCTION = 'run'
    CATEGORY = CATEGORY
    DESCRIPTION = 'Finds the people in the clip and tracks them. Pick a person from the preview, then use Exo2Ego prepare guides.'

    def run(self, video, free_comfy_vram=True, skip_ram_check=False):
        worker_client.check_install(shared.resolve_home())
        folder, digest = media.materialize_clip(video, _jobs_dir())
        result = worker_client.run_worker(
            'detect', ['--folder', str(folder)], profile='bf16', label='detect people',
            free_comfy_vram=free_comfy_vram, skip_ram_check=skip_ram_check, progress=_progress_bar())
        clip = dict(folder=result['folder'], clip=result['clip'], sha256=digest, frames=result['frames'],
                    width=result['width'], height=result['height'], fps=result['fps'],
                    people=result['people'], tracking_image_hw=result['tracking_image_hw'],
                    seed_frame=result['seed_frame'], tracking_id=result['tracking_id'])
        from PIL import Image
        with Image.open(result['frame']) as frame:
            preview = media.draw_people(frame, clip['people'], clip['tracking_image_hw'])
        ids = ', '.join(f"Person {p['track_id']}" for p in clip['people'])
        info = (f"{clip['frames']} frames, {clip['width']}x{clip['height']}"
                f"{', %.3f fps' % clip['fps'] if clip['fps'] else ''}. People first seen in frame "
                f"{clip['seed_frame']}: {ids}. Clip id {digest[:16]}.")
        return (media.pil_to_tensor(preview), clip, info)


class RulZExo2EgoPrepareGuides:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'clip': (CLIP_TYPE,),
            'person_id': ('INT', {'default': 1, 'min': 1, 'max': 3, 'tooltip': 'The person whose view to generate, as numbered in the preview.'}),
            'start_frame': ('INT', {'default': 0, 'min': 0, 'max': 100000, 'tooltip': 'First source frame of the window.'}),
            'frames': (['auto'] + [str(n) for n in shared.FRAME_WINDOWS], {'default': 'auto', 'tooltip': 'Window length (17n + 5). Auto uses the longest that fits, up to 107. A shorter window lowers generate VRAM but not the scene step, which reads the whole clip.'}),
            'profile': (['quantized', 'bf16'], {'default': shared.DEFAULT_PROFILE, 'tooltip': 'quantized: INT8 base and NVFP4 text encoder, about 10 GB less VRAM, output very close to bf16. bf16: upstream as released.'}),
            'cpu_offload': ('BOOLEAN', {'default': True, 'tooltip': 'Stream the text encoder from RAM to save VRAM.'}),
            'free_comfy_vram': ('BOOLEAN', {'default': True}),
            'skip_ram_check': ('BOOLEAN', {'default': False}),
        }}

    RETURN_TYPES = (PREPARED_TYPE, 'IMAGE', 'IMAGE', 'IMAGE', 'IMAGE')
    RETURN_NAMES = ('prepared', 'prior', 'body', 'lattice', 'camera_frustum')
    FUNCTION = 'run'
    CATEGORY = CATEGORY
    DESCRIPTION = 'Reconstructs the chosen person and scene and renders the guide videos that condition the generation.'

    def run(self, clip, person_id, start_frame, frames, profile, cpu_offload=True, free_comfy_vram=True,
            skip_ram_check=False):
        ids = [p['track_id'] for p in clip['people']]
        if person_id not in ids:
            raise ValueError(f'Person {person_id} was not detected. Detected people: {", ".join(map(str, ids))}.')
        count = shared.choose_frames(clip['frames'], start_frame, frames)
        data_root = Path(clip['folder']) / shared.data_root_name(person_id, start_frame, count, profile, clip['tracking_id'])
        result = worker_client.run_worker(
            'prepare',
            ['--folder', clip['folder'], '--person', str(person_id), '--start', str(start_frame),
             '--frames', str(count), '--profile', profile, *_offload_args(cpu_offload)],
            profile=profile, label='prepare guides', free_comfy_vram=free_comfy_vram,
            skip_ram_check=skip_ram_check, cpu_offload=cpu_offload, progress=_progress_bar(),
            log_dir_fn=lambda: data_root / shared.CLIP_NAME / 'logs')
        prepared = dict(job=clip['folder'], data_root=result['data_root'], manifest=result['manifest'],
                        profile=profile, person=person_id, start=start_frame, frames=result['frames'],
                        fps=result.get('fps'), overlay=result['overlay'])
        renders = result['renders']
        images = [media.decode_video(renders[name]) for name in ('prior', 'body', 'lattice', 'camera_frustum')]
        return (prepared, *images)


LITECA_CHOICES = ['off', 'paper preset']
LITECA_PRESET_OF = {'off': 'off', 'paper preset': 'paper'}


class RulZExo2EgoGenerate:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'prepared': (PREPARED_TYPE,),
            'steps': ('INT', {'default': 50, 'min': 1, 'max': 100, 'tooltip': 'Denoising steps.'}),
            'seed': ('INT', {'default': 42, 'min': 0, 'max': 2147483647}),
            'cpu_offload': ('BOOLEAN', {'default': True, 'tooltip': 'Swap transformer blocks from RAM to save VRAM.'}),
            'blocks_to_swap': ('INT', {'default': 0, 'min': 0, 'max': 48, 'tooltip': 'H3 blocks (of 50) kept in RAM when cpu_offload is on. 0 uses upstream\'s default of 26. Each extra block saves about 0.4 GB of VRAM. Use 48 on a 16 GB card, with a clip of about 56 frames or fewer.'}),
            'free_comfy_vram': ('BOOLEAN', {'default': True}),
            'skip_ram_check': ('BOOLEAN', {'default': False}),
        }, 'optional': {
            # optional, so API-format prompts saved before these inputs existed still validate
            'liteca': (LITECA_CHOICES, {'default': 'off', 'tooltip': 'LiteCa feature caching (arXiv 2612.06318): skips whole passes through the 50 blocks on most steps after the first 8 and reuses a forecast instead. About 3 times faster at 50 steps, but fine texture gets softer: in our test plain 17 to 25 steps looked better for about the same time or a little more. A run of 8 steps or fewer skips nothing. Off runs exactly as before.'}),
            'liteca_cache': (list(shared.LITECA_CACHES), {'default': 'gpu', 'tooltip': 'Where LiteCa keeps its cached features. cpu saves VRAM and was as fast as gpu in our test. Only used when liteca is on.'}),
        }}

    RETURN_TYPES = ('VIDEO', 'IMAGE', 'FLOAT')
    RETURN_NAMES = ('video', 'frames', 'fps')
    FUNCTION = 'run'
    CATEGORY = CATEGORY
    DESCRIPTION = "Generates the first-person video. The model profile is the one chosen in Exo2Ego prepare guides."

    def run(self, prepared, steps, seed, cpu_offload=True, blocks_to_swap=0, free_comfy_vram=True, skip_ram_check=False,
            liteca='off', liteca_cache='gpu'):
        profile = prepared['profile']
        preset = LITECA_PRESET_OF.get(liteca)
        if preset is None:
            raise ValueError(f'unknown liteca setting {liteca!r}')
        if liteca_cache not in shared.LITECA_CACHES:
            raise ValueError(f'unknown liteca_cache setting {liteca_cache!r}')
        # off: no new name, no new arguments, exactly the earlier behaviour
        lite_name = dict(liteca=preset, liteca_cache=liteca_cache) if preset != 'off' else {}
        lite_args = ['--liteca', preset, '--liteca-cache', liteca_cache] if preset != 'off' else []
        out = Path(prepared['job']) / shared.output_name(prepared['data_root'], steps, seed, cpu_offload, **lite_name)
        result = worker_client.run_worker(
            'generate',
            ['--manifest', prepared['manifest'], '--data-root', prepared['data_root'], '--out', str(out), '--steps', str(steps), '--seed', str(seed),
             '--profile', profile, *_offload_args(cpu_offload), *lite_args],
            profile=profile, label='generate', free_comfy_vram=free_comfy_vram, skip_ram_check=skip_ram_check,
            cpu_offload=cpu_offload, blocks_to_swap=blocks_to_swap, progress=_progress_bar())
        from comfy_api.latest import InputImpl
        video = InputImpl.VideoFromFile(result['video'])  # keeps upstream's variable frame timing
        return (video, media.decode_video(result['video']), float(result['fps']))


NODE_CLASS_MAPPINGS = {
    'RulZExo2EgoDetectPeople': RulZExo2EgoDetectPeople,
    'RulZExo2EgoPrepareGuides': RulZExo2EgoPrepareGuides,
    'RulZExo2EgoGenerate': RulZExo2EgoGenerate,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    'RulZExo2EgoDetectPeople': 'Exo2Ego detect people',
    'RulZExo2EgoPrepareGuides': 'Exo2Ego prepare guides',
    'RulZExo2EgoGenerate': 'Exo2Ego generate',
}
