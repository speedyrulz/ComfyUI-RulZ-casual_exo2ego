# ComfyUI-RulZ-casual_exo2ego

ComfyUI nodes that turn a third-person video into the first-person video of a person in it. They wrap
[Casual Exo2Ego](https://github.com/ShihMengLi/casual_exo2ego) (MIT) by Meng-Li Shih, Yu-Hsuan Yeh, Yu-Lun Liu
and Brian Curless. The upstream code runs unchanged, apart from one small patch, in its own Python venv. The
nodes start it as worker processes, so none of its dependencies touch your ComfyUI environment.

Status (2026-12-13): both profiles ran the example workflow end to end in ComfyUI on a 96 GB RTX PRO 6000.
The `quantized` profile matches `bf16` closely (see [Measured](#measured)). A 16 GB card should work for short
clips only: about 56 frames or fewer, with `blocks_to_swap` at 48. That was measured on the big card and has
**not yet been run on a real 16 GB card**.

## Requirements

- Linux or WSL2 (upstream uses `fcntl`; it does not run on Windows directly). x86_64, Python 3.12, git.
- An NVIDIA GPU with CUDA 12.8 drivers. Upstream was only tested on an 80 GB H200.
- VRAM: the `bf16` profile peaks at about 38 GB and the `quantized` one at about 28 GB on a 90-frame window
  with the default settings. A 16 GB card needs the `quantized` profile, a clip of about 56 frames or fewer and
  `blocks_to_swap` 48 (see [Measured](#measured)).
- Expect to need a lot of system RAM. Rough free-RAM estimates the nodes check before they start:

  | Step | quantized | bf16 |
  | --- | --- | --- |
  | detect people | 10 GB | 10 GB |
  | prepare guides | 24 GB | 64 GB |
  | generate | 30 GB | 50 GB |

  These RAM figures are estimates, not measurements. VRAM is not checked. Turn on `skip_ram_check` to run anyway.
- About 113 GB of disk for the bf16 files, less for the quantized ones, plus the venv (several GB).

## Install

Put this folder in `ComfyUI/custom_nodes/`, then in a Linux or WSL shell:

```bash
cd ComfyUI/custom_nodes/ComfyUI-RulZ-casual_exo2ego
bash install.sh                       # --comfyui DIR and --home DIR are optional
```

`install.sh` is safe to run again. It clones upstream at the pinned commit into `~/casual_exo2ego/upstream`,
applies `patches/profile.patch`, creates `~/casual_exo2ego/venv` with upstream's own install (torch 2.10.0 for
CUDA 12.8, then `requirements.txt`), creates `ComfyUI/models/casual_exo2ego/`, links the quantized and bf16 H3
files from `models/diffusion_models` and `models/text_encoders` when they are there (it never replaces a file), points
upstream's `weights/` at the models folder, and prints which model files are missing, incomplete or the wrong size,
and where to get them. It compares file sizes, not checksums. It does not use sudo.

To install somewhere else, pass `--home DIR` and start ComfyUI with `EXO2EGO_HOME=DIR`.

## Run on vast.ai

`vastai/provision.sh` sets up a rented machine that runs vast.ai's ComfyUI image (`vastai/comfy`). On the first
boot, before ComfyUI starts, it installs this pack and its worker venv, downloads the model files and checks
each one against its SHA-256. It also adds the example workflow (Workflows > casual_exo2ego) and upstream's
example clips to `input/`, plus `parkour_56f.mp4`, a 56-frame clip short enough for a 16 GB card.

1. Create a template from vast.ai's ComfyUI template and add these environment variables:
   - `PROVISIONING_SCRIPT=https://raw.githubusercontent.com/speedyrulz/ComfyUI-RulZ-casual_exo2ego/main/vastai/provision.sh`
   - `EXO2EGO_MODELS=quantized` (or `bf16`, or `both`). Quantized needs about 58 GB of model files, bf16 about
     115 GB, both about 150 GB. Give the machine at least 120, 170 or 200 GB of disk.
2. For the gated SAM 3 and SAM 3D Body files, set `HF_TOKEN` in your vast.ai account's environment variables,
   not in the template: a Hugging Face read token from an account that has access to both. Without it, those
   files are skipped and the summary says so.
3. SMPL-X needs a login on its own site, so it cannot be downloaded on the machine. After boot, copy your
   `SMPLX_NEUTRAL.npz` to `/workspace/ComfyUI/models/casual_exo2ego/body-models/smplx/` (for example with
   `scp`). Detection works without it; preparing the guides needs it.

Setup takes about 5 minutes on a machine with fast download (tested 2026-12-13 on an RTX 5090 with about
6.7 Gbps: 58 GB of model files plus the venv in 4 minutes) and longer on slower ones. The log is in the instance portal and in
`/var/log/portal/`. It ends with a summary that lists anything that failed or is missing. Use a GPU with at
least 32 GB for the full-length example clip, or 16 GB for the 56-frame one (see [Measured](#measured)).

## Model files

Everything goes under `ComfyUI/models/casual_exo2ego/`, in the same layout as upstream's `weights/` folder.
Check the [MiniMax H3 licence](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) before downloading the H3 files and
the adapter.

| Path under `models/casual_exo2ego/` | Needed for | Source |
| --- | --- | --- |
| `body/sam3/sam3.pt` | all | [facebook/sam3](https://huggingface.co/facebook/sam3). **Gated**: request access with your own account. |
| `body/sam-3d-body-dinov3/model.ckpt`, `model_config.yaml`, `assets/mhr_model.pt` | all | [facebook/sam-3d-body-dinov3](https://huggingface.co/facebook/sam-3d-body-dinov3). **Gated**: request access with your own account. |
| `body-models/smplx/SMPLX_NEUTRAL.npz` | all | [SMPL-X downloads](https://smpl-x.is.tue.mpg.de/). **Gated**: register and accept the licence. |
| `body-models/smplx_vert_segmentation.json` | all | Tracked in upstream; `install.sh` copies it. |
| `body/moge-2-vitl-normal/model.pt` | all | [Ruicheng/moge-2-vitl-normal](https://huggingface.co/Ruicheng/moge-2-vitl-normal) |
| `pi3x/config.json`, `pi3x/model.safetensors` | all | [yyfz233/Pi3X](https://huggingface.co/yyfz233/Pi3X) |
| `ego_adapter.safetensors` | all | [MLShih/casual_exo2ego](https://huggingface.co/MLShih/casual_exo2ego/resolve/main/weights/ego_adapter.safetensors) (MiniMax H3 licence) |
| `h3/minimax_h3_video_vae_fp16.safetensors` | all | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) (`vae/`) |
| `h3/minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors` | all | [drbaph/MiniMax-H3-Turbo-Lora-ComfyUI](https://huggingface.co/drbaph/MiniMax-H3-Turbo-Lora-ComfyUI) (`experimental/`) |
| `h3/minimax_h3_ref2va_pruned_int8_convrot.safetensors` | quantized | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) (`diffusion_models/`) |
| `h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | quantized | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) (`text_encoders/`) |
| `h3/minimax_h3_ref2va_pruned_bf16.safetensors` | bf16 | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) (`diffusion_models/`) |
| `h3/qwen3vl_32b_minimax_h3_bf16.safetensors` | bf16 | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) (`text_encoders/`) |

Three of these are gated and need your own account: SAM 3, SAM 3D Body and SMPL-X. Nothing in this pack
downloads them for you. If the quantized or bf16 H3 files already sit in `models/diffusion_models` and
`models/text_encoders`, `install.sh` links them into `h3/`.

## Nodes

All nodes are in the category `RulZ/Exo2Ego`. The example workflow is in `example_workflows/casual_exo2ego.json`.

**Exo2Ego detect people**: finds up to three people and tracks them with SAM 3.
- Inputs: `video`, `free_comfy_vram` (unload ComfyUI's models first, default on), `skip_ram_check`.
- Outputs: `people_preview` (the first frame with each person's box and a "Person N" label), `clip`, `info`.
- The original file bytes are stored under `jobs/<sha256 prefix>/clip.mp4`. Clips over 1920 px on the long side
  are resized once, as upstream's demo does. There is no frame cap here; a clip needs at least 22 frames.
  Detection and tracking are cached per clip.

**Exo2Ego prepare guides**: reconstructs the chosen person and the scene and renders the guide videos.
- Inputs: `clip`, `person_id` (1 to 3), `start_frame`, `frames` (`auto`, 22, 39, 56, 73, 90 or 107), `profile`
  (`quantized` default, or `bf16`), `cpu_offload` (default on), `free_comfy_vram`, `skip_ram_check`.
- Outputs: `prepared`, and the guide videos as image batches: `prior`, `body`, `lattice`, `camera_frustum`.

**Exo2Ego generate**: runs the denoising.
- Inputs: `prepared` (carries the profile), `steps` (default 50), `seed` (default 42), `cpu_offload`,
  `blocks_to_swap`, `free_comfy_vram`, `skip_ram_check`, `liteca` (`off` default, or `paper preset`),
  `liteca_cache` (`gpu` default, or `cpu`).
- `blocks_to_swap` (0 to 48, default 0) is how many of the 50 H3 blocks are kept in RAM when `cpu_offload` is on.
  0 means upstream's own value, 26. Each extra block saves about 0.4 GB of VRAM; on the test machine it cost no
  speed (a slower PCIe link may). Use 48 on a 16 GB card. It cannot make up for a long clip: the rest of the
  memory grows with the number of frames. It is passed to the worker as `EXO2EGO_BLOCKS_TO_SWAP`, which the
  patch reads.
- Outputs: `video` (upstream's `generated.mp4` as a VIDEO, so its frame timing is kept), `frames`, `fps`.
- `liteca` and `liteca_cache` turn on [LiteCa](#liteca-feature-caching); see below. Off, the node runs as before.

Two ComfyUI servers can share one install (one worker home). Each clip folder has a lock: detection takes it
exclusively, preparation holds it shared while it reads the tracking cache, and generation holds upstream's
own lock on the prepared folder. A second run on the same clip waits and says so in the console. Two runs
still compete for the same GPU and RAM, so run one at a time per GPU.

Typical use: queue the workflow once, look at the preview, set `person_id`, queue again. Detection is cached,
so the second run starts at the guides. Cancelling in ComfyUI stops the worker and everything it started.

## LiteCa feature caching

Off by default; with `liteca` set to `off` nothing changes: same command line, same output folder name, same
behaviour. **In our test, simply running fewer steps gave a better video in about the same time** (see the table),
so try `steps` 17 to 25 first.

LiteCa ([arXiv:2612.06318](https://arxiv.org/abs/2612.06318)) saves time by not running the 50 H3 blocks on every
step. On most steps after a warm-up no block runs at all: the generated video tokens' block-stack output is
replaced by a forecast fitted to the earlier full passes (a few cached features per sublayer, a first-order
Taylor forecast and a small correction fitted at each full pass), and the other tokens (text, reference, body)
are not computed on that step. The embedding, the final layer and the VAE run as usual.
The `paper preset` is the one published for H3: gate rank 3, warm-up 8 steps, a full pass every 5 steps after
that. At 50 steps that is 16 full passes and 34 skipped ones (steps 0-7, then 12, 17, ..., 47).

Measured on 2026-12-15 on a rented L40S: `quantized`, the 56-frame `parkour_56f.mp4`, `blocks_to_swap` 48, seed 42.
One clip, so take it as a guide. SSIM is the similarity to the normal 50-step video (1.0 is identical); fine detail
is the variance of an edge filter (higher is sharper).

| Run | Generate time | Peak VRAM | SSIM | Fine detail |
| --- | --- | --- | --- | --- |
| 50 steps | 1,199 s | 13.7 GB | 1.00 | 120 |
| 25 steps | 620 s | 13.7 GB | 0.94 | 113 |
| 17 steps | 439 s | 13.7 GB | 0.92 | 107 |
| 50 steps, `paper preset`, cache on `gpu` | 405 s | 14.9 GB | 0.89 | 73 |
| 50 steps, `paper preset`, cache on `cpu` | 407 s | 14.3 GB | 0.89 | 73 |
| 50 steps, 16 full passes with the last 5 steps full (worker only) | 417 s | 14.3 GB | 0.91 | 95 |

- The scene and movement match, but fine texture gets softer. The preset skips the last two steps, where this
  model's schedule still removes a lot of noise.
- `bf16`: 1,363 s without and 463 s with the preset, 32.2 and 33.4 GB, SSIM 0.89.
- `cpu` gives the same video as `gpu`, to the byte, at the same speed here, and needs less VRAM.
- With every step run in full (`--liteca-anchor-steps all`) the output equals the normal run to the byte.
- A run of 8 steps or fewer skips nothing and runs normally.

- `liteca`: `off` or `paper preset`.
- `liteca_cache`: where the cached features live. `cpu` keeps them in RAM and streams them in chunks on each
  skipped step, to save VRAM; it was as fast as `gpu` in our test. Only used when `liteca` is on.

How it is wired: the worker runs a small entry point, `worker/liteca_generate.py`, in place of upstream's
inference subprocess. It calls upstream's own `generate()` with a few model functions wrapped in that process
only; nothing in upstream or in `patches/` changes, and the same locks, interpreter and arguments are used. Only
the generated target video rows are cached. The checks that make a wrong setup fail loudly (rather than give a
quietly worse video) live in `worker/liteca_ego.py`. The caches are freed before the VAE decodes.

A LiteCa run writes to its own folder (`..._lcpaper-gpu` or `..._lcpaper-cpu`), so it never reuses or overwrites
a plain run, and its `liteca.json` next to `result.json` records the settings, which steps were full and
which skipped, and the cache size. The worker's `EXO2EGO_RESULT` line carries the
same under `liteca`. For tuning, the worker also takes `--liteca-anchor-steps` (`all` or a list such as
`0,1,2,5,8`); it is not on the node. Only the node derives folder names, so when you run the worker yourself
give each anchor list its own `--out` folder; a second run in the same folder overwrites the first.

The LiteCa algorithm (`worker/liteca_core/`, the parts of LiteCa's own code this option needs) is by the LiteCa
authors, [github.com/samynhn/LiteCa](https://github.com/samynhn/LiteCa), under the Apache License 2.0; its
`LICENSE` and `NOTICE` are in that folder.

## Profiles

- `bf16`: upstream as released (BF16 base model and Qwen3-VL encoder). Same behaviour as the unpatched code.
- `quantized`: the INT8 ConvRot pruned base model and the NVFP4/AWQ Qwen3-VL encoder. Everything else is
  unchanged. Output is very close to `bf16` and it uses about 10 GB less VRAM (see below).

## Measured

On 2026-12-13, on a rented RTX PRO 6000 (96 GB), through the example workflow in ComfyUI, with upstream's
`examples/videos/parkour.mp4` (100 frames, 1080p, one person), 50 steps, seed 42, default settings unless noted.

| Run | Total time | Peak VRAM in generate |
| --- | --- | --- |
| `bf16`, 90-frame window | 22 min 15 s | 37.7 GB |
| `quantized`, 90-frame window | 20 min 42 s | 27.7 GB |
| `quantized`, 90-frame window, `blocks_to_swap` 46 | generate took the same time | 20.0 GB |
| `quantized`, 56-frame clip, `blocks_to_swap` 48 | 11 min 25 s | 13.6 GB |

- Quality: with the same guides, `quantized` against `bf16` scores SSIM 0.93 and PSNR 31.7 dB; the two videos
  look the same apart from fine detail.
- Peak VRAM of the other steps on the 100-frame clip: detection 7.6 GB, body 7.5 GB, text encoder (NVFP4 with
  offload) about 11 GB, VAE 7.6 GB.
- The scene step (Pi3X) is the hardest one to fit, and it reads **the whole clip**, not just the `frames`
  window: 27.2 GiB for 100 frames, 23.7 for 90, 15.1 for 60 and 14.2 for 56. So on a 16 GB card, trim the
  clip itself to about 56 frames before loading it; a smaller `frames` setting alone does not help this step.
- The body step gives slightly different results on each run (camera paths about 3 mm apart). That is
  upstream's own behaviour.
- Not yet measured: a run on a real 16 GB card, where Windows and other programs also use VRAM, and speed on
  consumer cards.

The profile is set with the environment variable `EXO2EGO_PROFILE`, which the nodes pass to the worker.
Upstream's stage receipts do not record the profile, so each profile gets its own data folder.

## The patch

`patches/profile.patch` changes four files of upstream's `src/casual_exo2ego/` and nothing else:
`common.py` (the `profile()` and `swap_blocks()` helpers and the model file names), `inference.py` (loads the base model as INT8 in
`quantized`, and takes the number of swapped blocks from `EXO2EGO_BLOCKS_TO_SWAP`, default 26 as upstream), `stages.py` (loads the text encoder as NVFP4/AWQ in `quantized`) and `dmd_rgb_only.py` (keeps the
DMD adapter in bfloat16 instead of casting it to the int8 weight type, which would have broken it silently).
With `EXO2EGO_PROFILE` unset or `bf16` the code behaves as before.

## Where files go

Under the worker home (`~/casual_exo2ego` or `$EXO2EGO_HOME`):

- `upstream/`: the patched clone. `venv/`: the worker's Python. `scratch/`: caches and temporary files.
- `jobs/<clip id>/clip.mp4`, `selection.json`, `tracking.*`: one folder per input clip.
- `jobs/<clip id>/data_p<person>_s<start>_f<frames>_<profile>_t<tracking id>/clip/`: the prepared guides and stage logs.
- `jobs/<clip id>/out_<data folder>_s<steps>_seed<seed>_off<0|1>/clip/`: `generated.mp4`, `generated.safetensors`, `result.json`.
  With LiteCa on the folder name ends in `_lcpaper-gpu` or `_lcpaper-cpu`, and `liteca.json` sits next to
  `result.json`.

Delete a folder under `jobs/` to free space. The nodes follow the newest stage log in the data folder and
show its progress in the ComfyUI progress bar and the console.

## Tests

```bash
python -m pytest tests -q
```

The tests are offline: they stub ComfyUI and need no GPU. The LiteCa glue has CPU-only tests against upstream's
real tiny H3 transformer; run them in WSL with the worker's own Python (no pytest there):
`bash tests/run_liteca_tests.sh`. They skip when torch or upstream is missing.

## Credit and licences

- Casual Exo2Ego: Meng-Li Shih, Yu-Hsuan Yeh, Yu-Lun Liu, Brian Curless. *Casual Exo2Ego: From Third-Person
  Recordings to First-Person Videos.* [arXiv:2612.16424](https://arxiv.org/abs/2612.16424),
  [project page](https://casual-exo2ego.github.io/). Cite the paper when you use results from this pack.
- Upstream code is under the MIT licence. The ego-view adapter is under the
  [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE). Other models
  and code keep their own terms; see upstream's `licenses/` folder (`THIRD_PARTY.md`, `DATASET_LICENSES.md`).
- LiteCa: [arXiv:2612.06318](https://arxiv.org/abs/2612.06318),
  [github.com/samynhn/LiteCa](https://github.com/samynhn/LiteCa), Apache License 2.0. `worker/liteca_core/` is a
  copy of its model-agnostic core and keeps that licence.
- The patch and the nodes in this pack are MIT licensed.
