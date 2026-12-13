#!/bin/bash
# vast.ai provisioning script for ComfyUI-RulZ-casual_exo2ego.
#
# Use it with vast.ai's ComfyUI image (vastai/comfy) by setting the template variable
#   PROVISIONING_SCRIPT=https://raw.githubusercontent.com/speedyrulz/ComfyUI-RulZ-casual_exo2ego/main/vastai/provision.sh
# It runs once, on the first boot, before ComfyUI starts. It installs the node pack and its worker venv,
# downloads the model files, and puts the example workflow and upstream's example clips in place.
#
# Settings (template or account environment variables):
#   EXO2EGO_MODELS    quantized (default), bf16 or both: which H3 base model and text encoder to download.
#   HF_TOKEN          A Hugging Face read token whose account has access to facebook/sam3 and
#                     facebook/sam-3d-body-dinov3. Without it those files are skipped.
#   EXO2EGO_PACK_REF  Branch, tag or commit of this pack to install (default main).
#
# SMPL-X (body-models/smplx/SMPLX_NEUTRAL.npz) needs a login at smpl-x.is.tue.mpg.de and cannot be downloaded
# here. Copy it in after boot; the log at the end of this script says where.
set -uo pipefail

WORKSPACE_DIR="${WORKSPACE:-/workspace}"
COMFY="${WORKSPACE_DIR}/ComfyUI"
MODELS="${COMFY}/models"
EXO="${MODELS}/casual_exo2ego"
PACK="${COMFY}/custom_nodes/ComfyUI-RulZ-casual_exo2ego"
PACK_URL="https://github.com/speedyrulz/ComfyUI-RulZ-casual_exo2ego"
PACK_REF="${EXO2EGO_PACK_REF:-main}"
CHOICE="${EXO2EGO_MODELS:-quantized}"
HF="https://huggingface.co"
H3_REV="4b53a35191437de05370da548e59aeabe2a5a09a"     # Comfy-Org/MiniMax-H3

log() { echo "[exo2ego] $*"; }

case "$CHOICE" in quantized|bf16|both) ;; *) log "EXO2EGO_MODELS=$CHOICE is not quantized, bf16 or both; using quantized"; CHOICE=quantized ;; esac

STATUS_DIR="$(mktemp -d)"
problem() { log "PROBLEM: $*"; echo "$*" >> "$STATUS_DIR/problems"; }

# fetch <url> <destination> <sha256> [gated]. Reports its own problems; returns non-zero on failure.
fetch() {
    local url="$1" dst="$2" want="$3" gated="${4:-}" got name="${2#"$MODELS/"}"
    if [ -f "$dst" ]; then
        got="$(sha256sum "$dst" | cut -d' ' -f1)"
        if [ "$got" = "$want" ]; then log "present: $name"; return 0; fi
        log "checksum differs, downloading again: $name"; rm -f "$dst"
    fi
    if [ -n "$gated" ] && [ -z "${HF_TOKEN:-}" ]; then
        problem "$name skipped: gated, and HF_TOKEN is not set"; return 1
    fi
    mkdir -p "$(dirname "$dst")" || { problem "$name: cannot create its folder"; return 1; }
    rm -f "$dst.part"   # never resume a part file left by an earlier run
    log "downloading: $name"
    local ok=0
    if [ -n "$gated" ]; then
        # The token goes in through a file descriptor, so it never appears on a command line.
        curl -fsSL --retry 5 --retry-delay 5 -C - -H @<(printf 'Authorization: Bearer %s\n' "$HF_TOKEN") \
            -o "$dst.part" "$url" || ok=1
    else
        curl -fsSL --retry 5 --retry-delay 5 -C - -o "$dst.part" "$url" || ok=1
    fi
    if [ "$ok" -ne 0 ]; then rm -f "$dst.part"; problem "$name: download failed"; return 1; fi
    got="$(sha256sum "$dst.part" | cut -d' ' -f1)"
    if [ "$got" != "$want" ]; then rm -f "$dst.part"; problem "$name: checksum mismatch ($got)"; return 1; fi
    mv -f "$dst.part" "$dst" || { problem "$name: could not move the finished download into place"; return 1; }
    log "ok: $name"
}

# Each list entry: url|destination|sha256|gated
FILES=(
  "$HF/MLShih/casual_exo2ego/resolve/9d7559ad2d4602970e6461a432d93b2cce56b49b/weights/ego_adapter.safetensors|$EXO/ego_adapter.safetensors|bab72c9f26c8a3f2b7e10e06b33805283cbfd71716851ce2cddf5fdecb1c410b|"
  "$HF/drbaph/MiniMax-H3-Turbo-Lora-ComfyUI/resolve/bb2bc497cbaca89dadd0bcf1856eed4f8275be20/experimental/minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors|$EXO/h3/minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors|693f41129785f31a820d32100b698cdcc42182c27c291f37f47d1ca5f38f5c20|"
  "$HF/Comfy-Org/MiniMax-H3/resolve/$H3_REV/vae/minimax_h3_video_vae_fp16.safetensors|$EXO/h3/minimax_h3_video_vae_fp16.safetensors|7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522|"
  "$HF/yyfz233/Pi3X/resolve/bb1deea4d7423de5b30691739cb451a3f57dc1d5/config.json|$EXO/pi3x/config.json|0e7d23382f8dc98b6eb15c546a5cb6bfe0021e290d43d72adb0842d57b031967|"
  "$HF/yyfz233/Pi3X/resolve/bb1deea4d7423de5b30691739cb451a3f57dc1d5/model.safetensors|$EXO/pi3x/model.safetensors|69972d6e1c4492cb4d737a84fe940e357087d81c52f5c9b7c160b49c1f41669a|"
  "$HF/Ruicheng/moge-2-vitl-normal/resolve/cb0e8bbd6b1e243589717c78e750b1ba4c093acf/model.pt|$EXO/body/moge-2-vitl-normal/model.pt|280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01|"
  "$HF/facebook/sam3/resolve/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt|$EXO/body/sam3/sam3.pt|9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e|gated"
  "$HF/facebook/sam-3d-body-dinov3/resolve/11aaa346c7204874a1cbafe3d39a979080b2c55a/model.ckpt|$EXO/body/sam-3d-body-dinov3/model.ckpt|b5a2f9d305dd02626b967aa2e86021fba07065df66ce7a7e00ffb9664f150abf|gated"
  "$HF/facebook/sam-3d-body-dinov3/resolve/11aaa346c7204874a1cbafe3d39a979080b2c55a/model_config.yaml|$EXO/body/sam-3d-body-dinov3/model_config.yaml|1012fc3f39cb5e90e3f8fbadf7bded31604bfafdce0321d17a7c1a2d3f08b88d|gated"
  "$HF/facebook/sam-3d-body-dinov3/resolve/11aaa346c7204874a1cbafe3d39a979080b2c55a/assets/mhr_model.pt|$EXO/body/sam-3d-body-dinov3/assets/mhr_model.pt|352e271a6c42729c68554ceaea0c955e866970160c31e35506d782dc0f7377bc|gated"
)
if [ "$CHOICE" != bf16 ]; then FILES+=(
  "$HF/Comfy-Org/MiniMax-H3/resolve/$H3_REV/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors|$MODELS/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors|9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779|"
  "$HF/Comfy-Org/MiniMax-H3/resolve/$H3_REV/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors|$MODELS/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors|35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6|"
); fi
if [ "$CHOICE" != quantized ]; then FILES+=(
  "$HF/Comfy-Org/MiniMax-H3/resolve/$H3_REV/diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors|$MODELS/diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors|37c0da793e20ca735272ec2be655f08a2e10f97a3ec8fdfb40f5b39a736ed6fe|"
  "$HF/Comfy-Org/MiniMax-H3/resolve/$H3_REV/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors|$MODELS/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors|600d567f6a9629c8574e8e7041b199bdd9c59a986afa7906910a81919610607d|"
); fi

# 1. System packages the worker needs (the image has most of them) ------------------------------
log "installing system packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null 2>&1 || problem "apt-get update failed"
apt-get install -yqq git curl ffmpeg libgl1 libglib2.0-0 >/dev/null 2>&1 || problem "apt-get could not install git, curl, ffmpeg, libgl1 or libglib2.0-0"
# Python 3.12 for the worker venv: from apt if the image's Ubuntu has it, else the image's own (below).
apt-get install -yqq python3.12 python3.12-venv python3.12-dev >/dev/null 2>&1 || log "python3.12 is not available from apt; using the image's Python"

# 2. Downloads in the background while the pack and its venv install -----------------------------
log "downloading ${#FILES[@]} model files (profile choice: $CHOICE)"
(
    for entry in "${FILES[@]}"; do
        IFS='|' read -r url dst sha gated <<<"$entry"
        fetch "$url" "$dst" "$sha" "$gated" &
        while [ "$(jobs -rp | wc -l)" -ge 4 ]; do sleep 2; done
    done
    wait
    touch "$STATUS_DIR/downloads_finished"
) &
DL_PID=$!

# 3. The node pack --------------------------------------------------------------------------------
PACK_OK=1
if [ -d "$PACK/.git" ]; then
    log "updating the pack to $PACK_REF"
    git -C "$PACK" fetch -q origin \
        && git -C "$PACK" checkout -q "$PACK_REF" \
        && { [ -z "$(git -C "$PACK" symbolic-ref -q HEAD)" ] || git -C "$PACK" merge -q --ff-only "origin/$PACK_REF"; } \
        || { problem "could not update the pack to $PACK_REF"; PACK_OK=0; }
else
    log "cloning the pack ($PACK_REF)"
    git clone -q "$PACK_URL" "$PACK" && git -C "$PACK" checkout -q "$PACK_REF" \
        || { problem "could not clone the pack at $PACK_REF"; PACK_OK=0; }
fi
[ -f "$PACK/install.sh" ] || { problem "the pack is missing, so nothing was installed"; PACK_OK=0; }
PACK_REV="$(git -C "$PACK" rev-parse --short HEAD 2>/dev/null || echo none)"

# 4. Worker venv: install.sh needs Python 3.12; fall back to the image's own Python 3.12 ------------
WORKER_PATH="$PATH"
if ! command -v python3.12 >/dev/null 2>&1 && [ -x /venv/main/bin/python3.12 ]; then WORKER_PATH="/venv/main/bin:$PATH"; fi
if [ "$PACK_OK" = 1 ]; then
    log "running install.sh (upstream clone and worker venv, while the downloads continue)"
    PATH="$WORKER_PATH" bash "$PACK/install.sh" --comfyui "$COMFY" || problem "install.sh failed on the first run (see the log above)"
fi
log "waiting for the model downloads"
wait "$DL_PID"
[ -f "$STATUS_DIR/downloads_finished" ] || problem "the download step stopped early; some files may be missing"
if [ "$PACK_OK" = 1 ]; then
    log "running install.sh again to link the downloaded H3 files"
    PATH="$WORKER_PATH" bash "$PACK/install.sh" --comfyui "$COMFY" || problem "install.sh failed on the second run (see the log above)"
fi

# 5. Example workflow and clips -------------------------------------------------------------------
if [ "$PACK_OK" = 1 ]; then
    mkdir -p "$COMFY/user/default/workflows" "$COMFY/input"
    cp -f "$PACK/example_workflows/casual_exo2ego.json" "$COMFY/user/default/workflows/casual_exo2ego.json" \
        || problem "could not copy the example workflow"
    UPSTREAM="${EXO2EGO_HOME:-$HOME/casual_exo2ego}/upstream"
    for v in "$UPSTREAM"/examples/videos/*.mp4; do
        [ -f "$v" ] && { cp -n "$v" "$COMFY/input/" || problem "could not copy $(basename "$v") to input/"; }
    done
    SHORT="$COMFY/input/parkour_56f.mp4"
    if [ -f "$COMFY/input/parkour.mp4" ] && [ ! -f "$SHORT" ]; then
        # A clip short enough for a 16 GB card (see the README). Written to a temporary name first.
        ffmpeg -loglevel error -y -i "$COMFY/input/parkour.mp4" -frames:v 56 -c:v libx264 -crf 14 -pix_fmt yuv420p \
            "$SHORT.tmp.mp4" && mv -f "$SHORT.tmp.mp4" "$SHORT" \
            || { rm -f "$SHORT.tmp.mp4"; problem "could not make parkour_56f.mp4"; }
    fi
fi

# 6. Summary --------------------------------------------------------------------------------------
for entry in "${FILES[@]}"; do
    IFS='|' read -r url dst sha gated <<<"$entry"
    [ -f "$dst" ] || grep -qF "${dst#"$MODELS/"}" "$STATUS_DIR/problems" 2>/dev/null || problem "${dst#"$MODELS/"} is missing"
done
SMPLX="$EXO/body-models/smplx/SMPLX_NEUTRAL.npz"
echo
log "==================== Exo2Ego setup summary ===================="
log "ComfyUI: $COMFY   pack: $PACK_REF ($PACK_REV)   models: $CHOICE"
if [ -s "$STATUS_DIR/problems" ]; then
    log "Problems:"; while read -r p; do log "  - $p"; done < "$STATUS_DIR/problems"
else
    log "All downloads and install steps succeeded."
fi
if [ ! -f "$SMPLX" ]; then
    log "SMPL-X is still missing (expected: it needs your own login). Copy SMPLX_NEUTRAL.npz to:"
    log "  $SMPLX"
    log "for example: scp -P <ssh port> SMPLX_NEUTRAL.npz root@<instance ip>:$SMPLX"
fi
[ "$PACK_OK" = 1 ] && log "Workflow: Workflows > casual_exo2ego. Example clips are in input/ (parkour_56f.mp4 is 56 frames)."
log "================================================================"
rm -rf "$STATUS_DIR"
exit 0
