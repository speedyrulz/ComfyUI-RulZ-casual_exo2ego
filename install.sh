#!/usr/bin/env bash
# Installs the worker for ComfyUI-RulZ-casual_exo2ego: a patched clone of casual_exo2ego in its own venv.
# Safe to run again. Needs git and python3.12 (with venv); does not use sudo.
#
#   bash install.sh [--comfyui DIR] [--home DIR]
#
#   --comfyui  ComfyUI folder (models go in DIR/models/casual_exo2ego). Default: two levels above this
#              pack when it sits in custom_nodes, else ~/ComfyUI.
#   --home     Worker home. Default: $EXO2EGO_HOME, else ~/casual_exo2ego.
set -euo pipefail

UPSTREAM_URL="https://github.com/ShihMengLi/casual_exo2ego"
PIN="e792f71323f488ec0744756e2df82d7a1e5faf1d"

PACK="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMFY=""
HOME_DIR="${EXO2EGO_HOME:-$HOME/casual_exo2ego}"

die() { echo "ERROR: $*" >&2; exit 1; }
say() { echo "== $*"; }

while [ $# -gt 0 ]; do
    case "$1" in
        --comfyui) [ $# -ge 2 ] || die "--comfyui needs a folder"; COMFY="$2"; shift 2 ;;
        --home)    [ $# -ge 2 ] || die "--home needs a folder"; HOME_DIR="$2"; shift 2 ;;
        -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
done

if [ -z "$COMFY" ]; then
    if [ "$(basename "$(dirname "$PACK")")" = "custom_nodes" ]; then
        COMFY="$(dirname "$(dirname "$PACK")")"
    else
        COMFY="$HOME/ComfyUI"
    fi
fi
[ -d "$COMFY" ] || die "ComfyUI folder not found: $COMFY (use --comfyui)"
COMFY="$(cd "$COMFY" && pwd)"
mkdir -p "$HOME_DIR"
HOME_DIR="$(cd "$HOME_DIR" && pwd)"
UP="$HOME_DIR/upstream"
VENV="$HOME_DIR/venv"
MODELS="$COMFY/models/casual_exo2ego"
PATCH="$PACK/patches/profile.patch"

command -v git >/dev/null || die "git is required"
PY=""
for c in python3.12 python3; do
    if command -v "$c" >/dev/null && [ "$("$c" -c 'import sys;print("%d.%d"%sys.version_info[:2])')" = "3.12" ]; then PY="$c"; break; fi
done
[ -n "$PY" ] || die "Python 3.12 is required (upstream pins torch 2.10 and a Python 3.12 pytorch3d wheel). On Ubuntu: apt install python3.12 python3.12-venv"
[ -f "$PATCH" ] || die "missing $PATCH"

say "Pack: $PACK"
say "ComfyUI: $COMFY"
say "Worker home: $HOME_DIR"

# 1. Upstream clone at the pinned commit -------------------------------------------------------
if [ -d "$UP/.git" ]; then
    head="$(git -C "$UP" rev-parse HEAD)"
    [ "$head" = "$PIN" ] || die "$UP is at $head, expected $PIN. Remove the folder or check out the pinned commit."
    say "Upstream clone is at the pinned commit"
else
    [ ! -e "$UP" ] || die "$UP exists but is not a git clone"
    say "Cloning upstream"
    git clone --quiet "$UPSTREAM_URL" "$UP"
    git -C "$UP" checkout --quiet "$PIN"
fi

# 2. The one patch (EXO2EGO_PROFILE, EXO2EGO_BLOCKS_TO_SWAP) -------------------------------------
# An older patch version in patches/old/ is reversed first, so an upgrade is one run of this script.
if git -C "$UP" apply -R --check "$PATCH" >/dev/null 2>&1; then
    say "profile.patch is already applied"
elif git -C "$UP" apply --check "$PATCH" >/dev/null 2>&1; then
    git -C "$UP" apply "$PATCH"
    say "Applied profile.patch"
else
    upgraded=0
    for old in "$PACK"/patches/old/*.patch; do
        [ -f "$old" ] || continue
        if git -C "$UP" apply -R --check "$old" >/dev/null 2>&1; then
            git -C "$UP" apply -R "$old"
            if git -C "$UP" apply --check "$PATCH" >/dev/null 2>&1; then
                git -C "$UP" apply "$PATCH"
                say "Replaced $(basename "$old") with profile.patch"
                upgraded=1
                break
            fi
            git -C "$UP" apply "$old"   # put it back before failing
            break
        fi
    done
    [ "$upgraded" = 1 ] || die "profile.patch neither applies nor is already applied in $UP. Local changes there? Check: git -C $UP status"
fi

# 3. venv with upstream's own install -----------------------------------------------------------
want="$(sha256sum "$UP/requirements.txt" | cut -d' ' -f1)-torch2.10.0-cu128"
if [ -e "$VENV" ] && ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
    # A half-made venv: remove it, but only a folder inside the worker home that is really a venv.
    case "$VENV" in "$HOME_DIR"/*) ;; *) die "$VENV is not inside $HOME_DIR; not removing it" ;; esac
    [ -f "$VENV/pyvenv.cfg" ] || die "$VENV has no pyvenv.cfg, so it does not look like a venv; remove it yourself"
    say "Removing the unusable venv at $VENV"
    rm -rf "$VENV"
fi
if [ -x "$VENV/bin/python" ] && [ -f "$VENV/.exo2ego_installed" ] && [ "$(cat "$VENV/.exo2ego_installed")" = "$want" ]; then
    say "venv is already installed"
else
    if [ ! -x "$VENV/bin/python" ]; then
        say "Creating venv"
        "$PY" -m venv "$VENV" || die "venv creation failed. On Ubuntu: apt install python3.12-venv"
    fi
    export PIP_DISABLE_PIP_VERSION_CHECK=1
    say "Installing torch 2.10.0 (CUDA 12.8)"
    "$VENV/bin/python" -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
    say "Installing build tools and upstream requirements"
    "$VENV/bin/python" -m pip install "setuptools==78.1.0" wheel   # some requirements build from source
    (cd "$UP" && "$VENV/bin/python" -m pip install -r requirements.txt)
    echo "$want" > "$VENV/.exo2ego_installed"
fi

# 4. Model folder, links and upstream's weights/ symlink ----------------------------------------
say "Model folder: $MODELS"
mkdir -p "$MODELS/h3" "$MODELS/body-models"
TRACKED="body-models/smplx_vert_segmentation.json"
if [ ! -f "$MODELS/$TRACKED" ]; then
    if [ -f "$UP/weights/$TRACKED" ]; then
        cp "$UP/weights/$TRACKED" "$MODELS/$TRACKED"
    else   # e.g. a dangling old link: take the tracked copy from the pinned commit
        git -C "$UP" show "HEAD:weights/$TRACKED" > "$MODELS/$TRACKED" \
            || die "could not restore weights/$TRACKED from upstream's git history"
    fi
fi

link_if_present() {  # link_if_present <source file> <link in h3/>
    local src="$1" dst="$2"
    [ -f "$src" ] || return 0
    if [ -e "$dst" ] || [ -L "$dst" ]; then return 0; fi   # never replace anything
    ln -s "$(readlink -f "$src")" "$dst"
    echo "   linked $(basename "$dst")"
}
link_if_present "$COMFY/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors" "$MODELS/h3/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
link_if_present "$COMFY/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"          "$MODELS/h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
link_if_present "$COMFY/models/diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors"          "$MODELS/h3/minimax_h3_ref2va_pruned_bf16.safetensors"
link_if_present "$COMFY/models/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors"               "$MODELS/h3/qwen3vl_32b_minimax_h3_bf16.safetensors"

W="$UP/weights"
if [ -L "$W" ]; then
    ln -sfn "$MODELS" "$W"   # also replaces a dangling link
elif [ -d "$W" ]; then
    real_w="$(readlink -f "$W")"; real_m="$(readlink -f "$MODELS")"
    [ "$real_w" != "$real_m" ] || die "$W is the models folder itself; use a models folder outside the clone"
    case "$real_m/" in "$real_w/"*) die "the models folder $MODELS is inside $W; not touching it" ;; esac
    # Replace upstream's own folder only when every entry in it (files, links, anything else) already has an
    # identical file at the same place in the models folder.
    while IFS= read -r -d '' f; do
        rel="${f#"$W/"}"
        m="$MODELS/$rel"
        # The copy must be a real, separate file: not a link, not inside $W, not the same inode as $f.
        [ -f "$f" ] && [ ! -L "$f" ] && [ -f "$m" ] && [ ! -L "$m" ] && [ ! "$f" -ef "$m" ] || \
            die "$f has no separate regular copy at $m; move it there, then run install.sh again"
        case "$(readlink -f "$m")/" in "$real_w/"*) die "$m resolves into $W; not touching it" ;; esac
        cmp -s "$f" "$m" || die "$f differs from $m; move it there, then run install.sh again"
    done < <(find "$W" ! -type d -print0)
    rm -r "$W"
    ln -s "$MODELS" "$W"
elif [ ! -e "$W" ]; then
    ln -s "$MODELS" "$W"
else
    die "$W is neither a folder nor a link"
fi
# The tracked json now lives behind the link; tell git not to report it as deleted.
git -C "$UP" update-index --skip-worktree "weights/$TRACKED" 2>/dev/null || true
say "weights/ in the clone now points to the models folder"

# 5. Checklist ----------------------------------------------------------------------------------
say "Model files"
"$PY" - "$UP/assets.json" "$MODELS" <<'PY'
import json, os, sys
assets = json.load(open(sys.argv[1]))["files"]
models = sys.argv[2]
gated = {
    "body/sam3/sam3.pt": "gated: request access at https://huggingface.co/facebook/sam3, then download with your own account",
    "body/sam-3d-body-dinov3/model.ckpt": "gated: request access at https://huggingface.co/facebook/sam-3d-body-dinov3",
    "body/sam-3d-body-dinov3/model_config.yaml": "gated: same repo as model.ckpt",
    "body/sam-3d-body-dinov3/assets/mhr_model.pt": "gated: same repo as model.ckpt (assets/mhr_model.pt)",
    "body-models/smplx/SMPLX_NEUTRAL.npz": "gated: register and accept the licence at https://smpl-x.is.tue.mpg.de/",
}
public = {
    "body/moge-2-vitl-normal/model.pt": "https://huggingface.co/Ruicheng/moge-2-vitl-normal",
    "pi3x/config.json": "https://huggingface.co/yyfz233/Pi3X",
    "pi3x/model.safetensors": "https://huggingface.co/yyfz233/Pi3X",
    "ego_adapter.safetensors": "https://huggingface.co/MLShih/casual_exo2ego (weights/ego_adapter.safetensors; MiniMax H3 licence)",
    "h3/minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors": "https://huggingface.co/drbaph/MiniMax-H3-Turbo-Lora-ComfyUI (experimental/)",
    "h3/minimax_h3_video_vae_fp16.safetensors": "https://huggingface.co/Comfy-Org/MiniMax-H3 (vae/)",
    "h3/minimax_h3_ref2va_pruned_bf16.safetensors": "https://huggingface.co/Comfy-Org/MiniMax-H3 (diffusion_models/), bf16 profile only",
    "h3/qwen3vl_32b_minimax_h3_bf16.safetensors": "https://huggingface.co/Comfy-Org/MiniMax-H3 (text_encoders/), bf16 profile only",
}
extra = [  # not in upstream's list: the quantized profile's files
    ("h3/minimax_h3_ref2va_pruned_int8_convrot.safetensors", 20970379616,
     "https://huggingface.co/Comfy-Org/MiniMax-H3 (diffusion_models/), quantized profile"),
    ("h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", 15687142551,
     "https://huggingface.co/Comfy-Org/MiniMax-H3 (text_encoders/), quantized profile"),
]
rows = [(a["path"][len("weights/"):], a.get("bytes", 0), None) for a in assets if a["path"].startswith("weights/")]
rows += [(p, b, w) for p, b, w in extra]
def amounts(have, want):
    gb = ["%.2f GB" % (n / 1e9) for n in (have, want)]
    # Exact bytes for small files, and when both round to the same number of GB.
    return gb if want >= 1e8 and gb[0] != gb[1] else ["{:,} bytes".format(n) for n in (have, want)]
missing = bad = 0
for rel, size, where in rows:
    path = os.path.join(models, rel)
    ok = os.path.isfile(path)
    note = ""
    if not ok:
        if os.path.isfile(path + ".part"):
            note = "download in progress (.part file)"
        else:
            note = gated.get(rel) or where or public.get(rel, "")
        if rel == "h3/minimax_h3_ref2va_pruned_bf16.safetensors" and os.path.isfile(os.path.join(models, "h3/minimax_h3_ref2va_pruned_int8_convrot.safetensors")):
            ok, note = True, "not needed: the quantized profile uses the int8 file (bf16 profile only)"
        if rel == "h3/qwen3vl_32b_minimax_h3_bf16.safetensors" and os.path.isfile(os.path.join(models, "h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")):
            ok, note = True, "not needed: the quantized profile uses the nvfp4 file (bf16 profile only)"
    elif size and os.path.getsize(path) != size:
        # Cut short, or another version. The real path matters when the file in h3/ is a link.
        have = os.path.getsize(path)
        bad += 1
        print("  %s  %s: %s, expected %s" % ("INCOMPLETE" if have < size else "WRONG SIZE", rel, *amounts(have, size)))
        print("           Still downloading? Let it finish. If not, delete it and download it again: %s" % os.path.realpath(path))
        print("           From: %s" % (gated.get(rel) or where or public.get(rel) or "upstream's weights/ folder"))
        continue
    if not ok:
        missing += 1
        print("  MISSING  %-62s %6.1f GB  %s" % (rel, size / 1e9, note))
    else:
        print("  ok       %-62s %6.1f GB  %s" % (rel, size / 1e9, note))
print("")
if missing or bad:
    print("%d file(s) missing, %d incomplete or the wrong size." % (missing, bad))
else:
    print("All model files are in place and have the expected size.")
PY

say "Done. Worker home: $HOME_DIR"
if [ "$HOME_DIR" != "$(cd "$HOME/casual_exo2ego" 2>/dev/null && pwd || echo)" ]; then
    echo "   This is not the default home. Start ComfyUI with EXO2EGO_HOME=$HOME_DIR so the nodes find it."
fi
