"""Media helpers for the nodes: copying the clip, drawing the person overlay, decoding render videos.

torch, av and PIL are imported inside the functions that need them.
"""
import contextlib
import hashlib
import io
import os
import shutil
import tempfile
from pathlib import Path


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _trimmed_or_cropped(video):
    """True when the VIDEO is a trimmed or cropped view of its file, so the file bytes would be wrong."""
    try:
        start, duration = video.get_active_trim_window()
        if start or duration:
            return True
    except (AttributeError, NotImplementedError):
        pass
    try:
        if video.get_active_crop_rect() is not None:
            return True
    except (AttributeError, NotImplementedError):
        pass
    return False


def is_mp4_family(path_or_bytes):
    """True when the data starts with an ISO base media 'ftyp' box (MP4, MOV, M4V): the first box is
    size(4) + 'ftyp'. A suffix alone proves nothing."""
    try:
        if isinstance(path_or_bytes, (bytes, bytearray)):
            head = bytes(path_or_bytes[:12])
        else:
            with open(path_or_bytes, 'rb') as f:
                head = f.read(12)
    except OSError:
        return False
    return len(head) >= 8 and head[4:8] == b'ftyp'


def video_to_file(video, destination):
    """Write the VIDEO to destination. The original file bytes are copied only when the VIDEO is an untrimmed,
    uncropped MP4/MOV-family file (checked by its ftyp box); anything else is encoded with the VIDEO's save_to."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = None
    if not _trimmed_or_cropped(video):
        try:
            source = video.get_stream_source()
        except (AttributeError, NotImplementedError):
            source = None
    if isinstance(source, (str, os.PathLike)) and os.path.isfile(source) and is_mp4_family(source):
        shutil.copyfile(source, destination)
        return 'copied'
    if isinstance(source, io.BytesIO):
        data = source.getvalue()  # does not move the cursor
        if is_mp4_family(data):
            destination.write_bytes(data)
            return 'copied'
    from comfy_api.latest import Types  # lazy: only inside ComfyUI
    video.save_to(str(destination), format=Types.VideoContainer.MP4, codec=Types.VideoCodec.AUTO)
    return 'encoded'


@contextlib.contextmanager
def _publish_lock(folder):
    """Exclusive flock on <folder>/.lock (the file the worker uses); a no-op where fcntl does not exist."""
    try:
        import fcntl
    except ImportError:
        yield
        return
    with open(Path(folder) / '.lock', 'a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def materialize_clip(video, jobs_dir):
    """Store the VIDEO as <jobs>/<sha256[:16]>/clip.mp4 and return (job folder, full sha256).

    The staging file is unique per call, so two servers sharing the folder never write the same file. A clip.mp4
    that is already there is kept: the worker may have resized it in place (the demo's 1920 px limit) and a
    re-copy would throw away its detection and tracking. Publishing is atomic and never replaces an existing clip.
    """
    jobs_dir = Path(jobs_dir)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=str(jobs_dir), prefix='.incoming-', suffix='.mp4', delete=False)
    handle.close()
    staging = Path(handle.name)
    try:
        video_to_file(video, staging)
        digest = file_sha256(staging)
        folder = jobs_dir / digest[:16]
        folder.mkdir(parents=True, exist_ok=True)
        clip = folder / 'clip.mp4'
        with _publish_lock(folder):  # the worker's detect holds this same lock while it reads and resizes the clip
            if not clip.exists():
                try:
                    os.link(staging, clip)  # fails if clip.mp4 appeared meanwhile: keep that one
                except FileExistsError:
                    pass
                except OSError:  # no hard links on this filesystem; copy, never replace()
                    tmp = folder / f'.clip-{os.getpid()}-{staging.name}'
                    try:
                        shutil.copyfile(staging, tmp)
                        if not clip.exists():
                            os.rename(tmp, clip)
                    finally:
                        tmp.unlink(missing_ok=True)
    finally:
        staging.unlink(missing_ok=True)
    return folder, digest


def draw_people(image, people, tracking_hw=None, selected=None):
    """Draw each person's box and a large "Person N" label on a PIL image (returns a new RGB image).

    Box coordinates are in the tracking image's pixels (selection.json: tracking_image_hw); they are
    scaled when the image has another size.
    """
    from PIL import ImageDraw, ImageFont
    image = image.convert('RGB').copy()
    th, tw = tracking_hw if tracking_hw else (image.height, image.width)
    sx, sy = image.width / tw, image.height / th
    draw = ImageDraw.Draw(image)
    size = max(24, image.width // 22)
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:  # old Pillow: fixed-size bitmap font
        font = ImageFont.load_default()
    line = max(3, image.width // 250)
    palette = ['#ffd166', '#06d6a0', '#ef476f']
    for person in people:
        pid = int(person['track_id'])
        x1, y1, x2, y2 = person['seed_box_xyxy']
        box = (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
        color = palette[(pid - 1) % len(palette)]
        draw.rectangle(box, outline=color, width=line * (2 if pid == selected else 1))
        label = f'Person {pid}'
        xy = (max(0, box[0]), max(0, box[1] - size - 12))
        draw.rectangle(draw.textbbox(xy, label, font=font), fill='#111827')
        draw.text(xy, label, fill=color, font=font)
    return image


def pil_to_tensor(image):
    """PIL image -> ComfyUI IMAGE tensor [1, H, W, 3] float32 in 0..1."""
    import numpy as np
    import torch
    array = np.asarray(image.convert('RGB'), dtype=np.float32) / 255.0
    return torch.from_numpy(array)[None,]


def decode_video(path, max_frames=None):
    """Decode a video file to a ComfyUI IMAGE batch [N, H, W, 3] float32 in 0..1, using PyAV."""
    import av
    import numpy as np
    import torch
    frames = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format='rgb24'))
            if max_frames and len(frames) >= max_frames:
                break
    if not frames:
        raise RuntimeError(f'No frames could be decoded from {path}')
    return torch.from_numpy(np.stack(frames).astype(np.float32) / 255.0)
