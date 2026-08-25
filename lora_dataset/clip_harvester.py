import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path


VIDEO_EXTENSIONS = {
    ".avi", ".flv", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".webm"
}
ENCODER_PRESETS = {"ultrafast", "veryfast", "fast", "medium", "slow"}


def resolve_binary(name, configured=""):
    candidate = str(configured or "").strip() or shutil.which(name)
    if not candidate or not Path(candidate).is_file():
        raise RuntimeError(f"{name} was not found. Add it to PATH or configure its full path.")
    return str(Path(candidate).resolve(strict=False))


def validate_source(source_path):
    raw = str(source_path or "").strip().strip('"')
    if not raw:
        raise ValueError("Choose a source video first.")
    source = Path(raw).expanduser().resolve(strict=False)
    if not source.is_file():
        raise ValueError(f"Video does not exist: {source}")
    if source.suffix.casefold() not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video type: {source.suffix or '(none)'}")
    return source


def validate_output_directory(output_path, source_path=None):
    raw = str(output_path or "").strip().strip('"')
    if not raw:
        raise ValueError("Choose an export folder first.")
    output = Path(raw).expanduser().resolve(strict=False)
    if output.exists() and not output.is_dir():
        raise ValueError(f"Export path is not a folder: {output}")
    if source_path and output == Path(source_path).resolve(strict=False):
        raise ValueError("The export folder cannot be the source video.")
    output.mkdir(parents=True, exist_ok=True)
    return output


def _run(command, label):
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"{label} failed: {detail or f'exit code {result.returncode}'}")
    return result.stdout


def probe_video(source_path, ffprobe_path=""):
    source = validate_source(source_path)
    command = [
        resolve_binary("ffprobe", ffprobe_path), "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,codec_name:stream_tags=rotate:stream_side_data=rotation:format=duration",
        "-of", "json", str(source),
    ]
    payload = json.loads(_run(command, f"FFprobe inspection for {source.name}").decode("utf-8"))
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError(f"No video stream found in {source}")
    stream = streams[0]
    rotation = int((stream.get("tags") or {}).get("rotate") or 0)
    for side_data in stream.get("side_data_list") or []:
        if "rotation" in side_data:
            rotation = int(side_data.get("rotation") or 0)
            break
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    if abs(rotation) % 180 == 90:
        width, height = height, width
    numerator, _, denominator = str(stream.get("avg_frame_rate", "0/1")).partition("/")
    fps = float(numerator or 0) / max(float(denominator or 1), 1.0)
    duration = float((payload.get("format") or {}).get("duration") or 0.0)
    if duration <= 0:
        raise RuntimeError(f"Could not determine the duration of {source.name}")
    return {
        "name": source.name,
        "path": str(source),
        "duration": round(duration, 6),
        "width": width,
        "height": height,
        "fps": round(fps, 6),
        "codec": str(stream.get("codec_name") or "unknown"),
        "rotation": rotation,
    }


def preview_cache_key(source_path):
    source = validate_source(source_path)
    stat = source.stat()
    fingerprint = f"{source}|{stat.st_size}|{stat.st_mtime_ns}"
    return hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:24]


def generate_browser_clip(source_path, output_path, start, duration, ffmpeg_path=""):
    """Create one small exact H.264/AAC preview that Chromium can seek."""
    source = validate_source(source_path)
    output = Path(output_path).resolve(strict=False)
    if output.is_file() and output.stat().st_size > 0:
        return output
    start = max(0.0, float(start))
    duration = max(0.1, float(duration))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}.{uuid.uuid4().hex}.tmp.mp4")
    command = [
        resolve_binary("ffmpeg", ffmpeg_path), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start:.6f}", "-i", str(source), "-t", f"{duration:.6f}",
        "-map", "0:v:0", "-map", "0:a:0?", "-map_metadata", "-1", "-sn",
        "-vf", "scale=960:540:force_original_aspect_ratio=decrease:force_divisible_by=2",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "25", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ac", "2", "-b:a", "96k",
        "-movflags", "+faststart", str(temporary),
    ]
    try:
        _run(command, f"Browser clip preview at {start:.3f}s")
        if output.exists():
            temporary.unlink(missing_ok=True)
        else:
            os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output

def segment_count(video_duration, clip_duration, include_partial_tail=False):
    duration = max(0.0, float(video_duration))
    clip = max(0.1, float(clip_duration))
    complete = int(math.floor((duration + 1e-6) / clip))
    remainder = duration - complete * clip
    return complete + (1 if include_partial_tail and remainder > 0.05 else 0)


def segment_range(index, video_duration, clip_duration):
    start = max(0, int(index)) * max(0.1, float(clip_duration))
    available = max(0.0, float(video_duration) - start)
    return start, min(max(0.1, float(clip_duration)), available)


def generate_sprite(
    source_path,
    output_path,
    clip_duration,
    first_index,
    count,
    columns=10,
    thumbnail_width=160,
    thumbnail_height=90,
    ffmpeg_path="",
):
    source = validate_source(source_path)
    output = Path(output_path).resolve(strict=False)
    count = max(1, int(count))
    columns = max(1, int(columns))
    rows = int(math.ceil(count / columns))
    clip_duration = max(0.1, float(clip_duration))
    # Sprite sampling is anchored to the exact clip boundary. Starting halfway
    # into a chunk lets the fps filter advance to the next interval boundary,
    # which can make a card show the chunk's final frame instead of its first.
    start = max(0, int(first_index)) * clip_duration
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}.{uuid.uuid4().hex}.tmp.jpg")
    filters = (
        f"fps=1/{clip_duration:.9f},"
        f"scale={int(thumbnail_width)}:{int(thumbnail_height)}:force_original_aspect_ratio=decrease:flags=fast_bilinear,"
        f"pad={int(thumbnail_width)}:{int(thumbnail_height)}:(ow-iw)/2:(oh-ih)/2:color=black,"
        f"tile={columns}x{rows}:nb_frames={count}:padding=0:margin=0"
    )
    command = [
        resolve_binary("ffmpeg", ffmpeg_path), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start:.6f}", "-i", str(source), "-vf", filters,
        "-frames:v", "1", "-q:v", "4", str(temporary),
    ]
    try:
        _run(command, f"Thumbnail generation for {source.name}")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return {"path": str(output), "columns": columns, "rows": rows, "count": count}


def safe_stem(value):
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._")
    return cleaned[:80] or "clip"


def export_clip(
    source_path,
    output_path,
    start,
    duration,
    crf=18,
    preset="fast",
    keep_audio=False,
    ffmpeg_path="",
):
    source = validate_source(source_path)
    output = Path(output_path).resolve(strict=False)
    if output.suffix.casefold() != ".mp4":
        raise ValueError("Clip exports must use the .mp4 extension.")
    if output == source:
        raise ValueError("A clip export cannot overwrite its source video.")
    start = max(0.0, float(start))
    duration = max(0.1, float(duration))
    preset = str(preset)
    if preset not in ENCODER_PRESETS:
        raise ValueError(f"Unsupported encoder preset: {preset}")
    crf = min(35, max(0, int(crf)))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}.{uuid.uuid4().hex}.tmp.mp4")
    command = [
        resolve_binary("ffmpeg", ffmpeg_path), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start:.6f}", "-i", str(source), "-t", f"{duration:.6f}",
        "-map", "0:v:0",
    ]
    if keep_audio:
        command.extend(["-map", "0:a?"])
    command.extend([
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-avoid_negative_ts", "make_zero",
    ])
    if keep_audio:
        # Dataset clips do not benefit from surround audio, and AAC can preserve
        # six channels while dropping their layout metadata. Explicit stereo
        # avoids producing an ambiguous stream that a later FFmpeg pass rejects.
        command.extend(["-c:a", "aac", "-ac", "2", "-b:a", "160k"])
    else:
        command.append("-an")
    command.extend(["-movflags", "+faststart", str(temporary)])
    try:
        _run(command, f"Clip export at {start:.3f}s")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output
