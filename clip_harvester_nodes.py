import asyncio
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

from aiohttp import web
import folder_paths
from server import PromptServer

from .lora_dataset.clip_harvester import (
    ENCODER_PRESETS,
    VIDEO_EXTENSIONS,
    export_clip,
    generate_browser_clip,
    generate_sprite,
    probe_video,
    preview_cache_key,
    safe_stem,
    segment_count,
    segment_range,
    validate_output_directory,
    validate_source,
)


PAGE_SIZE = 120
SPRITE_COLUMNS = 10
SESSION_ROOT = Path(tempfile.gettempdir()) / "comfyui-clip-harvester"
# Browser proxies can be large, so keep them with ComfyUI's configured temp data
# instead of silently consuming the Windows system drive.
PREVIEW_ROOT = Path(folder_paths.get_temp_directory()) / "clip-harvester-previews"
SELECTION_ROOT = Path(folder_paths.get_user_directory()) / "clip-harvester-selections"
_SESSIONS = {}
_JOBS = {}
_TASKS = set()
_LOCK = threading.RLock()


def _json_error(error, status=400):
    return web.json_response({"ok": False, "error": str(error)}, status=status)


def _selection_path(record):
    duration_ms = round(record["clip_duration"] * 1000)
    tail = "tail" if record["include_tail"] else "full"
    name = f"{preview_cache_key(record['source'])}-d{duration_ms:07d}-{tail}.json"
    return SELECTION_ROOT / name


def _selection_indices(values, maximum):
    if not isinstance(values, list):
        raise ValueError("Saved clip indexes must be a list.")
    indexes = set()
    for value in values:
        index = int(value)
        if 0 <= index < maximum:
            indexes.add(index)
    return sorted(indexes)


def _saved_selection(record):
    path = _selection_path(record)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
        return None
    if payload.get("source_path") != str(record["source"]):
        return None
    try:
        maximum = record["segment_count"]
        kept = _selection_indices(payload.get("kept", []), maximum)
        rejected = _selection_indices(payload.get("rejected", []), maximum)
        rejected = [index for index in rejected if index not in set(kept)]
        return {
            "kept": kept,
            "rejected": rejected,
            "page": min(max(0, int(payload.get("page", 0))), max(0, (maximum - 1) // PAGE_SIZE)),
            "keep_audio": bool(payload.get("keep_audio", False)),
            "output_directory": str(payload.get("output_directory", "")),
            "saved_at": str(payload.get("saved_at", "")),
        }
    except (TypeError, ValueError):
        return None


def _write_selection(record, body):
    maximum = record["segment_count"]
    kept = _selection_indices(body.get("kept", []), maximum)
    rejected = _selection_indices(body.get("rejected", []), maximum)
    rejected = [index for index in rejected if index not in set(kept)]
    payload = {
        "schema_version": 1,
        "source_path": str(record["source"]),
        "source_name": record["source"].name,
        "clip_duration": record["clip_duration"],
        "include_partial_tail": record["include_tail"],
        "segment_count": maximum,
        "kept": kept,
        "rejected": rejected,
        "page": min(max(0, int(body.get("page", 0))), max(0, (maximum - 1) // PAGE_SIZE)),
        "keep_audio": bool(body.get("keep_audio", False)),
        "output_directory": str(body.get("output_directory", "")),
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    path = _selection_path(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp.json")
    try:
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return payload, path


def _session(session_id):
    with _LOCK:
        record = _SESSIONS.get(str(session_id))
    if not record:
        raise ValueError("This clip-harvester session expired. Load the video again.")
    return record


def _prune_sessions():
    cutoff = time.time() - 12 * 60 * 60
    with _LOCK:
        expired = [key for key, value in _SESSIONS.items() if value["created"] < cutoff]
        for key in expired:
            _SESSIONS.pop(key, None)
    for key in expired:
        shutil.rmtree(SESSION_ROOT / key, ignore_errors=True)
    if PREVIEW_ROOT.is_dir():
        preview_cutoff = time.time() - 7 * 24 * 60 * 60
        for entry in PREVIEW_ROOT.iterdir():
            if entry.stat().st_mtime >= preview_cutoff:
                continue
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            elif entry.suffix.casefold() == ".mp4":
                entry.unlink(missing_ok=True)


def _pick_path(kind, initial_path=""):
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    initial = Path(str(initial_path or "").strip().strip('"')).expanduser()
    initial_directory = str(initial if initial.is_dir() else initial.parent) if initial.exists() else ""
    try:
        if kind == "folder":
            return filedialog.askdirectory(parent=root, initialdir=initial_directory, mustexist=False)
        patterns = " ".join(f"*{extension}" for extension in sorted(VIDEO_EXTENSIONS))
        return filedialog.askopenfilename(
            parent=root,
            initialdir=initial_directory,
            filetypes=[("Video files", patterns), ("All files", "*.*")],
        )
    finally:
        root.destroy()


routes = PromptServer.instance.routes


@routes.post("/clip_harvester/pick")
async def pick_path(request):
    try:
        body = await request.json()
        kind = str(body.get("kind", "video"))
        if kind not in {"video", "folder"}:
            raise ValueError("Picker kind must be video or folder.")
        path = await asyncio.to_thread(_pick_path, kind, body.get("initial_path", ""))
        return web.json_response({"ok": True, "path": path or "", "cancelled": not bool(path)})
    except Exception as error:
        return _json_error(error)


@routes.post("/clip_harvester/open")
async def open_video(request):
    try:
        body = await request.json()
        source = validate_source(body.get("source_path"))
        clip_duration = min(600.0, max(0.25, float(body.get("clip_duration", 5.0))))
        include_tail = bool(body.get("include_partial_tail", False))
        metadata = await asyncio.to_thread(probe_video, source)
        count = segment_count(metadata["duration"], clip_duration, include_tail)
        if count < 1:
            raise ValueError("The video is shorter than the selected clip duration. Enable partial tail or use a shorter duration.")
        _prune_sessions()
        session_id = uuid.uuid4().hex
        record = {
            "created": time.time(),
            "source": source,
            "metadata": metadata,
            "clip_duration": clip_duration,
            "include_tail": include_tail,
            "segment_count": count,
        }
        with _LOCK:
            _SESSIONS[session_id] = record
        saved_selection = _saved_selection(record)
        return web.json_response({
            "ok": True,
            "session_id": session_id,
            "metadata": metadata,
            "clip_duration": clip_duration,
            "segment_count": count,
            "page_size": PAGE_SIZE,
            "sprite_columns": SPRITE_COLUMNS,
            "saved_selection": saved_selection,
        })
    except Exception as error:
        return _json_error(error)


@routes.post("/clip_harvester/selection/{session_id}")
async def save_selection(request):
    try:
        record = _session(request.match_info["session_id"])
        body = await request.json()
        payload, path = await asyncio.to_thread(_write_selection, record, body)
        return web.json_response({
            "ok": True,
            "selection": payload,
            "path": str(path),
        })
    except Exception as error:
        return _json_error(error)


@routes.post("/clip_harvester/recover/{session_id}")
async def recover_exported_selection(request):
    try:
        record = _session(request.match_info["session_id"])
        body = await request.json()
        output = Path(str(body.get("output_directory", "")).strip().strip('"')).expanduser().resolve(strict=False)
        if not output.is_dir():
            raise ValueError("Choose the folder containing the previously exported clips.")
        stem = re.escape(safe_stem(record["source"].stem))
        pattern = re.compile(rf"^{stem}__\d+_t(\d+)(?:_\d+)?\.mp4$", re.IGNORECASE)
        recovered = set()
        for path in output.iterdir():
            if not path.is_file():
                continue
            match = pattern.match(path.name)
            if not match:
                continue
            start = int(match.group(1)) / 1000
            index = round(start / record["clip_duration"])
            expected = index * record["clip_duration"]
            if 0 <= index < record["segment_count"] and abs(start - expected) <= 0.02:
                recovered.add(index)
        return web.json_response({
            "ok": True,
            "kept": sorted(recovered),
            "matched": len(recovered),
        })
    except Exception as error:
        return _json_error(error)


@routes.get("/clip_harvester/preview/{session_id}/{index}")
async def preview_clip(request):
    try:
        session_id = request.match_info["session_id"]
        record = _session(session_id)
        index = int(request.match_info["index"])
        if index < 0 or index >= record["segment_count"]:
            raise ValueError("Clip number is outside this video.")
        start, duration = segment_range(
            index, record["metadata"]["duration"], record["clip_duration"]
        )
        cache_folder = PREVIEW_ROOT / preview_cache_key(record["source"])
        duration_ms = round(record["clip_duration"] * 1000)
        preview_path = cache_folder / f"d{duration_ms:07d}-clip-{index:06d}.mp4"
        if not preview_path.is_file():
            await asyncio.to_thread(
                generate_browser_clip,
                record["source"],
                preview_path,
                start,
                duration,
            )
        response = web.FileResponse(preview_path)
        response.content_type = "video/mp4"
        response.headers["Cache-Control"] = "private, max-age=604800"
        return response
    except Exception as error:
        return _json_error(error, 404)


@routes.get("/clip_harvester/sprite/{session_id}/{page}")
async def sprite(request):
    try:
        session_id = request.match_info["session_id"]
        record = _session(session_id)
        page = max(0, int(request.match_info["page"]))
        first_index = page * PAGE_SIZE
        remaining = record["segment_count"] - first_index
        if remaining <= 0:
            raise ValueError("Thumbnail page is outside this video.")
        count = min(PAGE_SIZE, remaining)
        sprite_path = SESSION_ROOT / session_id / f"page-{page:05d}.jpg"
        if not sprite_path.is_file():
            await asyncio.to_thread(
                generate_sprite,
                record["source"],
                sprite_path,
                record["clip_duration"],
                first_index,
                count,
                SPRITE_COLUMNS,
            )
        response = web.FileResponse(sprite_path)
        response.headers["Cache-Control"] = "private, max-age=43200"
        return response
    except Exception as error:
        return _json_error(error, 404)


def _set_job(job_id, **updates):
    with _LOCK:
        _JOBS[job_id].update(updates)


def _run_export_job(job_id, record, ranges, output_directory, settings):
    exported = []
    try:
        output = validate_output_directory(output_directory, record["source"])
        stem = safe_stem(record["source"].stem)
        for position, item in enumerate(ranges, 1):
            with _LOCK:
                if _JOBS[job_id]["cancelled"]:
                    _set_job(job_id, status="cancelled", message="Export cancelled between clips.")
                    return
            start = max(0.0, float(item["start"]))
            duration = min(float(item["duration"]), record["metadata"]["duration"] - start)
            if duration < 0.1:
                raise ValueError(f"Selection at {start:.3f}s is outside the video.")
            start_ms = round(start * 1000)
            base = output / f"{stem}__{position:04d}_t{start_ms:010d}.mp4"
            destination = base
            duplicate = 2
            while destination.exists():
                destination = base.with_name(f"{base.stem}_{duplicate}{base.suffix}")
                duplicate += 1
            _set_job(
                job_id,
                status="running",
                current=position,
                message=f"Encoding clip {position} of {len(ranges)} at {start:.2f}s",
            )
            export_clip(
                record["source"], destination, start, duration,
                crf=settings["crf"], preset=settings["preset"], keep_audio=settings["keep_audio"],
            )
            exported.append(str(destination))
            _set_job(job_id, exported=list(exported))
        manifest = output / "clip_harvester_source.json"
        payload = {
            "schema_version": 1,
            "source_video": str(record["source"]),
            "clip_duration": float(record["clip_duration"]),
            "keep_audio": bool(settings["keep_audio"]),
            "exported_clips": exported,
        }
        temporary = manifest.with_name(f".{manifest.stem}.{uuid.uuid4().hex}.tmp.json")
        try:
            temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(temporary, manifest)
        finally:
            temporary.unlink(missing_ok=True)
        _set_job(
            job_id,
            status="complete",
            current=len(ranges),
            exported=exported,
            message=f"Exported {len(exported)} clip(s) to {output}",
        )
    except Exception as error:
        _set_job(job_id, status="error", error=str(error), message=str(error), exported=exported)


@routes.post("/clip_harvester/export")
async def start_export(request):
    try:
        body = await request.json()
        record = _session(body.get("session_id"))
        raw_ranges = body.get("ranges") or []
        if not isinstance(raw_ranges, list) or not raw_ranges:
            raise ValueError("Mark at least one clip to export.")
        if len(raw_ranges) > 10000:
            raise ValueError("A single export is limited to 10,000 clips.")
        ranges = []
        for item in raw_ranges:
            if not isinstance(item, dict):
                raise ValueError("Invalid clip selection.")
            ranges.append({"start": float(item["start"]), "duration": float(item["duration"])})
        settings = {
            "crf": min(35, max(0, int(body.get("crf", 18)))),
            "preset": str(body.get("preset", "fast")),
            "keep_audio": bool(body.get("keep_audio", False)),
        }
        if settings["preset"] not in ENCODER_PRESETS:
            raise ValueError("Invalid FFmpeg encoder preset.")
        output = validate_output_directory(body.get("output_directory"), record["source"])
        job_id = uuid.uuid4().hex
        with _LOCK:
            _JOBS[job_id] = {
                "status": "queued",
                "current": 0,
                "total": len(ranges),
                "message": "Preparing export…",
                "exported": [],
                "error": "",
                "cancelled": False,
                "created": time.time(),
            }
        task = asyncio.create_task(asyncio.to_thread(
            _run_export_job, job_id, record, ranges, output, settings
        ))
        _TASKS.add(task)
        task.add_done_callback(_TASKS.discard)
        return web.json_response({"ok": True, "job_id": job_id})
    except Exception as error:
        return _json_error(error)


@routes.get("/clip_harvester/job/{job_id}")
async def export_status(request):
    with _LOCK:
        job = dict(_JOBS.get(request.match_info["job_id"]) or {})
    if not job:
        return _json_error("Export job not found.", 404)
    job.pop("cancelled", None)
    return web.json_response({"ok": True, **job})


@routes.post("/clip_harvester/job/{job_id}/cancel")
async def cancel_export(request):
    job_id = request.match_info["job_id"]
    with _LOCK:
        if job_id not in _JOBS:
            return _json_error("Export job not found.", 404)
        _JOBS[job_id]["cancelled"] = True
    return web.json_response({"ok": True})


class FixedDurationClipHarvester:
    @classmethod
    def INPUT_TYPES(cls):
        default_output = str(Path(folder_paths.get_output_directory()) / "clip_harvest")
        return {
            "required": {
                "source_video": ("STRING", {"default": ""}),
                "output_directory": ("STRING", {"default": default_output}),
                "clip_duration": ("FLOAT", {"default": 5.0, "min": 0.25, "max": 600.0, "step": 0.25}),
                "crf": ("INT", {"default": 18, "min": 0, "max": 35, "step": 1}),
                "encoder_preset": (sorted(ENCODER_PRESETS), {"default": "fast"}),
                "keep_audio": ("BOOLEAN", {"default": True}),
                "include_partial_tail": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("harvest_folder",)
    FUNCTION = "configured_folder"
    CATEGORY = "dataset/video"
    DESCRIPTION = "Opens a visual fixed-duration clip picker and exports exact re-encoded MP4 clips."

    def configured_folder(self, source_video, output_directory, clip_duration, crf, encoder_preset, keep_audio, include_partial_tail):
        return (str(Path(output_directory).expanduser().resolve(strict=False)),)


NODE_CLASS_MAPPINGS = {"FixedDurationClipHarvester": FixedDurationClipHarvester}
NODE_DISPLAY_NAME_MAPPINGS = {"FixedDurationClipHarvester": "Fixed-Duration Clip Harvester"}
