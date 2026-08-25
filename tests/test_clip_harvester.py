import importlib.util
from pathlib import Path
import shutil
import tempfile
import uuid

import pytest


MODULE_PATH = Path(__file__).parents[1] / "lora_dataset" / "clip_harvester.py"
SPEC = importlib.util.spec_from_file_location("clip_harvester_core", MODULE_PATH)
clip_harvester = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(clip_harvester)


@pytest.fixture
def workdir():
    path = Path(__file__).parent / f"clip-harvester-test-{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def test_segment_count_drops_partial_tail_by_default():
    assert clip_harvester.segment_count(12.2, 5.0) == 2
    assert clip_harvester.segment_count(12.2, 5.0, True) == 3


def test_segment_count_does_not_create_phantom_exact_tail():
    assert clip_harvester.segment_count(10.0, 5.0, True) == 2


def test_segment_range_caps_the_last_clip():
    start, duration = clip_harvester.segment_range(2, 12.2, 5.0)
    assert start == 10.0
    assert duration == pytest.approx(2.2)


def test_safe_stem_removes_path_punctuation():
    assert clip_harvester.safe_stem("A Movie: Part 2") == "A_Movie_Part_2"


def test_preview_cache_key_changes_when_source_changes():
    with tempfile.NamedTemporaryFile(suffix=".mp4", dir=Path(__file__).parent, delete=False) as handle:
        source = Path(handle.name)
        handle.write(b"one")
    try:
        first = clip_harvester.preview_cache_key(source)
        source.write_bytes(b"different payload")
        assert clip_harvester.preview_cache_key(source) != first
    finally:
        source.unlink(missing_ok=True)


def test_sprite_sampling_starts_at_first_frame_of_first_chunk(workdir, monkeypatch):
    source = workdir / "movie.mp4"
    source.write_bytes(b"video")
    output = workdir / "sprite.jpg"
    captured = {}

    monkeypatch.setattr(clip_harvester, "resolve_binary", lambda *_: "ffmpeg")

    def fake_run(command, _label):
        captured["command"] = command
        Path(command[-1]).write_bytes(b"jpeg")
        return b""

    monkeypatch.setattr(clip_harvester, "_run", fake_run)
    clip_harvester.generate_sprite(source, output, 5.0, first_index=3, count=2)

    command = captured["command"]
    assert command[command.index("-ss") + 1] == "15.000000"
