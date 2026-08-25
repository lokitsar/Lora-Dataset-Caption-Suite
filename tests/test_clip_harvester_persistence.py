import asyncio
import importlib.util
import json
import shutil
import sys
import types
import uuid
from pathlib import Path

import pytest


PACKAGE_ROOT = Path(__file__).parents[1]


class DummyRoutes:
    def get(self, _path):
        return lambda function: function

    def post(self, _path):
        return lambda function: function


@pytest.fixture
def workdir():
    path = PACKAGE_ROOT / "tests" / f"selection-test-{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def load_nodes(workdir, monkeypatch):
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_temp_directory = lambda: str(workdir / "temp")
    folder_paths.get_user_directory = lambda: str(workdir / "user")
    folder_paths.get_output_directory = lambda: str(workdir / "output")
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)

    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(routes=DummyRoutes())
    )
    monkeypatch.setitem(sys.modules, "server", server)

    package_name = "clip_harvester_selection_test_package"
    package = types.ModuleType(package_name)
    package.__path__ = [str(PACKAGE_ROOT)]
    monkeypatch.setitem(sys.modules, package_name, package)
    spec = importlib.util.spec_from_file_location(
        f"{package_name}.nodes", PACKAGE_ROOT / "clip_harvester_nodes.py"
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def make_record(source):
    return {
        "created": 1,
        "source": source,
        "metadata": {"duration": 50.0},
        "clip_duration": 5.0,
        "include_tail": False,
        "segment_count": 10,
    }


def test_selection_round_trip_keeps_audio_and_marks(workdir, monkeypatch):
    nodes = load_nodes(workdir, monkeypatch)
    source = workdir / "Movie Name.mkv"
    source.write_bytes(b"source")
    record = make_record(source)
    nodes.SELECTION_ROOT = workdir / "selections"

    payload, path = nodes._write_selection(record, {
        "kept": [1, 3, 3, 99],
        "rejected": [2, 3],
        "page": 4,
        "keep_audio": True,
        "output_directory": str(workdir / "clips"),
    })

    assert path.is_file()
    assert payload["kept"] == [1, 3]
    assert payload["rejected"] == [2]
    restored = nodes._saved_selection(record)
    assert restored["kept"] == [1, 3]
    assert restored["rejected"] == [2]
    assert restored["keep_audio"] is True
    assert restored["output_directory"] == str(workdir / "clips")


def test_recover_selection_from_export_filenames(workdir, monkeypatch):
    nodes = load_nodes(workdir, monkeypatch)
    source = workdir / "Movie Name.mkv"
    source.write_bytes(b"source")
    record = make_record(source)
    session_id = "session"
    nodes._SESSIONS[session_id] = record
    exports = workdir / "clips"
    exports.mkdir()
    (exports / "Movie_Name__0001_t0000005000.mp4").write_bytes(b"clip")
    (exports / "Movie_Name__0002_t0000020000_2.mp4").write_bytes(b"clip")
    (exports / "unrelated.mp4").write_bytes(b"clip")

    class Request:
        match_info = {"session_id": session_id}

        async def json(self):
            return {"output_directory": str(exports)}

    response = asyncio.run(nodes.recover_exported_selection(Request()))
    payload = json.loads(response.text)
    assert payload["matched"] == 2
    assert payload["kept"] == [1, 4]
