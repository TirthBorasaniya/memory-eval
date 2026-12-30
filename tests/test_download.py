"""The download of large files, from a server on this computer that has all the bad habits of real ones."""

import importlib.util
import sys
from collections import Counter
from collections.abc import Iterator
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock, Thread
from types import ModuleType
from typing import ClassVar

import pytest

pytest.importorskip("certifi")

SCRIPTS = Path(__file__).parents[1] / "scripts" / "cluster"
WEIGHTS = bytes(range(256)) * 40


class Handler(BaseHTTPRequestHandler):
    """Sends parts of the same file for every address. What is in the address says what goes wrong."""

    asked: ClassVar[Counter[str]] = Counter()
    lock = Lock()
    answers = Event()

    def do_GET(self) -> None:
        with self.lock:
            self.asked[self.path] += 1
            times = self.asked[self.path]
        start, end = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
        content = WEIGHTS[start : end + 1]
        if self.path == "/moved":
            self.send_response(302)
            self.send_header("Location", "/file")
            self.end_headers()
            return
        if self.path == "/silent":
            self.answers.wait()
        if (self.path == "/busy" and times < 3) or self.path in ("/gone", "/down"):
            self.send_response({"/busy": 429, "/gone": 404, "/down": 503}[self.path])
            self.end_headers()
            return
        self.send_response(200 if self.path == "/whole" else 206)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        # Half of what was announced, but only the first few times.
        self.wfile.write(content[: len(content) // 2] if self.path == "/breaks" and times < 6 else content)

    def log_message(self, *_: object) -> None:
        pass


class Server(ThreadingHTTPServer):
    # All readers connect at the same moment.
    request_queue_size = 128


@pytest.fixture(scope="module")
def server() -> Iterator[str]:
    with Server(("127.0.0.1", 0), Handler) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}"
        Handler.answers.set()
        server.shutdown()


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec
    assert spec.loader
    # Its classes look for their module.
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    module = load("download")
    for name, value in {"PART": 1000, "CHUNK": 300, "PAUSE": 0.001, "ATTEMPTS": 4}.items():
        monkeypatch.setattr(module, name, value)
    # A proxy would not find this computer.
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    return module


@pytest.mark.parametrize("habit", ["file", "moved", "busy", "breaks"])
def test_gets_a_file_in_parts_in_spite_of(
    habit: str, script: ModuleType, server: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    Handler.asked.clear()
    digest = sha256(WEIGHTS).hexdigest()
    files = [
        script.File(f"{server}/{habit}", tmp_path / "models" / name, len(WEIGHTS), digest) for name in "ab"
    ]
    script.download(files)
    for file in files:
        assert file.place.read_bytes() == WEIGHTS
    # Eleven parts for each file, and more requests if something went wrong.
    least = 2 * 11
    assert Handler.asked[f"/{habit}"] >= least + {"busy": 2, "breaks": 5}.get(habit, 0)
    assert "downloaded and checked 0.0 of 0.0 GB" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("habit", "problem"),
    [
        ("gone", "404"),
        ("down", "503"),
        ("whole", "cannot be read in parts"),
        ("file", "not the expected file"),
    ],
)
def test_gives_up_on(
    habit: str, problem: str, script: ModuleType, server: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Handler.asked.clear()
    monkeypatch.setattr(script, "READERS", 1)
    file = script.File(f"{server}/{habit}", tmp_path / "a", len(WEIGHTS), sha256(b"other").hexdigest())
    with pytest.raises((OSError, ValueError), match=problem):
        script.download([file])
    # It does not ask again for what is gone, and leaves the other parts alone after an error.
    assert Handler.asked[f"/{habit}"] <= {"gone": 2, "down": 5, "whole": 2, "file": 11}[habit]


def test_notices_that_nothing_arrives(
    script: ModuleType, server: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(script, "PATIENCE", 0.2)
    with pytest.raises(TimeoutError, match="nothing has arrived"):
        script.download([script.File(f"{server}/silent", tmp_path / "a", 5, "")])


@pytest.mark.parametrize(
    ("job", "models", "files", "weights"),
    # The number of files, and how many parts the weights have with how many times 100 MB.
    [
        ("run_memories.sh", ("reader", "embedder"), 64, (43, 386)),
        ("run_judge.sh", ("gpt-oss-120b", "gemma-4-31b"), 33, (17, 1277)),
    ],
)
def test_the_list_has_all_that_a_job_needs(
    job: str,
    models: tuple[str, str],
    files: int,
    weights: tuple[int, int],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fetch = load("fetch")
    groups = fetch.groups()
    assert all(model in (SCRIPTS / job).read_text() for model in models)
    wanted: list[tuple[str, Path, int, str]] = []
    asked = ModuleType("download")
    asked.File = lambda *parts: parts  # type: ignore[attr-defined]
    asked.download = wanted.extend  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "download", asked)
    fetch.fetch([*models, "longmemeval", "locomo"], tmp_path)
    places = {str(place.relative_to(tmp_path)): address for address, place, *_ in wanted}
    assert len(places) == len(wanted) == files
    assert {"longmemeval/longmemeval_s_cleaned.json", "locomo/locomo10.json"} < places.keys()
    for model in models:
        name, revision = groups[model]["name"].split("@")
        for file in ("tokenizer.json", "chat_template.jinja") if model != "embedder" else ("tokenizer.json",):
            assert places[f"{model}/{file}"] == f"https://huggingface.co/{name}/resolve/{revision}/{file}"
    # All parts of the large models, as their indexes name them, would be too long to repeat here.
    sizes = [size for _, place, size, _ in wanted if place.suffix == ".safetensors"]
    assert (len(sizes), sum(sizes) // 10**8) == weights
    assert all(len(checksum) == 64 for *_, checksum in wanted)
