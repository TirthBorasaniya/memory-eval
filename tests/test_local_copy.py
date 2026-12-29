"""The copy of the models to the node, with small files and even smaller parts."""

import importlib.util
from pathlib import Path
from threading import Event
from types import ModuleType

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "cluster" / "local_copy.py"
WEIGHTS = bytes(range(256)) * 40


@pytest.fixture
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("local_copy", SCRIPT)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def folders(tmp_path: Path) -> tuple[Path, Path]:
    """Two models as the downloads leave them, with links to the files, and a place for the copies."""
    model = tmp_path / "models" / "c653bba"
    (model / "more").mkdir(parents=True)
    (tmp_path / "blob").write_bytes(WEIGHTS)
    (model / "model-00001.safetensors").symlink_to(tmp_path / "blob")
    (model / "more" / "config.json").write_text("{}")
    (model / "empty.txt").touch()
    (tmp_path / "node").mkdir()
    return model, tmp_path / "node"


def test_copies_every_file_in_parts_and_says_how_far_it_is(
    script: ModuleType,
    folders: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model, node = folders
    monkeypatch.setattr(script, "PART", 1000)
    monkeypatch.setattr(script, "_obstacle", lambda *_: "")
    assert script.main([str(node), str(model), str(model)]) == 0
    printed = capsys.readouterr()
    # Both have the same name here, and stay apart.
    copies = [Path(line) for line in printed.out.splitlines()]
    assert copies == [node / "0-c653bba", node / "1-c653bba"]
    for copy in copies:
        assert (copy / "model-00001.safetensors").read_bytes() == WEIGHTS
        assert not (copy / "model-00001.safetensors").is_symlink()
        assert (copy / "more" / "config.json").read_text() == "{}"
        assert (copy / "empty.txt").read_bytes() == b""
    assert "copied 0.0 of 0.0 GB" in printed.err


def test_leaves_the_models_where_they_are_if_a_copy_would_not_help(
    script: ModuleType,
    folders: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model, node = folders
    assert script.main([str(node), str(model)]) == 0
    printed = capsys.readouterr()
    assert printed.out == f"{model}\n"
    assert "is on the same disk" in printed.err
    # On another disk, there has to be room for them.
    monkeypatch.setattr(script, "SPARE", 10**18)
    elsewhere = script._obstacle(node, [], 5)
    assert "GB free, and 1000000000 are needed" in elsewhere
    assert list(node.iterdir()) == []


def test_notices_a_disk_that_does_not_answer(
    script: ModuleType, folders: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    model, node = folders
    answers = Event()
    monkeypatch.setattr(script, "_copy_part", lambda *_: answers.wait() and 0)
    monkeypatch.setattr(script, "EVERY", 0.01)
    monkeypatch.setattr(script, "PATIENCE", 0.05)
    file = model / "model-00001.safetensors"
    assert not script._copy([(file, node / file.name, len(WEIGHTS))])
    answers.set()


def test_stops_at_the_first_error(
    script: ModuleType, folders: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    model, node = folders
    file = model / "model-00001.safetensors"
    monkeypatch.setattr(script, "READERS", 1)
    # The first part belongs to a file that is shorter than expected.
    monkeypatch.setattr(script, "PART", 20_000)
    with pytest.raises(OSError, match="ended before 20000 bytes"):
        script._copy(
            [(file, node / "a", 20_000), *((file, node / f"b{n}", len(WEIGHTS)) for n in range(500))]
        )
    assert (node / "b499").read_bytes() == bytes(len(WEIGHTS))
