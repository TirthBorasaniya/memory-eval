"""The commands that CI and people use."""

import json
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import pytest

from memory_eval import cli, failures, judge, label, local, results
from memory_eval.cli import main
from memory_eval.memories import Name
from memory_eval.model import Prompt, Recorded, Reply
from memory_eval.report import TABLES
from memory_eval.runs import SMALL, run, texts_to_embed
from tests.scripted import Scripted
from tests.test_public import write_data


@pytest.fixture(scope="module")
def recorded(tmp_path_factory: pytest.TempPathFactory) -> list[str]:
    """Record a run with a scripted model, and return the options that name its files."""
    folder = tmp_path_factory.mktemp("recorded")
    source = Scripted(SMALL.world())
    source.identity = local.adapter(SMALL.dimensions) | {"reader sha256": "0"}
    model = Recorded(folder / "recordings", source)
    content = run(SMALL, model)
    model.tidy()
    results.write(folder / "results" / "small.json", content)
    return ["--results", str(folder / "results" / "small.json"), "--recordings", str(folder / "recordings")]


def test_the_gate_passes_for_the_code_that_made_the_recording(
    recorded: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["gate", *recorded]) == 0
    assert capsys.readouterr().out == "PASS  1800 answers of 6 memories, the same as the accepted run\n"


def test_the_gate_leaves_out_what_it_cannot_replay(
    recorded: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    content = results.read(Path(recorded[1]))
    content["memories"]["mem0"] = content["memories"]["vector"]
    results.write(tmp_path / "seven.json", content)
    assert main(["gate", "--results", str(tmp_path / "seven.json"), *recorded[2:]]) == 0
    assert "1800 answers of 6 memories, the same as" in capsys.readouterr().out
    del content["memories"]["keyword"]
    results.write(tmp_path / "six.json", content)
    assert main(["gate", "--results", str(tmp_path / "six.json"), *recorded[2:]]) == 1
    assert "FAIL  keyword: not in the accepted run" in capsys.readouterr().out


def test_the_gate_fails_if_a_reply_is_missing(
    recorded: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for file in Path(recorded[3]).iterdir():
        lines = file.read_text().splitlines(keepends=True)
        (tmp_path / file.name).write_text("".join(lines[1:] if file.name == "replies.jsonl" else lines))
    assert main(["gate", *recorded[:2], "--recordings", str(tmp_path)]) == 1
    assert "not recorded, so record again" in capsys.readouterr().out


@pytest.mark.parametrize("change", ["TASK", "CHAT", "READER"])
def test_the_gate_fails_if_the_models_are_asked_in_another_way(
    change: str, recorded: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(local, change, "something else")
    assert main(["gate", *recorded]) == 1
    assert "in another way than in the recording" in capsys.readouterr().out


def test_the_gate_fails_if_the_settings_changed(
    recorded: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    content = json.loads(Path(recorded[1]).read_text())
    content["settings"]["budget"] += 1
    (tmp_path / "other.json").write_text(json.dumps(content))
    assert main(["gate", "--results", str(tmp_path / "other.json"), *recorded[2:]]) == 1
    assert "settings have changed" in capsys.readouterr().out


def test_the_gate_fails_without_an_accepted_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["gate", "--results", str(tmp_path / "missing.json")]) == 1
    assert "missing.json" in capsys.readouterr().err


@pytest.mark.usefixtures("word_lists")
# Mem0 catches exceptions and goes on with less, so a warning of its packages must not become one.
@pytest.mark.filterwarnings("default")
def test_recording_again_says_what_got_worse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Without importing it, because Mem0 decides about its telemetry when it is imported.
    if find_spec("mem0") is None:
        pytest.skip("the extra mem0 is not installed")
    settings = replace(SMALL, users=2)
    monkeypatch.setattr(cli, "SMALL", settings)

    class Model(Scripted):
        """Takes the place of the local model. Cannot find anything to forget if it is ``careless``."""

        careless = False

        def __init__(self, *_: Any) -> None:
            super().__init__(settings.world())
            self.identity = local.adapter(SMALL.dimensions)

        def release_embedder(self) -> None:
            pass

        def generate(self, prompt: Prompt, limit: int) -> Reply:
            careless = self.careless and "This person wrote" in prompt.rest
            return Reply("NOT STATED", 1, 1) if careless else super().generate(prompt, limit)

    monkeypatch.setattr(cli, "Local", Model)
    monkeypatch.setattr(results, "origin", lambda _: {"commit": "abc123"})
    for careless in (False, True):
        Model.careless = careless
        options = ["--results", str(tmp_path / "results" / "small.json"), "--models", str(tmp_path)]
        assert main(["record", *options, "--recordings", str(tmp_path / f"recording-{careless}")]) == 0
        printed = capsys.readouterr().out
        assert ("WORSE  keyword: u01/" in printed) is careless
        assert ("is still in a file" in printed) is careless
        assert printed.count("| mem0 |") == len(TABLES) + 1
    assert (tmp_path / "recording-True" / "mem0" / "replies.jsonl").exists()
    content = results.read(tmp_path / "results" / "small.json")
    assert list(content["memories"]) == list(Name)
    made_with = content["made_with"]
    assert made_with["commit"] == "abc123"
    assert made_with["models"]["reader"] == local.READER
    for replies in (made_with["replies"], made_with["replies"]["mem0"]):
        assert replies["recorded before"] == 0 < replies["used"]


def test_the_page_for_labels_shows_the_open_answers_of_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    longmemeval, locomo = write_data(tmp_path)
    answers = [
        {"question": f"locomo-0/{place}", "text": text} for place, text in ((0, "in May"), (3, "Rome"))
    ]
    data = {file.name: results.checksum(file) for file in (longmemeval, locomo)}
    lines = [{"made_with": {"data": data}}, {"unit": "locomo/h/vector", "runs": {"1": {"answers": answers}}}]
    output = tmp_path / "output.jsonl"
    output.write_text("".join(f"{json.dumps(line)}\n" for line in lines))
    shown: list[Any] = []

    def serve(drawn: Any, file: Path, port: int, ready: Any) -> None:
        shown.extend((drawn, file, port))
        ready("http://here/")

    monkeypatch.setattr(judge, "draw", lambda cases: [case.reply for case in cases.values()])
    monkeypatch.setattr(label, "serve", serve)
    monkeypatch.setattr("webbrowser.open", shown.append)
    command = ["label", str(output), "--longmemeval", str(longmemeval), "--locomo", str(locomo)]
    assert main([*command, "--labels", "l.jsonl", "--port", "1"]) == 0
    assert shown == [["in May"], Path("l.jsonl"), 1, "http://here/"]
    assert "Label at http://here/. Every label is saved in l.jsonl" in capsys.readouterr().out
    assert main([*command, "--quiet"]) == 0
    assert shown[4:] == [["in May"], cli.LABELS, 8765]
    # Other files could have other answers.
    locomo.write_text("[]")
    assert main(command) == 1
    assert "locomo10.json is not the file that the run has used" in capsys.readouterr().err


def test_collects_the_failures_of_both_runs_and_names_their_commits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    longmemeval, _ = write_data(tmp_path)
    data = {longmemeval.name: results.checksum(longmemeval)}
    output, accepted = tmp_path / "output.jsonl", tmp_path / "small.json"
    output.write_text(json.dumps({"made_with": {"commit": "b" * 40, "data": data}}) + "\n")
    results.write(accepted, {"made_with": {"commit": "a" * 40}})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(results, "origin", lambda _: {"commit": "c" * 40})
    monkeypatch.setattr(results, "verify", lambda *_: None)
    monkeypatch.setattr(cli, "Local", lambda *_: Scripted(SMALL.world()))
    monkeypatch.setattr(failures, "small", lambda *_: "small")
    monkeypatch.setattr(failures, "large", lambda *_: iter(["large"]))
    monkeypatch.setattr(
        failures, "collect", lambda groups: {"groups": list(groups), "users": [{"cases": [1, 2]}]}
    )
    command = ["failures", str(output), "--longmemeval", str(longmemeval), "--results", str(accepted)]
    assert main([*command, "--models", str(tmp_path)]) == 0
    assert capsys.readouterr().out == "2 cases are in docs/failures.json\n"
    content = results.read(tmp_path / "docs" / "failures.json")
    assert content["made_with"] == {"small": "a" * 40, "large": "b" * 40, "counted at": "c" * 40}
    assert content["groups"] == ["small", "large"]
    # Other conversations would give other histories.
    longmemeval.write_text("[]")
    assert main([*command, "--models", str(tmp_path)]) == 1
    assert "is not the file that the run has used" in capsys.readouterr().err


def test_puts_every_table_between_its_markers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    first, second = Path("results/a.json"), Path("results/b.json")
    monkeypatch.chdir(tmp_path)
    for path, made_with in (
        (first, {"commit": "a" * 40}),
        (second, {"commit": "b" * 40, "counted at": "c" * 40}),
    ):
        results.write(path, {"made_with": made_with, "name": path.stem})
    blocks = {
        "one": ((first,), lambda content: f"table of {content['name']}"),
        "both": ((first, second), lambda one, two: f"table of {one['name']} and {two['name']}"),
    }
    monkeypatch.setattr(cli, "BLOCKS", blocks)
    texts = {
        "one": "From [results/a.json](results/a.json), made at commit `aaaaaaa`.\n\ntable of a",
        "both": "From [results/a.json](results/a.json), made at commit `aaaaaaa`, and"
        " [results/b.json](results/b.json), made at commit `bbbbbbb` and counted at `ccccccc`.\n\n"
        "table of a and b",
    }

    def page(content: dict[str, str]) -> str:
        marked = (
            f"<!-- {title}: written by memory-eval table -->\n\n{text}\n\n<!-- end of {title} -->\n"
            for title, text in content.items()
        )
        return "before\n" + "between\n".join(marked) + "after\n"

    # The second file has only one of the tables.
    whole, part = tmp_path / "RESULTS.md", tmp_path / "README.md"
    whole.write_text(page(dict.fromkeys(texts, "old")))
    part.write_text(page({"both": "old"}))
    for _ in range(2):
        assert main(["table", "--into", str(whole), str(part)]) == 0
        assert whole.read_text() == page(texts)
        assert part.read_text() == page({"both": texts["both"]})
    assert main(["table"]) == 0
    assert texts["both"] in capsys.readouterr().out


def test_everything_that_a_vector_search_needs_is_embedded_beforehand(tmp_path: Path) -> None:
    class OnlyBefore(Scripted):
        done = False

        def embed(self, texts: Any, query: bool) -> Any:
            assert not self.done
            return super().embed(texts, query)

    source = OnlyBefore(SMALL.world())
    model = Recorded(tmp_path, source)
    stored, searched = texts_to_embed(SMALL.world())
    model.embed(stored, query=False)
    model.embed(searched, query=True)
    source.done = True
    run(SMALL, model)
