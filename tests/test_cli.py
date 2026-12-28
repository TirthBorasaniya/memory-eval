"""The commands that CI and people use."""

import json
from pathlib import Path
from typing import Any

import pytest

from memory_eval import cli, local, results
from memory_eval.cli import main
from memory_eval.model import Prompt, Recorded, Reply
from memory_eval.report import growth_table, tables
from memory_eval.runs import SMALL, run, texts_to_embed
from tests.scripted import Scripted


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
    assert capsys.readouterr().out == "PASS  1044 answers of 6 memories, the same as the accepted run\n"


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


def test_recording_again_says_what_got_worse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Model(Scripted):
        """Takes the place of the local model. Cannot find anything to forget if it is ``careless``."""

        careless = False

        def __init__(self, *_: Any) -> None:
            super().__init__(SMALL.world())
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
    made_with = results.read(tmp_path / "results" / "small.json")["made_with"]
    assert made_with["commit"] == "abc123"
    assert made_with["models"]["reader"] == local.READER
    assert made_with["replies"]["recorded before"] == 0 < made_with["replies"]["used"]


def test_puts_every_table_between_its_markers(
    recorded: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    small = {"made_with": {"commit": "a" * 40}, **results.read(Path(recorded[1]))}
    row = {
        "memory": "keyword",
        "tokens per user": 8123,
        "budget": 2000,
        "questions": [3, 4],
        "situations": [1, 2],
    }
    results.write(tmp_path / "results" / "small.json", small)
    growth = {"made_with": {"commit": "b" * 40}, "rows": [row]}
    results.write(tmp_path / "results" / "growth.json", growth)
    monkeypatch.chdir(tmp_path)
    assert growth_table(growth).splitlines()[::2] == [
        "| Memory | Tokens of history | Budget | Enough for a question | Enough in a situation |",
        "| keyword | 8,123 | 2,000 | 3 of 4 | 1 of 2 |",
    ]
    source = "From [results/{0}](results/{0}), made at commit `{1}`.\n\n{2}"
    blocks = {
        "small run": source.format("small.json", "a" * 7, tables(small)),
        "growing history": source.format("growth.json", "b" * 7, growth_table(growth)),
    }

    def page(content: dict[str, str]) -> str:
        marked = (
            f"<!-- {title}: written by memory-eval table -->\n\n{text}\n\n<!-- end of {title} -->\n"
            for title, text in content.items()
        )
        return "before\n" + "between\n".join(marked) + "after\n"

    readme = tmp_path / "README.md"
    readme.write_text(page(dict.fromkeys(blocks, "old")))
    for _ in range(2):
        assert main(["table", "--into", str(readme)]) == 0
        assert readme.read_text() == page(blocks)
    assert main(["table"]) == 0
    assert blocks["growing history"] in capsys.readouterr().out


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
