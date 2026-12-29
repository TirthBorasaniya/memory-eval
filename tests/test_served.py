"""The connection to a served model, with a stand-in that speaks the web interface of vLLM."""

import json
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import numpy as np
import pytest

from memory_eval.local import TASK
from memory_eval.model import Prompt
from memory_eval.prompts import BRIEF
from memory_eval.served import Served
from tests import served


@pytest.fixture(scope="module")
def model() -> Iterator[Served]:
    # The path of a socket may have about 100 characters, which is less than the folder of a test has.
    with TemporaryDirectory(prefix="me-") as folder:
        servers = [served.Server(f"{folder}/{name}", served.Handler) for name in ("reader", "embedder")]
        for server in servers:
            Thread(target=server.serve_forever, daemon=True).start()
        yield Served(Path(folder), write_tokenizer(Path(folder)), 32, {"reader": "a model"})
        for server in servers:
            server.shutdown()
            server.server_close()


def write_tokenizer(folder: Path) -> Path:
    """Make a tokenizer that splits at spaces."""
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel({"?": 0}, unk_token="?"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    file = folder / "tokenizer.json"
    tokenizer.save(str(file))
    return file


def test_sends_a_prompt_and_reads_the_reply(model: Served) -> None:
    reply = model.generate(Prompt(BRIEF, "Memory:\nThe kite is dark red.\n\n", "Question: Which color?"), 50)
    assert reply.text == "dark red"
    assert (reply.read, reply.written) == (
        len(f"{BRIEF} Memory: The kite is dark red. Question: Which color?".split()),
        2,
    )
    assert model.generate(Prompt(BRIEF, "", "Question: Which color?"), 1).text == "NOT"
    # The stand-in says that it knew the instructions.
    assert model.reused == 2 * len(BRIEF.split()) < model.read


def test_can_ask_for_json(model: Served) -> None:
    text = "## New Messages\nuser: I fly kites.\nassistant: Nice.\n\n## Observation Date\n2026-01-05"
    reply = model.generate(Prompt("Extract.", "", text, as_json=True), 100)
    assert json.loads(reply.text) == {"memory": [{"id": "0", "text": "I fly kites."}]}


def test_vectors_are_cut_off_and_come_in_the_order_of_the_texts(model: Served) -> None:
    texts = ["a kite", "a boat", "a red kite"]
    vectors = model.embed(texts, query=False)
    assert vectors.shape == (3, 32)
    assert np.linalg.norm(vectors, axis=1) == pytest.approx([1, 1, 1])
    for text, vector in zip(texts, vectors, strict=True):
        assert model.embed([text], query=False)[0] == pytest.approx(vector)
    # A search comes with an instruction.
    assert model.embed(["a kite"], query=True)[0] == pytest.approx(
        model.embed([f"{TASK}a kite"], query=False)[0]
    )


def test_counts_with_the_tokenizer_of_the_reader(model: Served) -> None:
    assert model.count(["one two three", "", "four"]) == [3, 0, 1]


def test_counts_what_the_server_has_done_for_everybody(model: Served) -> None:
    before = model.pulse()
    model.generate(Prompt(BRIEF, "", "Question: Which color?"), 50)
    cut_off = model.generate(Prompt(BRIEF, "", "Question: Which color?"), 1)
    after = model.pulse()
    assert after["replies"] - before["replies"] == 2
    assert after["read"] - before["read"] == 2 * cut_off.read
    assert after["reused"] - before["reused"] == 2 * len(BRIEF.split())
    assert after["written"] - before["written"] == 3


def test_a_server_without_these_counters_says_nothing(model: Served, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(served, "METRICS", "# another server\nother_total 5.0\n")
    assert model.pulse() == {}


def test_says_why_a_request_was_refused(model: Served) -> None:
    with pytest.raises(RuntimeError, match=r"reader replied 400: .*maximum context length"):
        model.generate(Prompt("", "", "This text is too long."), 10)


def test_says_what_made_a_recording(model: Served) -> None:
    assert model.identity == {"reader": "a model", "task": TASK, "dimensions": 32}
