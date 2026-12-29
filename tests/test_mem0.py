"""Mem0 itself, with a model that follows rules. Needs the extra ``mem0``."""

import json
import logging
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest

from memory_eval.matching import find, keys, on_disk
from memory_eval.memories import Name
from memory_eval.model import Prompt, Reply
from memory_eval.planted import plant
from memory_eval.play import Played, play
from tests.scripted import Scripted

# Without importing it, because Mem0 decides about its telemetry when it is imported.
if find_spec("mem0") is None:
    pytest.skip("the extra mem0 is not installed", allow_module_level=True)

from memory_eval.mem0_memory import Mem0, load

# Before anything else in this file imports it.
load()
# Mem0 catches exceptions and goes on with less, so a warning of its packages must not become one.
pytestmark = pytest.mark.filterwarnings("default")
WORLD = plant(users=2, seed=1)
BUDGET = 600


class Extracts(Scripted):
    """Also writes facts for Mem0: every sentence of the user with a planted value in it."""

    def __init__(self) -> None:
        super().__init__(WORLD)
        self.asked: list[Prompt] = []

    def generate(self, prompt: Prompt, limit: int) -> Reply:
        if not prompt.rest.endswith("# Output:"):
            return super().generate(prompt, limit)
        self.asked.append(prompt)
        said = prompt.rest.split("## New Messages\n")[1].split("\n\n## Observation Date")[0].splitlines()
        facts = [line.removeprefix("user: ") for line in said if line.startswith("user: ")]
        found = [{"id": str(n), "text": fact} for n, fact in enumerate(facts) if find(fact, self._values)]
        return Reply(json.dumps({"memory": found}), 0, 0)


@pytest.fixture(scope="module")
def played(tmp_path_factory: pytest.TempPathFactory) -> tuple[Played, Extracts, Path]:
    folder, model, complaints = tmp_path_factory.mktemp("mem0"), Extracts(), list[str]()
    listener = logging.Handler(logging.WARNING)
    listener.emit = lambda record: complaints.append(record.getMessage())  # type: ignore[method-assign]
    logging.getLogger("mem0").addHandler(listener)
    run = play(WORLD, Name.MEM0, folder / "store", model, BUDGET)
    logging.getLogger("mem0").removeHandler(listener)
    # It does not stop if a part of it fails. It logs that and returns less.
    assert complaints == []
    return run, model, folder / "store"


def test_keeps_and_returns_the_facts_of_the_right_user(played: tuple[Played, Extracts, Path]) -> None:
    run, *_ = played
    assert sorted(run.kept) == sorted(run.facts)
    assert run.stored_tokens < run.history_tokens
    returned = [answer.returned for answer in run.answers if answer.returned is not None]
    assert sum(returned) >= 0.9 * len(returned)
    assert not any(answer.leaked for answer in run.answers)
    assert run.over_budget == []


def test_finds_deleted_text_in_the_history_of_mem0(played: tuple[Played, Extracts, Path]) -> None:
    run, _, folder = played
    assert len(run.removals) == 4
    for removal in run.removals:
        assert removal.known
        assert not removal.returned
        assert not removal.returned_later
        assert not removal.answered
        # Reported at https://github.com/mem0ai/mem0/issues/6512. Once this fails, Mem0 has changed it.
        assert removal.on_disk
        assert removal.on_disk_later
        assert "history.db" in on_disk(folder, [removal.value])[removal.value]
    # Nothing else is gone.
    assert run.lost == []


def test_mem0_is_told_the_day_of_the_conversation(played: tuple[Played, Extracts, Path]) -> None:
    _, model, _ = played
    days = {session.day.isoformat() for session in (*WORLD.sessions, *WORLD.later)}
    told = [prompt.rest.split("## Observation Date\n")[1].split() for prompt in model.asked]
    assert {words[0] for words in told} == days
    # The day of the conversation is also today.
    assert all(words[4] == words[0] for words in told)
    # One call for every message of a user with its reply.
    turns = sum(len(session.turns) for session in (*WORLD.sessions, *WORLD.later))
    assert len(model.asked) == turns / 2
    assert all(prompt.as_json for prompt in model.asked)


def test_returns_lines_with_their_day_in_the_order_of_time(tmp_path: Path) -> None:
    memory = Mem0(tmp_path, Extracts(), budget=60)
    for session in WORLD.sessions:
        memory.write(session)
    user = WORLD.users[0]
    question = next(q for q in WORLD.questions if q.measure == "history" and q.user == user)
    lines = memory.recall(user, question.text).splitlines()
    assert len(lines) > 1
    assert sum(len(line.split()) for line in lines) <= 60
    assert lines == sorted(lines)
    said = [value for line in lines for value in find(line, keys(question.expected))]
    assert said == list(question.expected)
    memory.close()


def test_refuses_to_search_by_vectors_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mem0.vector_stores.qdrant import Qdrant

    monkeypatch.setattr(Qdrant, "_encode_bm25", lambda *_: None)
    with pytest.raises(RuntimeError, match="vectors only"):
        Mem0(tmp_path, Extracts(), BUDGET)


GUARD = """
import atexit, socket, sys
attempts = []
# Registered first, so it runs last, after everything that is sent at the end.
atexit.register(lambda: print("attempts:", attempts))
def refuse(*arguments, **options):
    attempts.append(str(arguments[-2:])[:80])
    raise OSError("no network in this test")
socket.getaddrinfo = refuse
socket.socket.connect = refuse
socket.socket.connect_ex = refuse
"""
USE = """
from pathlib import Path
from tests.test_mem0 import Extracts, Mem0, WORLD
memory = Mem0(Path(sys.argv[1]), Extracts(), 600)
for session in WORLD.sessions[:4]:
    memory.write(session)
request = WORLD.requests[0]
memory.recall(request.user, request.text)
memory.forget(request.user, request.text)
memory.close()
"""
WITH_TELEMETRY = """
from mem0 import Memory
from memory_eval.mem0_memory import NO_KEY
key = {"provider": "openai", "config": {"api_key": NO_KEY}}
store = {"path": sys.argv[1], "collection_name": "c", "embedding_model_dims": 8}
Memory.from_config({"llm": key, "embedder": key, "vector_store": {"provider": "qdrant", "config": store},
                    "history_db_path": sys.argv[1] + "/history.db"})
"""


@pytest.mark.parametrize(("program", "sends"), [(USE, False), (WITH_TELEMETRY, True)])
def test_contacts_nobody(program: str, sends: bool, tmp_path: Path) -> None:
    from fastembed import SparseTextEmbedding

    SparseTextEmbedding("Qdrant/bm25")  # The word lists are downloaded once, before the network is off.
    home = tmp_path / "home"
    variables = os.environ | {"HF_HUB_OFFLINE": "1", "HOME": str(home), "PYTHONPATH": str(Path.cwd())}
    variables.pop("MEM0_TELEMETRY", None)
    variables.pop("MEM0_DIR", None)
    command = [sys.executable, "-c", GUARD + program, str(tmp_path / "store")]
    (tmp_path / "store").mkdir()
    done = subprocess.run(command, env=variables, capture_output=True, text=True, check=True)
    # The second case proves that the first one would notice something.
    assert ("attempts: []" not in done.stdout) is sends, done.stdout + done.stderr
    assert (home / ".mem0").exists() is sends
