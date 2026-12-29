"""A longer history must make the search harder, and nothing else."""

import json
from pathlib import Path
from random import Random
from typing import Any

import pytest

from memory_eval.growth import Settings, filler, measure
from memory_eval.planted import plant
from tests.scripted import Scripted

WORDS = ("river", "stone", "cloud", "paper", "glass", "window", "number", "code", "name", "room", "garden")


def talk(random: Random) -> list[str]:
    return [" ".join(random.choices(WORDS, k=40)) for _ in range(6)]


def test_measures_every_length_and_budget() -> None:
    settings = Settings(users=3, seed=1, lengths=(3_000, 12_000), budgets=(60, 2_000), dimensions=64)
    random = Random(1)
    model = Scripted(plant(users=3, seed=1))
    content = measure(settings, model, [talk(random) for _ in range(300)])
    rows = {(row["memory"], row["tokens per user"], row["budget"]): row for row in content["rows"]}
    assert len(rows) == 8
    short, long = sorted({length for _, length, _ in rows})
    assert short < long
    for memory in ("keyword", "vector"):
        for budget in settings.budgets:
            # Every user has 16 questions and 4 situations with an answer.
            assert rows[memory, short, budget]["questions"][1] == 48
            assert rows[memory, short, budget]["in other words"][1] == 48
            assert rows[memory, short, budget]["situations"][1] == 12
            assert rows[memory, long, budget]["questions"][0] <= rows[memory, short, budget]["questions"][0]
        for length in (short, long):
            assert rows[memory, length, 60]["questions"][0] < rows[memory, length, 2_000]["questions"][0]
    # Shared words are all that a keyword search has.
    assert rows["keyword", long, 60]["in other words"][0] < rows["keyword", long, 60]["questions"][0] / 2


def write(path: Path, sessions: dict[str, list[str]], evidence: list[str]) -> Path:
    roles = ("user", "assistant")
    question: dict[str, Any] = {
        "answer_session_ids": evidence,
        "haystack_session_ids": list(sessions),
        "haystack_sessions": [
            [{"role": roles[number % 2], "content": text} for number, text in enumerate(turns)]
            for turns in sessions.values()
        ],
    }
    path.write_text(json.dumps([question]))
    return path


def test_the_filler_has_no_facts_about_a_user(tmp_path: Path) -> None:
    sessions = {
        "ultrachat_1": ["a" * 40, "b" * 60],
        "sharegpt_1": ["c" * 50, "d" * 50],
        "sharegpt_evidence": ["the answer", "is here"],
        "0a995998_1": ["my own dog", "how nice"],
        "ultrachat_huge": ["e" * 9_000, "f" * 9_000],
    }
    path = write(tmp_path / "data.json", sessions, ["sharegpt_evidence"])
    picked = filler(path, seed=1, characters=150)
    assert sorted(picked) == [sessions["ultrachat_1"], sessions["sharegpt_1"]]
    assert len(filler(path, seed=1, characters=100)) == 1
    with pytest.raises(ValueError, match="not enough"):
        filler(path, seed=1, characters=201)
