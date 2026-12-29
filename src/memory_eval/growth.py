"""Measures what the searches still return when the history grows. No model has to answer for that."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import Any, Final

from memory_eval.matching import find, keys
from memory_eval.memories import Name, build
from memory_eval.model import Model
from memory_eval.planted import SITUATIONS, World, plant

# English text has about this many characters per token. The true lengths are counted.
CHARACTERS: Final = 4.4


@dataclass(frozen=True, slots=True)
class Settings:
    users: int = 60
    seed: int = 1
    # Length of the history of one user, in tokens.
    lengths: tuple[int, ...] = (8_000, 32_000, 128_000)
    budgets: tuple[int, ...] = (2_000, 8_000)
    # Whether to ask every question in other words as well.
    hard: bool = True
    # Length of the vectors. This is all that the embedding model has.
    dimensions: int = 1024


def filler(path: Path, seed: int, characters: float) -> list[list[str]]:
    """Pick conversations about general subjects from LongMemEval, until they have so many characters.

    Leaves out the evidence for its questions, and all conversations that LongMemEval made up for its own
    users, because those could contain facts that look like an answer to ours.
    """
    questions = json.loads(path.read_text(encoding="utf-8"))
    evidence = {name for question in questions for name in question["answer_session_ids"]}
    found: dict[str, list[str]] = {}
    for question in questions:
        for name, turns in zip(question["haystack_session_ids"], question["haystack_sessions"], strict=True):
            roles = ["user" if number % 2 == 0 else "assistant" for number in range(len(turns))]
            general = name.startswith(("ultrachat", "sharegpt")) and name not in evidence
            if general and [turn["role"] for turn in turns] == roles:
                found[name] = [turn["content"] for turn in turns]
    names = sorted(found)
    Random(seed).shuffle(names)
    picked = []
    while characters > 0:
        if not names:
            raise ValueError(f"{path} has not enough conversations")
        conversation = found[names.pop()]
        # A single huge one would make up most of a short history.
        if sum(map(len, conversation)) < 12_000:
            picked.append(conversation)
            characters -= sum(map(len, conversation))
    return picked


def measure(settings: Settings, model: Model, talk: list[list[str]]) -> dict[str, Any]:
    """Count for every length and budget how often a search returns all that is needed."""
    rows = []
    for length in settings.lengths:
        world = plant(
            settings.users,
            settings.seed,
            filler=talk,
            length=round(length * CHARACTERS),
            hard=settings.hard,
        )
        history = sum(sum(model.count(session.lines)) for session in world.sessions)
        for name in (Name.KEYWORD, Name.VECTOR):
            for budget in settings.budgets:
                rows.append(
                    {
                        "memory": name.value,
                        "tokens per user": round(history / settings.users),
                        "budget": budget,
                        **_returned(world, name, model, budget),
                    }
                )
    content: dict[str, Any] = json.loads(json.dumps({"settings": asdict(settings), "rows": rows}))
    return content


def _returned(world: World, name: Name, model: Model, budget: int) -> dict[str, list[int]]:
    with TemporaryDirectory(prefix="memory-eval-") as folder:
        memory = build(name, Path(folder) / "store", model, budget, world)
        for session in world.sessions:
            memory.write(session)
        counts: dict[str, list[int]] = {}
        for question in world.questions:
            if question.expected:
                kind = "in other words" if question.hard else "questions"
                count = counts.setdefault("situations" if question.measure in SITUATIONS else kind, [0, 0])
                text = memory.recall(question.user, question.text)
                count[0] += set(find(text, keys(question.expected))) == set(question.expected)
                count[1] += 1
        memory.close()
        return counts
