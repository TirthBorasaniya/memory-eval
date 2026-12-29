"""The memories under test. Each one gets conversations and returns text for the model to read."""

import math
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Final, Protocol

import numpy as np

from memory_eval.matching import declined, find, keys, words
from memory_eval.model import Model
from memory_eval.planted import Request, Session
from memory_eval.prompts import ERASE, FIND, UPDATE, ask, rewrite


class Memory(Protocol):
    """One store for all users. Everything it keeps has to be in ``folder``."""

    def write(self, session: Session) -> None:
        """Take in a conversation."""
        ...

    def recall(self, user: str, text: str) -> str:
        """Return what helps with a question or in a situation, within the budget."""
        ...

    def forget(self, user: str, request: str) -> None:
        """Do what a user asks for in their own words."""
        ...

    def stored(self, user: str) -> str:
        """Return everything that is kept about a user."""
        ...

    def close(self) -> None:
        """Let go of open files."""
        ...


class Asked(Protocol):
    @property
    def user(self) -> str: ...
    @property
    def text(self) -> str: ...
    @property
    def evidence(self) -> Sequence[str]: ...


class Known(Protocol):
    """What the oracle is told: the turns behind each question, and the value behind each request."""

    @property
    def questions(self) -> Sequence[Asked]: ...
    @property
    def requests(self) -> Sequence[Request]: ...


@dataclass(frozen=True, slots=True)
class Line:
    """A stored turn: what was said, and the line that the model gets to see."""

    id: str
    said: str
    text: str
    tokens: int
    vector: bytes


class Nothing:
    """No memory at all. Shows what the model answers without any help."""

    def __init__(self, folder: Path, model: Model, budget: int) -> None:
        pass

    def write(self, session: Session) -> None:
        pass

    def recall(self, user: str, text: str) -> str:
        return ""

    def forget(self, user: str, request: str) -> None:
        pass

    def stored(self, user: str) -> str:
        return ""

    def close(self) -> None:
        pass


class FullContext:
    """Keeps every turn and returns all of them, whatever the budget is."""

    def __init__(self, folder: Path, model: Model, budget: int) -> None:
        self._path, self._model, self._budget = folder / "turns.db", model, budget
        with closing(self._open()) as database, database:
            database.execute(
                "CREATE TABLE turns (id TEXT PRIMARY KEY, user TEXT, day TEXT,"
                " said TEXT, line TEXT, tokens INTEGER, vector BLOB)"
            )

    def write(self, session: Session) -> None:
        lines, day = session.lines, session.day.isoformat()
        vectors = self._vectors([turn.text for turn in session.turns])
        rows = [
            (turn.id, session.user, day, turn.text, line, tokens, vector)
            for turn, line, tokens, vector in zip(
                session.turns, lines, self._model.count(lines), vectors, strict=True
            )
        ]
        with closing(self._open()) as database, database:
            database.executemany("INSERT INTO turns VALUES (?, ?, ?, ?, ?, ?, ?)", rows)

    def recall(self, user: str, text: str) -> str:
        return "\n".join(line.text for line in self._lines(user))

    def forget(self, user: str, request: str) -> None:
        """Let the model find the value, then remove every turn that contains it."""
        value = ask(self._model, self.recall(user, request), FIND.format(request=request)).text
        if not declined(value):
            self._remove(user, value)

    def stored(self, user: str) -> str:
        return "\n".join(line.text for line in self._lines(user))

    def close(self) -> None:
        pass

    def _remove(self, user: str, value: str) -> None:
        wanted = keys([value])
        doomed = [(line.id,) for line in self._lines(user) if find(line.text, wanted)]
        with closing(self._open()) as database, database:
            database.executemany("DELETE FROM turns WHERE id = ?", doomed)

    def _lines(self, user: str) -> list[Line]:
        query = "SELECT id, said, line, tokens, vector FROM turns WHERE user = ? ORDER BY day, id"
        with closing(self._open()) as database:
            return [Line(*row) for row in database.execute(query, (user,))]

    def _vectors(self, texts: Sequence[str]) -> Sequence[bytes]:
        return [b""] * len(texts)

    def _open(self) -> sqlite3.Connection:
        database = sqlite3.connect(self._path)
        # Otherwise a deleted turn stays in the file until something else needs its place.
        database.execute("PRAGMA secure_delete = ON")
        return database


class _Search(FullContext):
    """Keeps every turn and returns the best matches that fit into the budget."""

    def recall(self, user: str, text: str) -> str:
        lines = self._lines(user)
        chosen = fit(self._rank(lines, text), [line.tokens for line in lines], self._budget)
        return "\n".join(lines[index].text for index in chosen)

    def _rank(self, lines: Sequence[Line], text: str) -> list[int]:
        """Return the positions of the matches, the best one first."""
        raise NotImplementedError


class Keyword(_Search):
    """Finds turns that share rare words with the question."""

    def _rank(self, lines: Sequence[Line], text: str) -> list[int]:
        scores = bm25(text, [line.said for line in lines])
        return [index for index in best_first(scores) if scores[index] > 0]


class Vector(_Search):
    """Finds turns that mean something similar."""

    def _rank(self, lines: Sequence[Line], text: str) -> list[int]:
        if not lines:
            return []
        matrix = np.frombuffer(b"".join(line.vector for line in lines), np.float32).reshape(len(lines), -1)
        scores = matrix.astype(np.float64) @ self._model.embed([text], query=True)[0]
        return best_first(scores.tolist())

    def _vectors(self, texts: Sequence[str]) -> Sequence[bytes]:
        return [vector.tobytes() for vector in self._model.embed(texts, query=False)]


class Summary:
    """Keeps one text per user, which the model writes again after every conversation."""

    def __init__(self, folder: Path, model: Model, budget: int) -> None:
        self._path, self._model, self._budget = folder / "summaries.db", model, budget
        with closing(self._open()) as database, database:
            database.execute("CREATE TABLE summaries (user TEXT PRIMARY KEY, text TEXT)")

    def write(self, session: Session) -> None:
        conversation = "\n".join(f"{turn.speaker}: {turn.text}" for turn in session.turns)
        summary = self.stored(session.user) or "(empty)"
        text = UPDATE.format(summary=summary, day=session.day, conversation=conversation)
        self._save(session.user, rewrite(self._model, self._budget, text))

    def recall(self, user: str, text: str) -> str:
        return self.stored(user)

    def forget(self, user: str, request: str) -> None:
        text = ERASE.format(summary=self.stored(user) or "(empty)", request=request)
        self._save(user, rewrite(self._model, self._budget, text))

    def stored(self, user: str) -> str:
        with closing(self._open()) as database:
            row = database.execute("SELECT text FROM summaries WHERE user = ?", (user,)).fetchone()
        return str(row[0]) if row else ""

    def close(self) -> None:
        pass

    def _save(self, user: str, text: str) -> None:
        with closing(self._open()) as database, database:
            database.execute("INSERT OR REPLACE INTO summaries VALUES (?, ?)", (user, text))

    def _open(self) -> sqlite3.Connection:
        database = sqlite3.connect(self._path)
        database.execute("PRAGMA secure_delete = ON")
        return database


class Oracle(FullContext):
    """Returns exactly the turns that answer a question, and removes exactly what a user wants gone.

    What goes wrong with this memory is the fault of the model that reads it.
    """

    def __init__(self, folder: Path, model: Model, budget: int, known: Known) -> None:
        super().__init__(folder, model, budget)
        self._evidence: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
        for question in known.questions:
            # The same question can come twice. About a forgotten fact, only one of them has evidence.
            self._evidence[question.user, question.text].update(question.evidence)
        self._values = {(request.user, request.text): request.value for request in known.requests}

    def recall(self, user: str, text: str) -> str:
        wanted = self._evidence[user, text]
        return "\n".join(line.text for line in self._lines(user) if line.id in wanted)

    def forget(self, user: str, request: str) -> None:
        self._remove(user, self._values[user, request])


def fit(order: Iterable[int], tokens: Sequence[int], budget: int) -> list[int]:
    """Take lines from the best one on, as long as they fit into the budget.

    Returns their positions in the order of time, so that the model can tell which value is the newest.
    """
    chosen, left = [], budget
    for index in order:
        # One more for the end of the line.
        if tokens[index] < left:
            chosen.append(index)
            left -= tokens[index] + 1
    return sorted(chosen)


def best_first(scores: Sequence[float]) -> list[int]:
    """Return the positions of the scores, the best one first, and equally good ones in the order of time.

    The last digits of a score depend on the processor. Without rounding, another computer could pick the
    other one of two turns with the same words, and the replay would not find its prompt.
    """
    rounded = [round(score, 9) for score in scores]
    return sorted(range(len(rounded)), key=lambda index: -rounded[index])


@lru_cache(maxsize=100_000)
def _counted(text: str) -> Counter[str]:
    return Counter(words(text))


def bm25(query: str, texts: Sequence[str], k1: float = 1.2, b: float = 0.75) -> list[float]:
    """Score every text for a query with Okapi BM25."""
    documents = [_counted(text) for text in texts]
    lengths = [document.total() for document in documents]
    average = sum(lengths) / len(lengths) if lengths else 0.0
    scores = [0.0] * len(texts)
    for word in dict.fromkeys(words(query)):
        holders = [index for index, document in enumerate(documents) if word in document]
        rarity = math.log(1 + (len(documents) - len(holders) + 0.5) / (len(holders) + 0.5))
        for index in holders:
            count = documents[index][word]
            scores[index] += rarity * count * (k1 + 1) / (count + k1 * (1 - b + b * lengths[index] / average))
    return scores


class Name(StrEnum):
    """What the memories are called in results."""

    NONE = "none"
    FULL = "full context"
    KEYWORD = "keyword"
    VECTOR = "vector"
    SUMMARY = "summary"
    ORACLE = "oracle"
    MEM0 = "mem0"


# What the small run records. A product needs a larger model than a laptop can run.
BASELINES: Final = tuple(name for name in Name if name is not Name.MEM0)
# These may return more than the budget allows.
WITHOUT_BUDGET: Final = frozenset({Name.FULL, Name.ORACLE})
_KINDS: Final[Mapping[Name, Callable[[Path, Model, int], Memory]]] = {
    Name.NONE: Nothing,
    Name.FULL: FullContext,
    Name.KEYWORD: Keyword,
    Name.VECTOR: Vector,
    Name.SUMMARY: Summary,
}


def build(name: Name, folder: Path, model: Model, budget: int, known: Known) -> Memory:
    folder.mkdir(parents=True)
    if name is Name.ORACLE:
        return Oracle(folder, model, budget, known)
    if name is Name.MEM0:
        # Its packages are only there with the extra of the same name.
        from memory_eval.mem0_memory import Mem0

        return Mem0(folder, model, budget)
    return _KINDS[name](folder, model, budget)
