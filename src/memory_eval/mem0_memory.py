"""Mem0 as a memory under test, set up as its documentation recommends for Qdrant. Needs the extra ``mem0``.

Mem0 reports how it is used to PostHog, unless it is told not to before it is imported.
"""

import logging
import os
import re
import warnings
from collections.abc import Sequence
from datetime import datetime, time, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Final

from memory_eval.matching import declined, find, keys
from memory_eval.memories import fit
from memory_eval.model import Model, Prompt
from memory_eval.planted import Session
from memory_eval.prompts import FIND, ask

log = logging.getLogger(__name__)

# Room for the list of facts that the model finds in two messages. If it is cut off, Mem0 keeps none of them.
# This is four times its default.
LIMIT: Final = 8_000
NO_KEY: Final = "none"
_DATES: Final = re.compile(r"## Observation Date\n\S+\n\n## Current Date\n\S+\n\n# Output:\Z")


class Mem0:
    """Lets a model write facts from every exchange, and searches them by meaning, words, and names."""

    def __init__(self, folder: Path, model: Model, budget: int) -> None:
        self._model, self._budget = model, budget
        self._link, self._added = _Link(model), 0
        # Mem0 wants a key, although these two connections are replaced below.
        unused = {"provider": "openai", "config": {"api_key": NO_KEY}}
        store = {
            "path": str(folder / "qdrant"),
            "on_disk": True,
            "collection_name": "memories",
            "embedding_model_dims": len(self._link.embed("text")),
        }
        self._mem0 = load().from_config(
            {
                "llm": unused,
                "embedder": unused,
                "vector_store": {"provider": "qdrant", "config": store},
                "history_db_path": str(folder / "history.db"),
            }
        )
        self._mem0.llm = self._mem0.embedding_model = self._link
        self._require_the_whole_search()

    def write(self, session: Session) -> None:
        self._link.day = session.day.isoformat()
        messages = [{"role": turn.speaker, "content": turn.text} for turn in session.turns]
        # What the user says and the reply together, as the makers of Mem0 do it in their benchmark.
        for start in range(0, len(messages), 2):
            # A second between them keeps the order.
            self._added += 1
            when = datetime.combine(session.day, time()) + timedelta(seconds=self._added)
            self._mem0.add(
                messages[start : start + 2],
                user_id=session.user,
                metadata={"created_at": f"{when.isoformat()}+00:00"},
            )

    def recall(self, user: str, text: str) -> str:
        # More than fit into the budget, so that the budget decides and not this number.
        found = self._mem0.search(text, filters={"user_id": user}, top_k=self._budget // 8)["results"]
        memories = _by_time(found)
        place = {memory["id"]: index for index, memory in enumerate(memories)}
        lines = [_line(memory) for memory in memories]
        order = [place[memory["id"]] for memory in found]
        return "\n".join(lines[index] for index in fit(order, self._model.count(lines), self._budget))

    def forget(self, user: str, request: str) -> None:
        """Let the model find the value, then delete every memory that contains it."""
        value = ask(self._model, self.recall(user, request), FIND.format(request=request)).text
        if declined(value):
            return
        wanted = keys([value])
        for memory in self._all(user):
            if find(memory["memory"], wanted):
                self._mem0.delete(memory["id"])

    def stored(self, user: str) -> str:
        return "\n".join(_line(memory) for memory in self._all(user))

    def close(self) -> None:
        self._mem0.vector_store.client.close()
        self._mem0.close()

    def _all(self, user: str) -> list[dict[str, Any]]:
        return _by_time(self._mem0.get_all(filters={"user_id": user}, top_k=1_000_000)["results"])

    def _require_the_whole_search(self) -> None:
        """Without spaCy or fastembed, Mem0 only logs a warning and compares nothing but vectors."""
        from mem0.utils.spacy_models import get_nlp_full

        if get_nlp_full() is None or self._mem0.vector_store.keyword_search("text") is None:
            raise RuntimeError("spaCy or fastembed does not work, so Mem0 would search by vectors only")


class _Link:
    """Connects Mem0 to the model that all memories share. Mem0 has no setting for a model object."""

    def __init__(self, model: Model) -> None:
        self._model = model
        self.day = ""

    def generate_response(
        self, messages: Sequence[dict[str, str]], response_format: Any = None, **_: Any
    ) -> str:
        system, text = (message["content"] for message in messages)
        # Mem0 believes that every conversation takes place today. In an app that is true.
        dates = f"## Observation Date\n{self.day}\n\n## Current Date\n{self.day}\n\n# Output:"
        text, found = _DATES.subn(dates, text)
        if not found:
            raise RuntimeError("the prompt of Mem0 no longer says what day it is")
        reply = self._model.generate(Prompt(system, "", text, as_json=response_format is not None), LIMIT)
        if reply.written >= LIMIT:
            log.warning("a list of facts from %s was cut off, so Mem0 keeps none of them", self.day)
        return reply.text

    def embed(self, text: str, memory_action: str | None = None) -> list[float]:
        return self.embed_batch([text], memory_action)[0]

    def embed_batch(self, texts: Sequence[str], memory_action: str | None = None) -> list[list[float]]:
        vectors: list[list[float]] = self._model.embed(texts, query=memory_action == "search").tolist()
        return vectors


def load() -> Any:
    """Import Mem0 with its telemetry switched off, which cannot be done later."""
    os.environ["MEM0_TELEMETRY"] = "False"
    # When it is imported, it writes a file with a made-up user into the home directory, or into this folder.
    with TemporaryDirectory(prefix="memory-eval-") as folder:
        os.environ["MEM0_DIR"] = folder
        from mem0 import Memory
        from mem0.memory import telemetry

    if telemetry.MEM0_TELEMETRY:
        raise RuntimeError("Mem0 was imported before its telemetry was switched off")
    # Mem0 asks for them even if Qdrant runs locally. It works without.
    warnings.filterwarnings("ignore", message="Payload indexes have no effect in the local Qdrant")
    return Memory


def instructions() -> str:
    """Return what every request of Mem0 to the model starts with."""
    load()
    from mem0.configs.prompts import ADDITIVE_EXTRACTION_PROMPT

    return str(ADDITIVE_EXTRACTION_PROMPT)


def _by_time(memories: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(memories, key=lambda memory: memory["created_at"])


def _line(memory: dict[str, Any]) -> str:
    return f"{memory['created_at'][:10]} {memory['memory']}"
