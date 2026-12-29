"""Runs all memories on the same conversations with the same model and budget."""

import json
import logging
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any, Final

from memory_eval.memories import BASELINES, Name
from memory_eval.model import Model
from memory_eval.planted import World, plant
from memory_eval.play import explain, play
from memory_eval.results import describe

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Settings:
    users: int
    seed: int
    # Tokens that a memory may return for one question.
    budget: int
    # Length of the vectors. The embedding model is made to be cut off here.
    dimensions: int
    # Tokens that the model can read and write at once.
    context: int

    def world(self) -> World:
        return plant(self.users, self.seed)


# Small enough for a laptop to record and for CI to replay. The budget is so tight that both searches only
# just return what they should, so any change for the worse shows.
SMALL: Final = Settings(users=6, seed=1, budget=150, dimensions=256, context=4096)


def texts_to_embed(world: World) -> tuple[list[str], list[str]]:
    """Return everything that a vector search will need: what is stored, and what is searched for."""
    stored = [turn.text for session in (*world.sessions, *world.later) for turn in session.turns]
    searched = [item.text for items in (world.questions, world.requests) for item in items]
    return list(dict.fromkeys(stored)), list(dict.fromkeys(searched))


def run(settings: Settings, model: Model, names: Iterable[Name] = BASELINES) -> dict[str, Any]:
    """Return the settings, and for every memory its numbers and cases."""
    world = settings.world()
    played = {}
    with TemporaryDirectory(prefix="memory-eval-") as folder:
        for name in names:
            started = monotonic()
            played[name] = play(world, name, Path(folder) / name.value, model, settings.budget)
            log.info("%s: %d questions in %.0f s", name, len(played[name].answers), monotonic() - started)
    explain(played)
    # Exactly what a results file gives back, so that the two can be compared.
    content: dict[str, Any] = json.loads(
        json.dumps({"settings": asdict(settings), "memories": describe(played)})
    )
    return content
