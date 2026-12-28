"""Command line. ``gate`` needs no model, ``record`` does."""

import argparse
import hashlib
import logging
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from memory_eval import gate, growth, results
from memory_eval.local import Local, adapter
from memory_eval.model import Recorded
from memory_eval.report import growth_table, tables
from memory_eval.runs import SMALL, run, texts_to_embed

RESULTS = Path("results/small.json")
GROWTH = Path("results/growth.json")
RECORDINGS = Path("recordings/small")
MODELS_VARIABLE = "MEMORY_EVAL_MODELS"
# What `table` puts into a file, and the name in the two markers around it.
BLOCKS = {RESULTS: ("small run", tables), GROWTH: ("growing history", growth_table)}


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command. Returns 0 on success, and 1 if the gate fails or a command could not do its work."""
    options = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    try:
        return int(options.command(options))
    except (OSError, ValueError, results.NotReproducible) as problem:
        print(problem, file=sys.stderr)
        return 1


def _record(options: argparse.Namespace) -> int:
    """Ask the model for everything that is not recorded yet, and accept the result. Prints what got worse."""
    made_with, local = _origin(options, SMALL.context, SMALL.dimensions)
    model = Recorded(options.recordings, local)
    stored, searched = texts_to_embed(SMALL.world())
    model.embed(stored, query=False)
    model.embed(searched, query=True)
    local.release_embedder()
    content = run(SMALL, model)
    model.tidy()
    made_with["replies"] = model.replies
    before = results.read(options.results)["memories"] if options.results.exists() else content["memories"]
    results.write(options.results, {"made_with": made_with, **content})
    print(tables(content))
    # Committing the files accepts this.
    for problem in gate.problems(before, content["memories"]):
        print(f"WORSE  {problem}")
    return 0


def _growth(options: argparse.Namespace) -> int:
    """Measure what the searches return from longer histories. Uses the models to count and to embed only."""
    settings = growth.Settings()
    made_with, local = _origin(options, 512, settings.dimensions)
    made_with["filler"] = {"file": options.filler.name, "sha256": _checksum(options.filler)}
    # Half more than the longest history, so that no two users have the same one.
    talk = growth.filler(options.filler, settings.seed, 1.5 * max(settings.lengths) * growth.CHARACTERS)
    with TemporaryDirectory(prefix="memory-eval-") as folder:
        # Users share the filler, so every text is embedded once.
        content = growth.measure(settings, Recorded(Path(folder), local), talk)
    results.write(options.results, {"made_with": made_with, **content})
    print(growth_table(content))
    return 0


def _gate(options: argparse.Namespace) -> int:
    """Replay the recording with the code as it is now, and compare with the accepted result."""
    accepted = results.read(options.results)
    if accepted["settings"] != asdict(SMALL):
        print("FAIL  The settings have changed since the accepted run. Record again.")
        return 1
    recording = Recorded(options.recordings)
    if any(recording.identity.get(name) != value for name, value in adapter(SMALL.dimensions).items()):
        print("FAIL  The models are asked in another way than in the recording. Record into an empty folder.")
        return 1
    current = run(SMALL, recording)
    problems = gate.problems(accepted["memories"], current["memories"])
    for problem in problems:
        print(f"FAIL  {problem}")
    if not problems:
        cases = sum(len(memory["cases"]["answers"]) for memory in current["memories"].values())
        changed = "the same as" if current["memories"] == accepted["memories"] else "within the limits of"
        print(f"PASS  {cases} answers of {len(current['memories'])} memories, {changed} the accepted run")
    return 1 if problems else 0


def _table(options: argparse.Namespace) -> int:
    """Print the tables of all results, or put them into a file between their markers."""
    if options.into is None:
        print("\n\n".join(_blocks().values()))
    else:
        options.into.write_text(fill(options.into.read_text(encoding="utf-8")), encoding="utf-8")
    return 0


def fill(page: str) -> str:
    """Return the page with the current tables between their markers."""
    for title, text in _blocks().items():
        start, end = f"<!-- {title}: written by memory-eval table -->", f"<!-- end of {title} -->"
        before, rest = page.split(start)
        page = f"{before}{start}\n\n{text}\n\n{end}{rest.split(end)[1]}"
    return page


def _blocks() -> dict[str, str]:
    blocks = {}
    for path, (title, table) in BLOCKS.items():
        content = results.read(path)
        commit = content["made_with"]["commit"][:7]
        blocks[title] = f"From [{path}]({path}), made at commit `{commit}`.\n\n{table(content)}"
    return blocks


def _origin(options: argparse.Namespace, context: int, dimensions: int) -> tuple[dict[str, Any], Local]:
    """Describe the code, the machine, and the models that are about to make a result."""
    made_with = results.origin(Path.cwd())
    if options.models is None:
        raise ValueError(f"give --models or set {MODELS_VARIABLE}")
    local = Local(options.models, context, dimensions, options.gpu)
    return made_with | {"gpu": options.gpu, "models": local.identity}, local


def _checksum(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="memory-eval", description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, command in (("record", _record), ("gate", _gate), ("growth", _growth), ("table", _table)):
        sub = commands.add_parser(name, help=command.__doc__)
        sub.set_defaults(command=command)
        if name == "table":
            sub.add_argument("--into", type=Path, metavar="FILE")
            continue
        sub.add_argument("--results", type=Path, default=GROWTH if name == "growth" else RESULTS)
        if name == "growth":
            sub.add_argument("--filler", type=Path, required=True, metavar="longmemeval_s_cleaned.json")
        else:
            sub.add_argument("--recordings", type=Path, default=RECORDINGS)
        if name != "gate":
            folder = os.environ.get(MODELS_VARIABLE)
            sub.add_argument("--models", type=Path, default=Path(folder) if folder else None)
            sub.add_argument("--gpu", action="store_true", help="use the GPU of a Mac")
    return parser


if __name__ == "__main__":
    sys.exit(main())
