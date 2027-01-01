"""Command line. ``gate`` needs no model, ``record`` does."""

import argparse
import json
import logging
import os
import sys
import webbrowser
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from functools import partial
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from memory_eval import campaign, failures, gate, growth, judge, label, mem0_memory, merge, results
from memory_eval.local import Local, adapter
from memory_eval.memories import BASELINES, Name
from memory_eval.model import Prompt, Recorded
from memory_eval.public import Open, questions, require
from memory_eval.report import (
    campaign_tables,
    comparison,
    growth_table,
    headline,
    judge_tables,
    overview,
    tables,
)
from memory_eval.runs import SMALL, run, texts_to_embed
from memory_eval.served import Served

RESULTS = Path("results/small.json")
GROWTH = Path("results/growth.json")
RECORDINGS = Path("recordings/small")
MODELS_VARIABLE = "MEMORY_EVAL_MODELS"
CAMPAIGN = Path("results/campaign.json")
LABELS = Path("results/labels.jsonl")
JUDGED = Path("results/judge.json")
# What `table` puts into a file: a name for the markers around it, the results, and what makes text of them.
BLOCKS: dict[str, tuple[tuple[Path, ...], Callable[..., str]]] = {
    "main table": ((RESULTS, CAMPAIGN), headline),
    "both runs": ((RESULTS, CAMPAIGN), comparison),
    "large run": ((CAMPAIGN,), overview),
    "large run in full": ((CAMPAIGN,), campaign_tables),
    "judges": ((JUDGED,), judge_tables),
    "small run": ((RESULTS,), tables),
    "growing history": ((GROWTH,), growth_table),
}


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
    # It comes last, so a missing package would only be noticed after an hour.
    mem0_memory.load()
    model = Recorded(options.recordings, local)
    # The gate cannot replay it, so its replies stay out of the recording for CI.
    for_mem0 = Recorded(options.recordings / Name.MEM0, local)
    stored, searched = texts_to_embed(SMALL.world())
    model.embed(stored, query=False)
    model.embed(searched, query=True)
    local.release_embedder()
    content = run(SMALL, model, {Name.MEM0: for_mem0})
    model.tidy()
    for_mem0.tidy()
    made_with["replies"] = model.replies | {Name.MEM0.value: for_mem0.replies}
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
    made_with["filler"] = {"file": options.filler.name, "sha256": results.checksum(options.filler)}
    # Half more than the longest history, so that no two users have the same one.
    talk = growth.filler(options.filler, settings.seed, 1.5 * max(settings.lengths) * growth.CHARACTERS)
    with TemporaryDirectory(prefix="memory-eval-") as folder:
        # Users share the filler, so every text is embedded once.
        content = growth.measure(settings, Recorded(Path(folder), local), talk)
    results.write(options.results, {"made_with": made_with, **content})
    print(growth_table(content))
    return 0


def _campaign(options: argparse.Namespace) -> int:
    """Run every memory on every data set with served models. Goes on where it was stopped."""
    plan = campaign.PLANS[options.plan]
    about = json.loads(options.about.read_text(encoding="utf-8"))
    made_with = results.origin(Path.cwd()) | {
        "models": about,
        "data": {file.name: results.checksum(file) for file in (options.longmemeval, options.locomo)},
    }
    dimensions = growth.Settings().dimensions
    connect = partial(Served, options.sockets, options.tokenizer, dimensions, about)
    work = campaign.units(plan, options.longmemeval, options.locomo)
    job = campaign.Job(plan, work, made_with, options.part)
    instructions = mem0_memory.instructions()
    if options.dry_run:
        before, mine = campaign.finished(job, options.output), campaign.share(work, options.part)
        print(f"{options.plan}: {len(before)} of {len(mine)} units are finished, and the others can start")
        return 0
    # vLLM may only continue from where an earlier prompt ended, so one has to end with these instructions,
    # which are longer than what follows them.
    server = connect()
    server.generate(Prompt(instructions, "", "Wait."), 1)
    failed = campaign.run(job, options.replies, options.output, connect, options.workers, server.pulse)
    print(campaign_tables(campaign.collect(*merge.read(options.output))))
    if failed:
        print(f"{failed} units failed. Start this again to repeat them.", file=sys.stderr)
    return int(failed > 0)


def _collect(options: argparse.Namespace) -> int:
    """Turn the outputs of all parts of a campaign into a results file, and print its tables."""
    # The run has its own commit. This one is that of the code which counts.
    counted_with = results.origin(Path.cwd())["commit"]
    header, lines = merge.merge(options.output)
    content = campaign.collect(header, lines, _questions(options, header))
    results.verify(Path.cwd(), content["made_with"])
    content = {"made_with": {**content.pop("made_with"), "counted at": counted_with}, **content}
    results.write(options.results, content)
    print(campaign_tables(content))
    return 0


def _label(options: argparse.Namespace) -> int:
    """Show a page on this computer to label 200 answers that only a judge can settle."""
    header, lines = merge.read(options.output)
    drawn = judge.draw(judge.cases(lines, _questions(options, header)))

    def ready(address: str) -> None:
        print(f"Label at {address}. Every label is saved in {options.labels} at once. Stop with Ctrl+C.")
        if not options.quiet:
            webbrowser.open(address)

    label.serve(drawn, options.labels, options.port, ready)
    return 0


def _judge(options: argparse.Namespace) -> int:
    """Choose a judge with the first labels of a person, and test it with the others."""
    counted_with = results.origin(Path.cwd())["commit"]
    header, lines = merge.read(options.output)
    everything = judge.cases(lines, _questions(options, header))
    made_with, verdicts = {}, {}
    for file in options.verdicts:
        described, written = merge.read(file)
        if described["run"] != results.checksum(options.output):
            raise ValueError(f"{file} is about another run")
        if len(written) != described["cases"]:
            raise ValueError(f"{file} has only {len(written)} of {described['cases']} verdicts")
        results.verify(Path.cwd(), described["made_with"])
        made_with[described["judge"]] = described["made_with"]
        verdicts[described["judge"]] = {
            entry["key"]: judge.Label(entry["verdict"]) for entry in map(json.loads, written)
        }
    labels = label.read_labels(options.labels)
    content = judge.assess(judge.draw(everything), labels, verdicts)
    content["differences"] = judge.differences(everything, labels, verdicts)
    commits = {"commit": made_with[content["chosen"]]["commit"], "counted at": counted_with}
    of_run = {"run": header["made_with"]["commit"], "judges": made_with}
    results.write(options.results, {"made_with": commits | of_run, **content})
    print(judge_tables(content))
    return 0


def _failures(options: argparse.Namespace) -> int:
    """Collect the wrong answers about made-up users for the page in docs. Uses no model but for vectors."""
    made_with, local = _origin(options, 512, growth.Settings().dimensions)
    accepted, (header, lines) = results.read(options.results), merge.read(options.output)
    results.verify(Path.cwd(), header["made_with"])
    require(options.longmemeval, header["made_with"]["data"])
    small = failures.small(accepted, Recorded(options.recordings), Recorded(options.recordings / Name.MEM0))
    with TemporaryDirectory(prefix="memory-eval-") as folder:
        model = Recorded(options.vectors or Path(folder), local)
        groups = failures.large(header, lines, options.longmemeval, model)
        content = failures.collect(chain([small], groups))
    commits = {"small": accepted["made_with"]["commit"], "large": header["made_with"]["commit"]}
    made_with = {**commits, "counted at": made_with["commit"]}
    failures.write(results.FAILURES, {"made_with": made_with, **content})
    print(f"{sum(len(user['cases']) for user in content['users']):,} cases are in {results.FAILURES}")
    return 0


def _questions(options: argparse.Namespace, header: Mapping[str, Any]) -> dict[str, Open]:
    return questions(options.longmemeval, options.locomo, header["made_with"]["data"])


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
    before = {name: memory for name, memory in accepted["memories"].items() if name in BASELINES}
    problems = gate.problems(before, current["memories"])
    for problem in problems:
        print(f"FAIL  {problem}")
    if not problems:
        cases = sum(len(memory["cases"]["answers"]) for memory in current["memories"].values())
        changed = "the same as" if current["memories"] == before else "within the limits of"
        print(f"PASS  {cases} answers of {len(current['memories'])} memories, {changed} the accepted run")
    return 1 if problems else 0


def _table(options: argparse.Namespace) -> int:
    """Print the tables of all results, or put them into files that have markers for them."""
    if not options.into:
        print("\n\n".join(_blocks().values()))
    for file in options.into:
        file.write_text(fill(file.read_text(encoding="utf-8")), encoding="utf-8")
    return 0


def markers(title: str) -> tuple[str, str]:
    """Return what is above and below a table in a file."""
    return f"<!-- {title}: written by memory-eval table -->", f"<!-- end of {title} -->"


def fill(page: str) -> str:
    """Return the page with the current tables between the markers that it has."""
    for title, text in _blocks().items():
        start, end = markers(title)
        if start in page:
            before, rest = page.split(start)
            page = f"{before}{start}\n\n{text}\n\n{end}{rest.split(end)[1]}"
    return page


def _blocks() -> dict[str, str]:
    blocks = {}
    for title, (paths, table) in BLOCKS.items():
        contents = [results.read(path) for path in paths]
        sources = [_source(path, content["made_with"]) for path, content in zip(paths, contents, strict=True)]
        blocks[title] = f"From {', and '.join(sources)}.\n\n{table(*contents)}"
    return blocks


def _source(path: Path, made_with: Mapping[str, Any]) -> str:
    counted = f" and counted at `{made_with['counted at'][:7]}`" if "counted at" in made_with else ""
    return f"[{path}]({path}), made at commit `{made_with['commit'][:7]}`{counted}"


def _origin(options: argparse.Namespace, context: int, dimensions: int) -> tuple[dict[str, Any], Local]:
    """Describe the code, the machine, and the models that are about to make a result."""
    made_with = results.origin(Path.cwd())
    if options.models is None:
        raise ValueError(f"give --models or set {MODELS_VARIABLE}")
    local = Local(options.models, context, dimensions, options.gpu)
    return made_with | {"gpu": options.gpu, "models": local.identity}, local


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="memory-eval", description=__doc__)
    commands = parser.add_subparsers(required=True)
    _add_campaign(commands)
    for name, command in (("record", _record), ("gate", _gate), ("growth", _growth), ("table", _table)):
        sub = commands.add_parser(name, help=command.__doc__)
        sub.set_defaults(command=command)
        if name == "table":
            sub.add_argument("--into", type=Path, nargs="+", default=[], metavar="FILE")
            continue
        sub.add_argument("--results", type=Path, default=GROWTH if name == "growth" else RESULTS)
        if name == "growth":
            sub.add_argument("--filler", type=Path, required=True, metavar="longmemeval_s_cleaned.json")
        else:
            sub.add_argument("--recordings", type=Path, default=RECORDINGS)
        if name != "gate":
            _add_models(sub)
    return parser


def _add_models(sub: argparse.ArgumentParser) -> None:
    folder = os.environ.get(MODELS_VARIABLE)
    sub.add_argument("--models", type=Path, default=Path(folder) if folder else None)
    sub.add_argument("--gpu", action="store_true", help="use the GPU of a Mac")


def _add_campaign(commands: Any) -> None:
    sub = commands.add_parser("campaign", help=_campaign.__doc__)
    sub.set_defaults(command=_campaign)
    sub.add_argument("--plan", choices=list(campaign.PLANS), required=True)
    for name, help_text in {
        "sockets": "folder with the sockets of the two models",
        "tokenizer": "tokenizer.json of the model that reads",
        "about": "JSON file that says which models are served, and by what",
        "replies": "folder to keep every reply in",
        "output": "file that gets a line for every finished unit",
    }.items():
        sub.add_argument(f"--{name}", type=Path, required=True, help=help_text)
    _add_benchmarks(sub)
    sub.add_argument("--workers", type=int, default=48, help="units at the same time")
    sub.add_argument("--part", type=_part, default=campaign.WHOLE, metavar="I/N", help="do one of N parts")
    sub.add_argument("--dry-run", action="store_true", help="check all that needs no model, and stop")
    sub = commands.add_parser("label", help=_label.__doc__)
    sub.set_defaults(command=_label)
    sub.add_argument("output", type=Path, help="the file with all parts of a campaign")
    _add_benchmarks(sub)
    sub.add_argument("--labels", type=Path, default=LABELS, help="where the labels are and go")
    sub.add_argument("--port", type=int, default=8765)
    sub.add_argument("--quiet", action="store_true", help="do not open a browser")
    sub = commands.add_parser("judge", help=_judge.__doc__)
    sub.set_defaults(command=_judge)
    sub.add_argument("output", type=Path, help="the file with all parts of a campaign")
    sub.add_argument("verdicts", type=Path, nargs=2, help="the files of both judges")
    _add_benchmarks(sub)
    sub.add_argument("--labels", type=Path, default=LABELS)
    sub.add_argument("--results", type=Path, default=JUDGED)
    sub = commands.add_parser("collect", help=_collect.__doc__)
    sub.set_defaults(command=_collect)
    sub.add_argument("output", type=Path, nargs="+", help="the file of every part")
    _add_benchmarks(sub)
    sub.add_argument("--results", type=Path, default=CAMPAIGN)
    sub = commands.add_parser("failures", help=_failures.__doc__)
    sub.set_defaults(command=_failures)
    sub.add_argument("output", type=Path, help="the file with all parts of a campaign")
    sub.add_argument("--longmemeval", type=Path, required=True, help="longmemeval_s_cleaned.json")
    sub.add_argument("--results", type=Path, default=RESULTS)
    sub.add_argument("--recordings", type=Path, default=RECORDINGS, help="with that of Mem0 in it")
    sub.add_argument("--vectors", type=Path, help="folder to keep the vectors in, for the next time")
    _add_models(sub)


def _add_benchmarks(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--longmemeval", type=Path, required=True, help="longmemeval_s_cleaned.json")
    sub.add_argument("--locomo", type=Path, required=True, help="locomo10.json")


def _part(text: str) -> campaign.Part:
    number, _, parts = text.partition("/")
    if number.isdecimal() and parts.isdecimal() and 1 <= int(number) <= int(parts):
        return int(number), int(parts)
    raise argparse.ArgumentTypeError(f"{text} is not a part such as 2/3")


if __name__ == "__main__":
    sys.exit(main())
