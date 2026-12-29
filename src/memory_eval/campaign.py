"""Runs every memory on every history, many at a time, for a cluster with a served model.

The work is split into units: one memory with one history, at every budget. Each finished unit adds a line to
the output, and every reply of the model is kept, so a job that was stopped can go on where it was. Several
jobs can share a plan. Each one takes a part of the histories, and ``merge`` puts their outputs together.
"""

import json
import logging
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, replace
from itertools import islice
from multiprocessing import active_children, get_context
from multiprocessing.connection import Connection
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from typing import Any, Final

from memory_eval.grading import Outcome
from memory_eval.growth import CHARACTERS, filler
from memory_eval.memories import WITHOUT_BUDGET, Name, Summary
from memory_eval.model import Model, Recorded, Vectors
from memory_eval.planted import Measure, World, plant
from memory_eval.play import Answer, Played, Removal, explain, play
from memory_eval.public import History, count, locomo, longmemeval, quiz
from memory_eval.results import describe

log = logging.getLogger(__name__)

PLANTED: Final = "planted"
LONGMEMEVAL: Final = "longmemeval"
LOCOMO: Final = "locomo"
# Seconds between two lines about the progress, and until a run in which nothing moves is given up.
EVERY: Final = 60
PATIENCE: Final = 900
# What may differ between the jobs that share a run.
CHANGING: Final = frozenset({"started_at", "machine", "driver"})


@dataclass(frozen=True, slots=True)
class Plan:
    """How much to run. It is the same for every memory."""

    # Groups of made-up users, and how many of them share a store. The conversations of a group are played one
    # after the other, so a large group takes long.
    worlds: int = 10
    users: int = 3
    seed: int = 11
    # Lengths of their histories, in tokens.
    lengths: tuple[int, ...] = (8_000, 32_000, 128_000)
    # Tokens that a memory may return for one question.
    budgets: tuple[int, ...] = (2_000, 8_000)
    # Questions of LongMemEval, each with its own history. Conversations of LoCoMo, and questions about each.
    longmemeval: int = 100
    locomo: int = 10
    locomo_questions: int = 1_000


PLANS: Final = {
    # To see that everything works.
    "small": Plan(1, 2, 100, (8_000,), (2_000,), longmemeval=2, locomo=1, locomo_questions=20),
    "full": Plan(),
}


@dataclass(frozen=True, slots=True)
class Unit:
    data: str
    case: str
    memory: Name

    @property
    def name(self) -> str:
        return f"{self.data}/{self.case}/{self.memory.value.replace(' ', '-')}"


type Work = tuple[Unit, World | History]
# Which of how many parts, counted from 1.
type Part = tuple[int, int]
WHOLE: Final[Part] = (1, 1)


def units(plan: Plan, longmemeval_file: Path, locomo_file: Path) -> list[Work]:
    """List all work. What takes longest comes first, so that nothing is left waiting for it at the end.

    That is a summary, which is written again after every conversation, and Mem0, which asks after every
    exchange. The others only ask when there is a question.
    """
    cases: list[tuple[str, str, World | History]] = []
    talk = filler(longmemeval_file, plan.seed, 1.5 * max(plan.lengths) * CHARACTERS)
    for length in sorted(plan.lengths, reverse=True):
        for number in range(plan.worlds):
            characters = round(length * CHARACTERS)
            world = plant(plan.users, plan.seed + number, filler=talk, length=characters, hard=True)
            cases.append((PLANTED, f"{length}/{number}", world))
    # Never the sealed part.
    for history in islice(longmemeval(longmemeval_file), plan.longmemeval):
        cases.append((LONGMEMEVAL, history.user, history))
    for history in islice(locomo(locomo_file), plan.locomo):
        some = replace(history, questions=history.questions[: plan.locomo_questions])
        cases.append((LOCOMO, history.user, some))
    cases.sort(key=lambda case: -len(case[2].sessions))
    slow = (Name.SUMMARY, Name.MEM0)
    names = [*slow, *(name for name in Name if name not in slow)]
    return [(Unit(data, case, name), content) for name in names for data, case, content in cases]


def share(work: Sequence[Work], part: Part) -> list[Work]:
    """Pick the work for one of several jobs.

    A history goes to one job with all memories, so that every part can be compared on its own. It goes to the
    one that has the fewest conversations so far, because their number decides how long a history takes.
    """
    number, parts = part
    load, mine = [0] * parts, set()
    for case, history in {(unit.data, unit.case): history for unit, history in work}.items():
        least = load.index(min(load))
        load[least] += len(history.sessions)
        if least == number - 1:
            mine.add(case)
    return [(unit, history) for unit, history in work if (unit.data, unit.case) in mine]


@dataclass(frozen=True, slots=True)
class Job:
    """What one of several jobs has to do, and what describes its results."""

    plan: Plan
    # Everything that the plan consists of, and not only this part.
    work: Sequence[Work]
    made_with: Mapping[str, Any]
    part: Part = WHOLE


def run(
    job: Job,
    replies: Path,
    output: Path,
    connect: Callable[[], Model],
    workers: int,
    pulse: Callable[[], Mapping[str, int]] = dict,
) -> int:
    """Do what is not in the output yet, and return how many units failed. Each one connects to the model.

    ``pulse`` counts what the model has done for all of them. If that stands still, the run gives up.
    """
    before = finished(job, output)
    # Leaves out the line that was being written when the last job was stopped. The old file stays until the
    # new one is complete, because the same can happen to this job.
    lines = _lines(output) if output.exists() else [_header(job)]
    new = output.with_name(f"{output.name}.new")
    text = "".join(f"{json.dumps(line, ensure_ascii=False)}\n" for line in lines)
    new.write_text(text, encoding="utf-8")
    new.replace(output)
    mine = share(job.work, job.part)
    waiting = [(unit, case) for unit, case in mine if unit.name not in before]
    log.info("%d of %d units are left", len(waiting), len(mine))
    done, failed, begun = 0, 0, set[str]()

    def do(unit: Unit, case: World | History) -> dict[str, Any]:
        begun.add(unit.name)
        try:
            return _apart(unit, case, job.plan.budgets, replies, connect)
        finally:
            begun.remove(unit.name)

    watch = _Watch(pulse)
    with ThreadPoolExecutor(workers) as pool:
        left = {pool.submit(do, unit, case) for unit, case in waiting}
        try:
            while left:
                ready, left = wait(left, watch.until_next, FIRST_COMPLETED)
                for future in ready:
                    line = future.result()
                    _add(output, line)
                    done += 1
                    failed += "failed" in line
                    state = line.get("failed") or f"{line['seconds']} s"
                    log.info("%d of %d: %s, %s", done, len(waiting), line["unit"], state)
                if watch.until_next:
                    continue
                working = begun.copy()
                log.info("%d of %d done, %d at work. %s", done, len(waiting), len(working), watch.look(done))
                if watch.still > PATIENCE:
                    raise TimeoutError(f"gave up {', '.join(sorted(working))}")
        except BaseException:
            # Otherwise the pool would finish everything first, and nobody would write down the results.
            pool.shutdown(wait=False, cancel_futures=True)
            while not all(future.done() for future in left):
                # More than once, because one of them can be starting right now.
                for process in active_children():
                    process.kill()
                sleep(0.1)
            raise
    return failed


class _Watch:
    """Tells a slow run from one that is stuck, by what the model has done since the last look."""

    def __init__(self, pulse: Callable[[], Mapping[str, int]]) -> None:
        self._pulse, self._done = pulse, 0
        self._looked = self._moved = monotonic()
        # Seconds between the last look and the last movement.
        self.still = 0.0
        self._before: Mapping[str, int] = self._count() or {}

    @property
    def until_next(self) -> float:
        """Seconds until it is time for another look."""
        return max(0.0, self._looked + EVERY - monotonic())

    def look(self, done: int) -> str:
        """Say what was done since the last look, or for how long nothing was."""
        now, counts = monotonic(), self._count()
        new = Counter(self._before if counts is None else counts)
        new.subtract(self._before)
        # A server without counters leaves open whether something moves.
        if done > self._done or any(new.values()) or counts == {}:
            self._moved = now
        seconds, self.still = now - self._looked, now - self._moved
        self._looked, self._before, self._done = now, counts or self._before, done
        if self.still:
            still = f"Nothing has moved for {self.still / 60:.0f} min"
            return f"{still}. After {PATIENCE // 60}, this counts as stuck and ends."
        read, reused, written = (
            f"{count / seconds:,.0f}"
            for count in (new["read"] - new["reused"], new["reused"], new["written"])
        )
        speeds = f"{read} read, {reused} reused, {written} written"
        return f"{new['replies']:,} new replies. Tokens a second: {speeds}."

    def _count(self) -> Mapping[str, int] | None:
        """Return nothing if the server does not answer. Then nothing can move."""
        try:
            return self._pulse()
        except OSError:
            return None
        except Exception as problem:
            # An answer that makes no sense says nothing about the run, and must not end it.
            log.warning("cannot count: %s", problem)
            return {}


def _apart(
    unit: Unit, case: World | History, budgets: Sequence[int], replies: Path, connect: Callable[[], Model]
) -> dict[str, Any]:
    """Do a unit in a process of its own. If that is killed for want of memory, only this one is lost."""
    context = get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_report, args=(sender, unit, case, budgets, replies, connect))
    process.start()
    # Only the other process has it now, so that its end can be noticed.
    sender.close()
    line: dict[str, Any]
    try:
        line = receiver.recv()
    except EOFError:
        line = {}
    process.join()
    return line or {"unit": unit.name, "failed": f"its process ended with code {process.exitcode}"}


def _report(sender: Connection, unit: Unit, *rest: Any) -> None:
    logging.basicConfig(level=logging.WARNING, format=f"{unit.name}: %(message)s")
    try:
        line = _work(unit, *rest)
    except Exception as problem:
        line = {"unit": unit.name, "failed": f"{type(problem).__name__}: {problem}"[:1000]}
    sender.send(line)


def finished(job: Job, output: Path) -> set[str]:
    """Return the names of the units that are in the output. Refuses to mix two runs in one file."""
    if not output.exists():
        return set()
    header, *lines = _lines(output)
    if _lasting(header) != _lasting(_header(job)):
        raise ValueError(f"{output} belongs to another run, so move it away or choose another file")
    return {line["unit"] for line in lines if "runs" in line}


def _header(job: Job) -> dict[str, Any]:
    """Describe a run as it is read from a file. Every part names all units, so that none can be missed."""
    header = {
        "made_with": dict(job.made_with),
        "plan": asdict(job.plan),
        "part": "/".join(map(str, job.part)),
        "units": [unit.name for unit, _ in job.work],
    }
    read: dict[str, Any] = json.loads(json.dumps(header))
    return read


def _lasting(header: Mapping[str, Any]) -> dict[str, Any]:
    """Leave out what may be different on another computer. The type of the GPU has to be the same."""
    made_with = {name: value for name, value in header["made_with"].items() if name not in CHANGING}
    if "models" in made_with:
        models = made_with["models"].items()
        made_with["models"] = {name: value for name, value in models if name not in CHANGING}
    return {**header, "made_with": made_with}


def _changing(header: Mapping[str, Any]) -> dict[str, Any]:
    made_with = header["made_with"]
    everything = {**made_with, **made_with.get("models", {})}
    return {name: value for name, value in everything.items() if name in CHANGING}


def _add(output: Path, line: Mapping[str, Any]) -> None:
    with output.open("a", encoding="utf-8") as file:
        file.write(json.dumps(line, ensure_ascii=False) + "\n")


def _lines(output: Path) -> list[Any]:
    """Read all lines that are complete. The last one is not if the job was stopped at that moment."""
    *lines, rest = output.read_text(encoding="utf-8").split("\n")
    if rest:
        log.warning("%s ends within a line, which is left out", output)
    return [json.loads(line) for line in lines]


class _Replies(Recorded):
    """Keeps only what the model wrote. Making vectors and counts again is faster than a slow disk."""

    def __init__(self, folder: Path, source: Model) -> None:
        super().__init__(folder, source)
        self._model = source

    def embed(self, texts: Sequence[str], query: bool) -> Vectors:
        return self._model.embed(texts, query)

    def count(self, texts: Sequence[str]) -> list[int]:
        return self._model.count(texts)


def _work(
    unit: Unit, case: World | History, budgets: Sequence[int], replies: Path, connect: Callable[[], Model]
) -> dict[str, Any]:
    started = monotonic()
    source = connect()
    model = _Replies(replies / unit.name, source)
    if unit.memory is Name.SUMMARY:
        _summarize_ahead(case, budgets, model)
    # The others return the same at every budget.
    limited = unit.memory not in WITHOUT_BUDGET | {Name.NONE}
    runs = {}
    for budget in budgets if limited else budgets[:1]:
        with TemporaryDirectory(prefix="memory-eval-") as folder:
            store = Path(folder) / "store"
            if isinstance(case, World):
                runs[budget] = asdict(play(case, unit.memory, store, model, budget))
            else:
                runs[budget] = asdict(quiz(case, unit.memory, store, model, budget))
    line = {
        "unit": unit.name,
        "seconds": round(monotonic() - started),
        # What the server did, without the replies that were known already.
        "prompt tokens": {part: getattr(source, part, 0) for part in ("read", "reused")},
        "runs": runs,
    }
    if isinstance(case, History):
        line["questions"] = {
            question.id: {
                "kind": question.kind,
                "known": bool(question.answer),
                "disputed": question.disputed,
                "disputed evidence": question.disputed_evidence,
            }
            for question in case.questions
        }
    return line


def _summarize_ahead(case: World | History, budgets: Sequence[int], model: Model) -> None:
    """Let the model write the summaries of all users at all budgets at the same time.

    None of them depends on another one, but the run asks for them one by one. It finds these replies then,
    and asks again for anything that turns out to be different.
    """

    def write(user: str, budget: int) -> None:
        with TemporaryDirectory(prefix="memory-eval-") as folder:
            memory = Summary(Path(folder), model, budget)
            for session in case.sessions:
                if session.user == user:
                    memory.write(session)

    users = case.users if isinstance(case, World) else (case.user,)
    chains = [(user, budget) for user in users for budget in budgets]
    with ThreadPoolExecutor(len(chains)) as pool:
        for chain in [pool.submit(write, *chain) for chain in chains]:
            chain.result()


def merge(outputs: Sequence[Path]) -> tuple[dict[str, Any], list[Any]]:
    """Put the outputs of all parts together, and return the header and the lines of the whole run.

    Refuses parts of different runs, units that are missing, and units that came twice.
    """
    headers, lines = [], []
    for output in outputs:
        header, *found = _lines(output)
        headers.append(header)
        lines += [line for line in found if "runs" in line]
        if {**_lasting(header), "part": ""} != {**_lasting(headers[0]), "part": ""}:
            raise ValueError(f"{output} and {outputs[0]} belong to different runs")
    units, count = headers[0]["units"], Counter(line["unit"] for line in lines)
    for problem, names in {
        "missing": [name for name in units if name not in count],
        "there more than once": [name for name in count if count[name] > 1],
        "not in the plan": sorted(count.keys() - set(units)),
    }.items():
        if names:
            raise ValueError(f"{len(names)} of {len(units)} units are {problem}, such as {names[0]}")
    parts = [{"part": header["part"], **_changing(header)} for header in headers]
    whole = _lasting(headers[0])
    del whole["part"]
    whole["made_with"]["parts"] = parts
    return whole, lines


def read(output: Path) -> tuple[dict[str, Any], list[Any]]:
    """Return the header and the lines of a single part, finished or not."""
    header, *lines = _lines(output)
    return header, lines


def collect(header: Mapping[str, Any], lines: Sequence[Any]) -> dict[str, Any]:
    """Turn the lines into numbers. Only histories that every memory has finished count."""
    finished: dict[tuple[str, str], dict[Name, Any]] = {}
    for line in lines:
        if "runs" in line:
            data, *case, name = line["unit"].split("/")
            finished.setdefault((data, "/".join(case)), {})[Name(name.replace("-", " "))] = line
    complete = {key: memories for key, memories in finished.items() if len(memories) == len(Name)}
    plan = header["plan"]
    planted = [
        {"tokens": length, "budget": budget, **_planted(groups, budget)}
        for length in plan["lengths"]
        for budget in plan["budgets"]
        if (groups := {case: m for (data, case), m in complete.items() if case.startswith(f"{length}/")})
    ]
    public = {
        name: [
            {"budget": budget, "memories": _public(cases, budget)}
            for budget in plan["budgets"]
            if (cases := [memories for (data, _), memories in complete.items() if data == name])
        ]
        for name in (LONGMEMEVAL, LOCOMO)
    }
    done = [line for line in lines if "runs" in line]
    read = {part: sum(line["prompt tokens"][part] for line in done) for part in ("read", "reused")}
    counts = {"units": len(header["units"]), "finished": len(done), "prompt tokens": read}
    return {**header, **counts, PLANTED: planted, **public}


def _at(line: Mapping[str, Any], budget: int) -> dict[str, Any]:
    """Return the run at a budget, or the only one of a memory that does not depend on it."""
    runs = line["runs"]
    found: dict[str, Any] = runs.get(str(budget)) or next(iter(runs.values()))
    return found


def _planted(cases: Mapping[str, Mapping[Name, Any]], budget: int) -> dict[str, Any]:
    played = {
        name: _merge(name, ((case, _at(memories[name], budget)) for case, memories in cases.items()))
        for name in Name
    }
    explain(played)
    described = describe(played)
    for memory in described.values():
        # They stay in the output. All together, they are too many for one file.
        del memory["cases"]
    return {"memories": described}


def _merge(name: Name, runs: Iterable[tuple[str, dict[str, Any]]]) -> Played:
    """Put the runs with several groups of users together."""
    merged = Played(name)
    for case, run in runs:
        merged.answers += _answers(case, run["answers"])
        merged.removals += [Removal(**removal) for removal in run["removals"]]
        for part in ("facts", "kept", "lost", "over_budget", "not_recorded"):
            getattr(merged, part).extend(run[part])
        for part in ("history_tokens", "stored_tokens", "upkeep_read", "upkeep_written"):
            setattr(merged, part, getattr(merged, part) + run[part])
    return merged


def _answers(case: str, answers: Iterable[dict[str, Any]]) -> Iterator[Answer]:
    for answer in answers:
        entry: dict[str, Any] = {
            **answer,
            "measure": Measure(answer["measure"]),
            "outcome": Outcome(answer["outcome"]),
            # Every group has the same names for its users.
            "question": f"{case}/{answer['question']}",
        }
        yield Answer(**entry)


def _public(cases: Sequence[Mapping[Name, Any]], budget: int) -> dict[str, Any]:
    return {
        name.value: count((memories[name]["questions"], _at(memories[name], budget)) for memories in cases)
        for name in Name
    }
