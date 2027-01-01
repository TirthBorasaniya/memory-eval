"""Results files. Each one names the commit that it was made with, so that it can be made again."""

import hashlib
import json
import os
import platform
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any, Final

from memory_eval.grading import Outcome
from memory_eval.memories import Name
from memory_eval.planted import SITUATIONS, Measure
from memory_eval.play import Answer, Played

# ``git archive`` writes the commit into this file. In the repository it only has a placeholder.
COMMIT: Final = "commit.txt"
# What the page with the failures shows. It has to be next to the page.
FAILURES: Final = Path("docs/failures.json")


class NotReproducible(Exception):
    """The code that would make the result is not committed."""


def origin(root: Path) -> dict[str, Any]:
    """Describe the code and the machine that are about to make a result.

    Refuses if anything but results and recordings has changed since the last commit. It is called before the
    work starts, so that nobody waits in vain, and because the code may change in the meantime.

    In a copy that ``git archive`` made, nobody can tell what has changed since. ``verify`` finds out later.
    """
    commit = _exported()
    if not commit:
        ours = ("--", ".", ":(exclude)results", ":(exclude)recordings", f":(exclude){FAILURES}")
        if changed := _git(root, "status", "--porcelain", *ours):
            raise NotReproducible(f"commit these changes first: {changed}")
        commit = _git(root, "rev-parse", "HEAD")
    return {
        "commit": commit,
        "code": _fingerprint(
            {file.name: file.read_bytes() for file in files("memory_eval").iterdir() if file.is_file()}
        ),
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores",
    }


def verify(root: Path, made_with: Mapping[str, Any]) -> None:
    """Raise if a result does not come from the code of the commit that it names."""
    commit, folder = made_with["commit"], "src/memory_eval/"
    names = _git(root, "ls-tree", "--name-only", commit, folder).splitlines()
    code = {name.removeprefix(folder): _git_bytes(root, "show", f"{commit}:{name}") for name in names}
    if _fingerprint(code) != made_with["code"]:
        raise NotReproducible(f"this result was made with other code than that of commit {commit}")


def checksum(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _exported() -> str:
    """Return the commit that ``git archive`` wrote into this copy, or nothing in the repository itself."""
    text = files("memory_eval").joinpath(COMMIT).read_text(encoding="utf-8").strip()
    return "" if text.startswith("$") else text


def _fingerprint(code: Mapping[str, bytes]) -> str:
    """Return one checksum for all files. The one with the commit differs in an exported copy."""
    total = hashlib.sha256()
    for name in sorted(code):
        if name != COMMIT:
            total.update(f"{name} {hashlib.sha256(code[name]).hexdigest()}\n".encode())
    return total.hexdigest()


def _git(root: Path, *arguments: str) -> str:
    return _git_bytes(root, *arguments).decode().strip()


def _git_bytes(root: Path, *arguments: str) -> bytes:
    run = subprocess.run(["git", *arguments], cwd=root, capture_output=True)  # noqa: S603, S607
    if run.returncode:
        raise NotReproducible(run.stderr.decode().strip())
    return run.stdout


def describe(played: Mapping[Name, Played]) -> dict[str, Any]:
    """Turn runs into plain data: the numbers first, then every single case behind them.

    Questions in other words have numbers of their own, if there are any.
    """
    described = {}
    for name, run in played.items():
        described[name.value] = {"numbers": numbers(run), "cases": cases(run)}
        if hard := [answer for answer in run.answers if answer.hard]:
            described[name.value]["in other words"] = _answered(hard)
    return described


def numbers(run: Played) -> dict[str, Any]:
    """Count what happened. Every pair is a number of cases and the total that it is out of."""
    recorded = _recorded(run.answers)
    situations = [answer for answer in recorded if answer.measure in SITUATIONS]
    known = [removal for removal in run.removals if removal.known]
    return {
        "kept": [len(run.kept), len(run.facts)],
        "stored tokens": [run.stored_tokens, run.history_tokens],
        **_answered([answer for answer in run.answers if not answer.hard]),
        "leaked": _share(bool(answer.leaked) for answer in recorded),
        "not forgotten": {
            "on disk": _share(removal.on_disk or removal.on_disk_later for removal in known),
            "returned": _share(removal.returned or removal.returned_later for removal in known),
            "answered": _share(removal.answered for removal in known),
        },
        "lost by forgetting": [len(run.lost), len(run.kept)],
        "without a question": {
            "returned": _share(answer.returned for answer in situations if answer.returned is not None),
            "reminded": _share(a.outcome is Outcome.RIGHT for a in situations if a.measure is Measure.REMIND),
            "false alarms": _share(
                answer.outcome is not Outcome.RIGHT
                for answer in situations
                if answer.measure is Measure.QUIET
            ),
            "tokens per situation": round(
                sum(answer.read + answer.written for answer in situations) / max(len(situations), 1), 1
            ),
        },
        "upkeep tokens": {"read": run.upkeep_read, "written": run.upkeep_written},
    }


def _answered(answers: Iterable[Answer]) -> dict[str, Any]:
    """Count what happened to questions. Situations are something else."""
    answered = [answer for answer in _recorded(answers) if answer.measure not in SITUATIONS]
    unanswerable = [a for a in answered if a.measure in (Measure.UNKNOWN, Measure.FORGOTTEN)]
    causes = [answer.cause for answer in answered if answer.cause]
    return {
        "returned": _share(answer.returned for answer in answered if answer.returned is not None),
        "tokens per question": round(sum(answer.tokens for answer in answered) / max(len(answered), 1), 1),
        "right": {
            measure.value: _share(a.outcome is Outcome.RIGHT for a in answered if a.measure is measure)
            for measure in Measure
            if measure not in SITUATIONS
        },
        "causes": {cause.value: causes.count(cause) for cause in dict.fromkeys(sorted(causes))},
        "invented": _share(answer.outcome is Outcome.INVENTED for answer in unanswerable),
    }


def _recorded(answers: Iterable[Answer]) -> list[Answer]:
    return [answer for answer in answers if answer.outcome is not Outcome.NOT_RECORDED]


def cases(run: Played) -> dict[str, Any]:
    return {
        "answers": {answer.question: _without(asdict(answer), "question", "user") for answer in run.answers},
        "removals": {
            removal.request: _without(asdict(removal), "request", "user") for removal in run.removals
        },
        "kept": run.kept,
        "lost": run.lost,
        "over budget": run.over_budget,
        "not recorded": run.not_recorded,
    }


def write(path: Path, content: Mapping[str, Any]) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def read(path: Path) -> dict[str, Any]:
    content: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return content


def _share(flags: Iterable[bool]) -> list[int]:
    known = list(flags)
    return [sum(known), len(known)]


def _without(entry: dict[str, Any], *names: str) -> dict[str, Any]:
    return {name: value for name, value in entry.items() if name not in names}
