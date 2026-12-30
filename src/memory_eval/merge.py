"""Puts the results of all parts of a run together and packs them.

    python3 merge.py campaign-full-*.jsonl

A cluster may have nothing but an old Python. So this file works on its own, with any version since 3.8.
"""

from __future__ import annotations

import json
import re
import sys
import tarfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# What may differ between the jobs that share a run, and what says which part of it a job has done.
CHANGING = ("started_at", "machine", "driver")
OWN = ("part", "mine")


def read(output: Path) -> tuple[dict[str, Any], list[str]]:
    """Return the header and all lines after it, without one that was still being written."""
    first, *lines = output.read_text(encoding="utf-8").split("\n")[:-1]
    return json.loads(first), lines


def earlier(output: Path, header: Mapping[str, Any]) -> tuple[Mapping[str, Any], list[str]]:
    """Return the header and the lines of an earlier job, or this header if there was none.

    Refuses to mix two runs in one file.
    """
    if not output.exists():
        return header, []
    before, lines = read(output)
    if lasting(before) != lasting(header):
        raise ValueError(f"{output} belongs to another run, so move it away or choose another file")
    return before, lines


def begin(output: Path, header: Mapping[str, Any], lines: Sequence[str]) -> None:
    """Write a header, and the lines that are known already.

    An old file stays until the new one is complete, because a job can be stopped at any moment.
    """
    new = output.with_name(f"{output.name}.new")
    new.write_text("\n".join([json.dumps(header, ensure_ascii=False), *lines, ""]), encoding="utf-8")
    new.replace(output)


def lasting(header: Mapping[str, Any]) -> dict[str, Any]:
    """Leave out what may be different on another computer. The type of the GPU has to be the same."""
    made_with = {name: value for name, value in header["made_with"].items() if name not in CHANGING}
    if "models" in made_with:
        models = made_with["models"].items()
        made_with["models"] = {name: value for name, value in models if name not in CHANGING}
    return {**header, "made_with": made_with}


def merge(outputs: Sequence[Path]) -> tuple[dict[str, Any], list[str]]:
    """Return the header and the finished lines of the whole run, in the order of the plan.

    Refuses a part that is missing or not finished, a unit that came twice, and parts of different runs.
    """
    headers: list[dict[str, Any]] = []
    found: dict[str, str] = {}
    for output in outputs:
        header, lines = read(output)
        headers.append(header)
        if _common(header) != _common(headers[0]):
            raise ValueError(f"{output} and {outputs[0]} belong to different runs")
        for line in lines:
            entry = json.loads(line)
            if "runs" in entry:
                if entry["unit"] in found:
                    raise ValueError(f"{entry['unit']} is there more than once")
                found[entry["unit"]] = line
    problems = []
    given = {header["part"] for header in headers}
    for total in sorted({part.split("/")[1] for part in given}):
        numbers = range(1, int(total) + 1)
        problems += [f"part {n}/{total} is not there" for n in numbers if f"{n}/{total}" not in given]
    for header in headers:
        if left := [unit for unit in header["mine"] if unit not in found]:
            problems.append(f"part {header['part']} has {len(left)} units left, such as {left[0]}")
    units = headers[0]["units"]
    if not problems and found.keys() != set(units):
        problems.append(f"{len(found)} units were found, but the plan has {len(units)} others")
    if problems:
        raise ValueError(", ".join(problems))
    whole = {**lasting(headers[0]), "part": "1/1", "mine": units}
    # Something that was merged before knows its parts already.
    whole["made_with"]["parts"] = [
        part
        for header in headers
        for part in header["made_with"].get("parts") or [{"part": header["part"], **_changing(header)}]
    ]
    return whole, [found[unit] for unit in units]


def _common(header: Mapping[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in lasting(header).items() if name not in OWN}


def _changing(header: Mapping[str, Any]) -> dict[str, Any]:
    made_with = header["made_with"]
    everything = {**made_with, **made_with.get("models", {})}
    return {name: value for name, value in everything.items() if name in CHANGING}


def main(arguments: Sequence[str]) -> int:
    outputs = [Path(argument) for argument in arguments]
    if not outputs:
        print(__doc__)
        return 1
    try:
        header, lines = merge(outputs)
    except (OSError, ValueError) as problem:
        print(f"Not merged: {problem}.", file=sys.stderr)
        return 1
    folder, plan = outputs[0].parent, re.sub(r"^campaign-|-\d+of\d+$", "", outputs[0].stem)
    whole, packed = folder / f"results-{plan}.jsonl", folder / f"results-{plan}.tar.gz"
    begin(whole, header, lines)
    with tarfile.open(packed, "w:gz") as archive:
        for file in (whole, *sorted(folder.glob("memory-eval-*.log"))):
            archive.add(file, file.name)
    size = packed.stat().st_size / 1e6
    print(f"All {len(lines)} units are there, once each. Download {packed.resolve()} ({size:.1f} MB).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
