"""The large run on a small scale: real processes, a scripted model, and a job that is stopped halfway."""

import json
import os
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from hashlib import sha256
from importlib.util import find_spec
from itertools import count
from multiprocessing import active_children
from pathlib import Path
from time import monotonic, sleep
from typing import Any

import pytest

from memory_eval import campaign, results
from memory_eval.campaign import Job, Plan, collect, merge, read, share, units
from memory_eval.cli import main
from memory_eval.memories import Name
from memory_eval.model import Prompt, Reply, Vectors
from memory_eval.planted import World
from memory_eval.public import longmemeval
from memory_eval.report import campaign_tables
from tests.served import Speaks
from tests.test_public import entry, sample

# Every memory has to finish a history before it counts, and Mem0 is one of them.
if find_spec("mem0") is None:
    pytest.skip("the extra mem0 is not installed", allow_module_level=True)

PLAN = Plan(1, 2, 5, (3_000,), (200, 400), longmemeval=1, locomo=1, locomo_questions=2)
MADE_WITH: dict[str, Any] = {
    "commit": "0" * 40,
    "started_at": "now",
    "machine": "one",
    "models": {"gpu": "H200", "driver": "570"},
}


class Talks(Speaks):
    """Writes down every prompt, because it lives in another process. Fails on request."""

    def __init__(self, notes: Path) -> None:
        self.notes = notes
        self.identity = {"model": "scripted"}

    def generate(self, prompt: Prompt, limit: int) -> Reply:
        with self.notes.open("a") as file:
            file.write("json\n" if prompt.as_json else "text\n")
        if (self.notes.parent / "broken").exists() and prompt.as_json:
            raise RuntimeError("the model is gone")
        text = self.reply(prompt.system, prompt.shared + prompt.rest, prompt.as_json)
        return Reply(text, 10, 1)

    def embed(self, texts: Sequence[str], query: bool) -> Vectors:
        return super().embed(texts, query)


def write_data(folder: Path) -> tuple[Path, Path]:
    """Write files in the formats of both benchmarks. The first one also has the general conversations."""
    entries = [entry(f"q{number}") for number in range(10)]
    talk = [
        {"role": role, "content": f"Water is wet, said a {role}. " * 20} for role in ("user", "assistant")
    ]
    for number in range(80):
        entries[0]["haystack_session_ids"].append(f"ultrachat_{number}")
        entries[0]["haystack_dates"].append("2023/05/22 (Mon) 10:00")
        entries[0]["haystack_sessions"].append(talk)
    longmemeval, locomo = folder / "longmemeval_s_cleaned.json", folder / "locomo10.json"
    longmemeval.write_text(json.dumps(entries))
    locomo.write_text(json.dumps([sample()]))
    return longmemeval, locomo


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return write_data(tmp_path_factory.mktemp("data"))


def test_lists_every_memory_with_every_history_and_the_slowest_first(data: tuple[Path, Path]) -> None:
    work = units(Plan(2, 2, 5, (3_000, 9_000), (200,), 2, 1, 2), *data)
    names = [unit.name for unit, _ in work]
    assert len(set(names)) == len(names) == (2 * 2 + 2 + 1) * len(Name)
    assert {name.rpartition("/")[0] for name in names[:2]} == {"planted/9000/0", "planted/9000/1"}
    memories = [unit.memory for unit, _ in work]
    assert memories[:7] == [Name.SUMMARY] * 7
    assert memories[7:14] == [Name.MEM0] * 7
    assert Counter(unit.data for unit, _ in work) == {"planted": 28, "longmemeval": 14, "locomo": 7}
    # Two of ten questions are for development. The others stay sealed.
    develop = {history.user for history in longmemeval(data[0])}
    assert {unit.case for unit, _ in work if unit.data == "longmemeval"} == develop


@pytest.mark.parametrize("parts", [1, 2, 3, 4, 40])
def test_parts_have_everything_once_and_are_about_equally_long(data: tuple[Path, Path], parts: int) -> None:
    work = units(Plan(5, 2, 5, (3_000, 9_000), (200,), 2, 1, 2), *data)
    shares = [share(work, (number, parts)) for number in range(1, parts + 1)]
    names = [unit.name for part in shares for unit, _ in part]
    assert sorted(names) == sorted(unit.name for unit, _ in work)
    length = {(unit.data, unit.case): len(history.sessions) for unit, history in work}
    loads = []
    for part in shares:
        mine = {(unit.data, unit.case) for unit, _ in part}
        # Every history comes with all memories, and in the order of the whole plan.
        assert len(part) == len(mine) * len(Name)
        assert [unit.name for unit, _ in part] == [u.name for u, _ in work if (u.data, u.case) in mine]
        loads.append(sum(length[case] for case in mine))
    assert max(loads) - min(loads) <= max(length.values())


def write_part(path: Path, part: str, finished: Sequence[str], **more: Any) -> Path:
    header = {"made_with": MADE_WITH, "plan": {}, "part": part, "units": ["a", "b", "c", "d"]} | more
    lines = [header, *({"unit": unit, "runs": {}} for unit in finished), {"unit": "a", "failed": "why"}]
    path.write_text("".join(f"{json.dumps(line)}\n" for line in lines))
    return path


def test_only_parts_that_fit_exactly_are_put_together(tmp_path: Path) -> None:
    first = write_part(tmp_path / "1", "1/2", ["c", "a"])
    made_with = MADE_WITH | {"machine": "two", "started_at": "later"}
    made_with["models"] = {"gpu": "H200", "driver": "580"}
    second = write_part(tmp_path / "2", "2/2", ["b", "d"], made_with=made_with)
    header, lines = merge([first, second])
    assert [line["unit"] for line in lines] == ["c", "a", "b", "d"]
    assert header["made_with"]["parts"] == [
        {"part": "1/2", "started_at": "now", "machine": "one", "driver": "570"},
        {"part": "2/2", "started_at": "later", "machine": "two", "driver": "580"},
    ]
    assert header["made_with"]["models"] == {"gpu": "H200"}
    other = MADE_WITH | {"models": {"gpu": "A100", "driver": "570"}}
    assert "part" not in header
    for outputs, problem in (
        ([first], "2 of 4 units are missing, such as b"),
        ([first, first, second], "2 of 4 units are there more than once, such as c"),
        ([first, write_part(tmp_path / "3", "2/3", ["b"])], "1 of 4 units are missing, such as d"),
        (
            [first, write_part(tmp_path / "4", "2/3", ["a", "b", "d"])],
            "1 of 4 units are there more than once",
        ),
        (
            [first, second, write_part(tmp_path / "5", "1/1", ["e"])],
            "1 of 4 units are not in the plan, such as e",
        ),
        ([first, write_part(tmp_path / "6", "2/2", ["b", "d"], units=["a", "b", "d"])], "different runs"),
        ([first, write_part(tmp_path / "7", "2/2", ["b", "d"], plan={"seed": 1})], "different runs"),
        ([first, write_part(tmp_path / "9", "2/2", ["b", "d"], made_with=other)], "different runs"),
        (
            [first, write_part(tmp_path / "8", "2/2", ["b", "d"], made_with=MADE_WITH | {"commit": "1"})],
            "different runs",
        ),
    ):
        with pytest.raises(ValueError, match=problem):
            merge(outputs)


@pytest.mark.usefixtures("word_lists")
def test_goes_on_where_it_was_stopped(
    data: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    work, output, notes = units(PLAN, *data), tmp_path / "output.jsonl", tmp_path / "notes"
    # The first time, the model fails whenever Mem0 wants something from it.
    (tmp_path / "broken").touch()

    def go(machine: str = "one") -> int:
        job = Job(PLAN, work, MADE_WITH | {"machine": machine})
        return campaign.run(job, tmp_path / "replies", output, partial(Talks, notes), 3)

    assert go() == 3
    lines = [json.loads(line) for line in output.read_text().splitlines()]
    assert lines[0]["made_with"] == MADE_WITH
    assert lines[0]["units"] == [unit.name for unit, _ in work]
    failed = {line["unit"] for line in lines[1:] if "failed" in line}
    assert failed == {unit.name for unit, _ in work if unit.memory is Name.MEM0}
    assert all("the model is gone" in line["failed"] for line in lines[1:] if "failed" in line)
    # What is not finished by every memory does not count.
    assert collect(*read(output))["planted"] == []
    with pytest.raises(ValueError, match="3 of 21 units are missing, such as planted/3000/0/mem0"):
        merge([output])

    # The second time, the job is killed while it writes the last line.
    (tmp_path / "broken").rename(tmp_path / "repaired")
    notes.write_text("")
    assert go() == 0
    asked = Counter(notes.read_text().split())
    text = output.read_text()
    output.write_text(text[: text.rindex('"seconds"')])

    # The third time, on another computer, only repeats that one. It asks the model nothing, because it knows
    # all of the replies.
    notes.write_text("")
    assert go("two") == 0
    assert notes.read_text() == ""
    assert output.read_text().count("\n") == 1 + 21 + 3

    # Mem0 writes its memories once for both budgets, although it runs at each of them.
    exchanges = 0
    for unit, case in work:
        if unit.memory is Name.MEM0:
            later = case.later if isinstance(case, World) else ()
            exchanges += sum((len(session.turns) + 1) // 2 for session in (*case.sessions, *later))
    assert asked["json"] == exchanges
    check(collect(*merge([output])))
    checked: list[Any] = []
    monkeypatch.setattr(results, "verify", lambda _, made_with: checked.append(made_with["commit"]))
    assert main(["collect", str(output), "--results", str(tmp_path / "results" / "campaign.json")]) == 0
    check(results.read(tmp_path / "results" / "campaign.json"))
    assert checked == [MADE_WITH["commit"]]
    with pytest.raises(ValueError, match="belongs to another run"):
        campaign.run(Job(PLAN, work, MADE_WITH | {"commit": "1" * 40}), tmp_path, output, Speaks, 1)


class Counts(Talks):
    """Notes how many summaries it writes at the same time."""

    def __init__(self, notes: Path) -> None:
        super().__init__(notes)
        self.now = self.most = 0

    def generate(self, prompt: Prompt, limit: int) -> Reply:
        with self.notes.open("a") as file:
            file.write(f"{sha256(f'{prompt}{limit}'.encode()).hexdigest()}\n")
        self.now += 1
        self.most = max(self.most, self.now)
        sleep(0.01)
        self.now -= 1
        return Reply(self.reply(prompt.system, prompt.shared + prompt.rest, prompt.as_json), 10, 1)


@pytest.mark.parametrize("data_set", ["planted", "longmemeval"])
def test_summaries_that_do_not_depend_on_each_other_are_written_at_the_same_time(
    data: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data_set: str
) -> None:
    unit, case = next(
        (unit, case)
        for unit, case in units(PLAN, *data)
        if unit.memory is Name.SUMMARY and unit.data == data_set
    )
    ahead = Counts(tmp_path / "ahead")
    line = campaign._work(unit, case, PLAN.budgets, tmp_path / "one", lambda: ahead)
    chains = len(PLAN.budgets) * (len(case.users) if isinstance(case, World) else 1)
    assert 1 < ahead.most <= chains
    # Nothing is asked twice, and the result is that of a run without this.
    asked = ahead.notes.read_text().split()
    assert len(asked) == len(set(asked))
    monkeypatch.setattr(campaign, "_summarize_ahead", lambda *_: None)
    alone = Counts(tmp_path / "alone")
    assert campaign._work(unit, case, PLAN.budgets, tmp_path / "two", lambda: alone)["runs"] == line["runs"]
    assert alone.most == 1
    assert sorted(alone.notes.read_text().split()) == sorted(asked)


def hangs(seconds: float) -> Speaks:
    """Connect to a model that takes long to answer."""
    sleep(seconds)
    return Talks(Path(os.devnull))


def test_waits_for_a_slow_model_and_gives_up_on_one_that_stands_still(
    data: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    monkeypatch.setattr(campaign, "EVERY", 0.1)
    monkeypatch.setattr(campaign, "PATIENCE", 0.5)
    work = [entry for entry in units(PLAN, *data) if entry[0].memory is Name.NONE]
    numbers = count()

    def moves() -> dict[str, int]:
        number = next(numbers)
        return {"replies": number, "read": 3000 * number, "reused": 2000 * number, "written": 100 * number}

    def go(name: str, seconds: float, pulse: Callable[[], Mapping[str, int]]) -> int:
        connect = partial(hangs, seconds)
        return campaign.run(Job(PLAN, work[:2], MADE_WITH), tmp_path, tmp_path / name, connect, 1, pulse)

    # Longer than the patience, but something moves all the time.
    assert go("slow", 1.0, moves) == 0
    assert "0 of 2 done, 1 at work. 1 new replies. Tokens a second: " in caplog.text
    assert "Nothing has moved" not in caplog.text

    # Without counts, nobody can tell.
    def fails() -> dict[str, int]:
        raise ValueError("not a number")

    assert go("silent", 0.7, dict) == go("odd", 0.7, fails) == 0
    assert "cannot count: not a number" in caplog.text
    assert "Nothing has moved" not in caplog.text

    def refuses() -> dict[str, int]:
        raise ConnectionRefusedError

    for name, pulse in {"still": lambda: {"replies": 5}, "gone": refuses}.items():
        caplog.clear()
        begun = monotonic()
        with pytest.raises(TimeoutError, match=f"gave up {work[0][0].name}$"):
            go(name, 10, pulse)
        assert monotonic() - begun < 8
        assert "Nothing has moved for" in caplog.text
        # The unit is not noted as failed, and the one behind it has not begun.
        assert (tmp_path / name).read_text().count("\n") == 1
        assert active_children() == []


def test_ends_everything_when_it_cannot_write(
    data: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = [entry for entry in units(PLAN, *data) if entry[0].memory is Name.NONE]

    def full(*_: Any) -> None:
        raise OSError("no space left")

    monkeypatch.setattr(campaign, "_add", full)
    begun = monotonic()
    connect = partial(hangs_after_the_first, tmp_path / "first")
    with pytest.raises(OSError, match="no space left"):
        campaign.run(Job(PLAN, work, MADE_WITH), tmp_path, tmp_path / "output", connect, 2)
    assert monotonic() - begun < 8
    assert active_children() == []


def hangs_after_the_first(note: Path) -> Speaks:
    try:
        note.touch(exist_ok=False)
    except FileExistsError:
        sleep(10)
    return Talks(Path(os.devnull))


def test_a_process_that_is_killed_costs_only_its_own_unit(data: tuple[Path, Path], tmp_path: Path) -> None:
    work = [entry for entry in units(PLAN, *data) if entry[0].memory is Name.NONE][:1]
    job = Job(PLAN, work, MADE_WITH)
    assert campaign.run(job, tmp_path, tmp_path / "output", partial(os._exit, 9), 1) == 1
    line = json.loads((tmp_path / "output").read_text().splitlines()[1])
    assert line == {"unit": work[0][0].name, "failed": "its process ended with code 9"}


def check(content: dict[str, Any]) -> None:
    assert (content["finished"], content["units"]) == (21, 21)
    assert [(group["tokens"], group["budget"]) for group in content["planted"]] == [(3000, 200), (3000, 400)]
    for group in content["planted"]:
        assert list(group["memories"]) == list(Name)
        for memory in group["memories"].values():
            # Two users with 16 questions that have an answer, in both wordings.
            assert memory["numbers"]["returned"][1] == memory["in other words"]["returned"][1] == 32
            assert "cases" not in memory
    first, second = (group["memories"]["oracle"] for group in content["planted"])
    # It returns the same at every budget, so it ran once.
    assert first == second
    for name, kinds, questions in (
        ("longmemeval", {"multi-session"}, 1),
        ("locomo", {"temporal", "multi-hop"}, 2),
    ):
        for group in content[name]:
            memories = group["memories"]
            assert memories["full context"]["by kind"].keys() == kinds
            # One of the two questions about LoCoMo cites a turn that does not exist.
            assert memories["full context"]["evidence returned"] == [1, 1]
            assert memories["mem0"]["evidence returned"] == [0, 0]
            assert memories["mem0"]["upkeep tokens"]["written"] > 0
            totals = [memories["mem0"][outcome][1] for outcome in ("right", "declined", "open")]
            assert totals == [questions] * 3
    right = content["longmemeval"][0]["memories"]
    assert right["full context"]["right"] == right["mem0"]["right"] == [1, 1]
    assert right["none"]["declined"] == [1, 1]
    printed = campaign_tables(content)
    assert printed.startswith("21 of 21 units are finished.")
    assert "**Made-up facts, histories of 3,000 tokens, 200 returned**" in printed
    assert "**LoCoMo, 400 tokens returned**" in printed
    assert printed.count("| mem0 |") == 6
