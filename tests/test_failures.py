"""The cases for the page: where they come from, what they say, and that they have no text of a benchmark."""

import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, replace
from functools import cached_property
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from memory_eval import failures
from memory_eval.campaign import Plan, worlds
from memory_eval.failures import Stage, chosen, collect, large, ranges, small, stage, write
from memory_eval.grading import Outcome
from memory_eval.memories import Name, build
from memory_eval.model import Recorded
from memory_eval.planted import LATE, plant
from memory_eval.play import play
from memory_eval.runs import SMALL, run
from tests.scripted import Scripted
from tests.test_public import write_data

BUDGET = 150
PLAN = Plan(worlds=2, users=2, seed=5, lengths=(3_000, 6_000), budgets=(BUDGET,))
# What the conversations that fill up the histories are about.
FILLER = "Water is wet"


class Finished:
    """The output of a large run on a small scale. Mem0 is there in name only, with what the summary did."""

    def __init__(self, folder: Path) -> None:
        self.longmemeval, _ = write_data(folder)
        # Half as long, so that a search can return some of it.
        text = self.longmemeval.read_text()
        for role in ("user", "assistant"):
            text = text.replace(f"{FILLER}, said a {role}. " * 2, f"{FILLER}, said a {role}. ")
        self.longmemeval.write_text(text)
        self.worlds = dict(worlds(PLAN, self.longmemeval))
        self.runs: dict[str, dict[str, Any]] = {}
        for case, world in self.worlds.items():
            for name in Name:
                played = Name.SUMMARY if name is Name.MEM0 else name
                done = play(world, played, folder / case / name, Scripted(world), BUDGET)
                unit = f"planted/{case}/{name.replace(' ', '-')}"
                self.runs[unit] = json.loads(json.dumps(asdict(done)))

    @cached_property
    def content(self) -> dict[str, Any]:
        return self.collect()

    def collect(self, **changed: dict[str, Any]) -> dict[str, Any]:
        """Collect the cases after one of the runs was ``changed``."""
        runs = {**self.runs, **{f"planted/{unit}": run for unit, run in changed.items()}}
        lines = [json.dumps({"unit": unit, "runs": {str(BUDGET): run}}) for unit, run in runs.items()]
        header = json.loads(json.dumps({"plan": asdict(PLAN)}))
        groups = large(header, lines, self.longmemeval, Scripted(plant(1, 1)))
        content: dict[str, Any] = json.loads(json.dumps(collect(groups)))
        return content

    def change(self, unit: str, **values: Any) -> tuple[dict[str, Any], str]:
        """Return a run with other ``values`` for its first wrong answer, and the name of the question."""
        changed = json.loads(json.dumps(self.runs[f"planted/{unit}"]))
        wrong = next(answer for answer in changed["answers"] if answer["outcome"] != Outcome.RIGHT)
        wrong.update(values)
        return changed, wrong["question"]


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Finished]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(failures, "BUDGET", BUDGET)
        yield Finished(tmp_path_factory.mktemp("finished"))


def read(content: dict[str, Any]) -> Iterator[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]:
    """Return every case with its user and its question, as the page reads them."""
    for user in content["users"]:
        for row in user["cases"]:
            case = dict(zip(content["columns"]["cases"], row, strict=True))
            case["memory"] = content["memories"][case["memory"]]
            case["tokens of history"] = content["settings"][case["setting"]]["tokens"]
            case["outcome"] = content["outcomes"][case["outcome"]]
            case["stage"] = content["stages"][case["stage"]]
            question = zip(content["columns"]["questions"], user["questions"][case["question"]], strict=True)
            yield user, dict(question), case


def places(text: str) -> list[int]:
    pairs = [part.split("-") for part in text.split()]
    return [place for pair in pairs for place in range(int(pair[0]), int(pair[-1]) + 1)]


def test_has_every_wrong_answer_once(finished: Finished) -> None:
    content = finished.content
    assert [setting["budget"] for setting in content["settings"]] == [BUDGET, BUDGET]
    lengths = dict(
        zip((setting["tokens"] for setting in content["settings"]), sorted(PLAN.lengths), strict=True)
    )
    found = Counter(
        (lengths[case["tokens of history"]], user["name"], question["id"], case["memory"], case["outcome"])
        for user, question, case in read(content)
    )
    wrong: Counter[Any] = Counter()
    for unit, played in finished.runs.items():
        _, length, number, name = unit.split("/")
        for answer in played["answers"] if name != Name.NONE else ():
            user, _, question = answer["question"].partition("/")
            if answer["outcome"] != Outcome.RIGHT:
                key = int(length), f"large/{number}/{user}", question, name.replace("-", " ")
                wrong[*key, answer["outcome"]] += 1
    assert found == wrong
    assert {case["stage"] for *_, case in read(content)} >= {"not stored", "not returned"}


def test_has_nothing_of_the_filler_but_its_size(finished: Finished) -> None:
    content = finished.content
    assert FILLER in str(finished.worlds)
    assert FILLER not in json.dumps(content)
    for number in range(PLAN.worlds):
        for name in ("u01", "u02"):
            user = next(user for user in content["users"] if user["name"] == f"large/{number}/{name}")
            # The shorter history comes first. Both have the same made-up conversations.
            for length, mixed in zip(sorted(PLAN.lengths), user["mixed in"], strict=True):
                sessions = [s for s in finished.worlds[f"{length}/{number}"].sessions if s.user == name]
                assert mixed == sum(FILLER in session.turns[0].text for session in sessions) > 0
                assert len(user["talks"]) == len(sessions) - mixed
    assert any(case["others"] for *_, case in read(content))


def test_names_the_lines_that_a_search_returns(finished: Finished, tmp_path: Path) -> None:
    content = finished.content
    world = finished.worlds["6000/1"]
    memory = build(Name.KEYWORD, tmp_path / "store", Scripted(world), BUDGET, world)
    for session in world.sessions:
        memory.write(session)
    questions = {question.id: question for question in world.questions}
    checked = 0
    for user, question, case in read(content):
        asked = questions.get(f"{user['name'].split('/')[2]}/{question['id']}")
        longest = case["setting"] == 1 and user["name"].startswith("large/1/")
        if not longest or case["memory"] != Name.KEYWORD or asked is None or asked.measure in LATE:
            continue
        texts = [content["texts"][place] for _, *said in user["talks"] for place in said]
        returned = memory.recall(asked.user, asked.text)
        lines = [texts[place] for place in places(case["lines"])]
        assert all(f": {line}" in returned for line in lines)
        assert len(lines) + case["others"] == returned.count("2026-")
        checked += 1
    assert checked > 5


def test_leaves_out_an_answer_with_words_that_only_the_filler_has(finished: Finished) -> None:
    unit = "3000/0/summary"
    for text, shown in (("water", False), ("Mount Nowhere", True)):
        changed, wrong = finished.change(unit, text=text)
        content = finished.collect(**{unit: changed})
        answers = [
            case["answer"]
            for user, question, case in read(content)
            if f"{user['name']}/{question['id']}" == f"large/0/{wrong}"
            and (case["memory"], case["setting"]) == (Name.SUMMARY, 0)
        ]
        assert [answer is not None and content["texts"][answer] for answer in answers] == [shown and text]


def test_says_if_a_repeated_search_returns_something_else(finished: Finished) -> None:
    assert not any(case["again"] for *_, case in read(finished.content))
    unit = "3000/0/keyword"
    changed, wrong = finished.change(unit, tokens=7)
    before = next(
        answer for answer in finished.runs[f"planted/{unit}"]["answers"] if answer["question"] == wrong
    )
    found = [case for *_, case in read(finished.collect(**{unit: changed})) if case["again"]]
    assert [(case["tokens"], case["again"]) for case in found] == [(7, before["tokens"])]
    changed, _ = finished.change(unit, returned=True)
    with pytest.raises(ValueError, match=r"^keyword finds other values in 3000/0 than in the run$"):
        finished.collect(**{unit: changed})


# Importing it here would be too early to switch off its telemetry.
@pytest.mark.skipif(find_spec("mem0") is None, reason="the extra mem0 is not installed")
# Its packages leave connections to their databases open.
@pytest.mark.filterwarnings("default")
@pytest.mark.usefixtures("word_lists")
def test_shows_the_stores_of_the_small_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    settings = replace(SMALL, users=1)
    monkeypatch.setattr(failures, "SMALL", settings)
    source = Scripted(settings.world())
    accepted = run(settings, Recorded(tmp_path, source), {Name.MEM0: Recorded(tmp_path / Name.MEM0, source)})
    recordings = Recorded(tmp_path), Recorded(tmp_path / Name.MEM0)
    content = json.loads(json.dumps(collect([small(accepted, *recordings)])))
    (user,) = content["users"]
    (before, after) = (content["texts"][place] for place in user["stores"][0]["mem0"])
    # The value of each request was in the store, and is not there any more.
    assert all(value in before and value not in after for _, _, value in user["requests"])
    found = [(question, case) for _, question, case in read(content) if case["memory"] == Name.MEM0]
    assert found
    for question, case in found:
        store = (after if question["id"].split("/")[1] in LATE else before).split("\n")
        returned = [store[place] for place in places(case["lines"])]
        complete = all(any(value in line for line in returned) for value in question["expected"])
        assert complete is (case["stage"] not in ("not stored", "not returned"))
    accepted["memories"]["vector"]["cases"]["kept"].pop()
    with pytest.raises(ValueError, match=r"^the recordings do not give the accepted results$"):
        small(accepted, *recordings)


@pytest.mark.parametrize(
    ("outcome", "stored", "returned", "with_oracle", "expected"),
    [
        (Outcome.DECLINED, False, False, Outcome.RIGHT, Stage.NOT_STORED),
        (Outcome.OUTDATED, True, False, Outcome.RIGHT, Stage.NOT_RETURNED),
        (Outcome.SILENT, True, True, Outcome.RIGHT, Stage.MISREAD),
        (Outcome.WRONG, True, True, Outcome.WRONG, Stage.MODEL),
        # Questions and situations without an answer.
        (Outcome.NOT_FORGOTTEN, None, None, Outcome.RIGHT, Stage.NOT_DELETED),
        (Outcome.INVENTED, None, None, Outcome.RIGHT, Stage.MISREAD),
        (Outcome.FALSE_ALARM, None, None, Outcome.RIGHT, Stage.MISREAD),
        (Outcome.FALSE_ALARM, None, None, Outcome.FALSE_ALARM, Stage.MODEL),
    ],
)
def test_names_the_first_step_that_failed(
    outcome: Outcome, stored: bool | None, returned: bool | None, with_oracle: Outcome, expected: Stage
) -> None:
    answer = {"question": "u01/a/b", "outcome": outcome.value, "stored": stored, "returned": returned}
    assert stage(answer, with_oracle) is expected


@pytest.mark.parametrize("outcome", [Outcome.RIGHT, Outcome.LEAKED, Outcome.NOT_RECORDED])
def test_has_no_step_for_anything_else(outcome: Outcome) -> None:
    with pytest.raises(ValueError, match=f"^u01/a/b is {outcome}, "):
        stage({"question": "u01/a/b", "outcome": outcome, "stored": None}, Outcome.RIGHT)


LINES = st.lists(st.text("ab\n", min_size=1).filter(lambda text: text.strip("\n") == text), max_size=8)


@given(LINES, st.data())
def test_finds_the_lines_that_a_text_consists_of(lines: list[str], data: st.DataObject) -> None:
    # Different ones, because a text does not say which of two equal lines it has.
    lines = [f"{number} {line}" for number, line in enumerate(lines)]
    some = [place for place in range(len(lines)) if data.draw(st.booleans())]
    text = "\n".join(lines[place] for place in some)
    assert chosen(lines, text) == some
    assert places(ranges(some)) == some
    with pytest.raises(ValueError, match=r"^a memory returned something that is not in its store$"):
        chosen(lines, f"{text}\nelse")


def test_writes_a_line_for_each_text_and_each_user(tmp_path: Path, finished: Finished) -> None:
    content = finished.content
    write(tmp_path / "docs" / "failures.json", content)
    text = (tmp_path / "docs" / "failures.json").read_text()
    assert json.loads(text) == content
    lines = text.splitlines()
    assert {json.dumps(line, ensure_ascii=False) for line in content["texts"]} <= {
        line.removesuffix(",") for line in lines
    }
    assert sum(line.startswith('{"name":') for line in lines) == len(content["users"])
