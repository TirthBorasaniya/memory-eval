"""The page with the failures and the cases on it, as they are in this repository."""

import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from shutil import which

import pytest

from memory_eval import results
from memory_eval.failures import BUDGET, SHOWN
from memory_eval.grading import Outcome
from memory_eval.memories import Name
from memory_eval.planted import SITUATIONS, Measure, plant
from memory_eval.runs import SMALL
from tests.test_failures import read

ROOT = Path(__file__).parent.parent
PAGE = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
CONTENT = results.read(ROOT / results.FAILURES)
CASES = list(read(CONTENT))
LARGE = results.read(ROOT / "results" / "campaign.json")
GROUPS = [group for group in LARGE["planted"] if group["budget"] == BUDGET]


def count(setting: int, name: Name) -> Counter[tuple[str, bool]]:
    """Count the wrong answers on the page by what was asked, and whether that was in other words."""
    return Counter(
        (question["id"].split("/")[1], question["id"].endswith("/hard"))
        for _, question, case in CASES
        if (case["setting"], case["memory"]) == (setting, name)
    )


def test_has_the_settings_of_the_results() -> None:
    lengths = [
        group["memories"]["vector"]["numbers"]["stored tokens"][1] / group["users"] for group in GROUPS
    ]
    small = results.read(ROOT / "results" / "small.json")["memories"]["vector"]["numbers"]["stored tokens"][1]
    assert CONTENT["settings"] == [
        {"run": "small", "tokens": round(small / SMALL.users), "budget": SMALL.budget},
        *({"run": "large", "tokens": round(length), "budget": BUDGET} for length in lengths),
    ]


@pytest.mark.parametrize("name", SHOWN)
def test_has_every_wrong_answer_of_the_small_run(name: Name) -> None:
    answers = results.read(ROOT / "results" / "small.json")["memories"][name]["cases"]["answers"]
    wrong = {question: answer for question, answer in answers.items() if answer["outcome"] != Outcome.RIGHT}
    found = {
        f"{user['name'].removeprefix('small/')}/{question['id']}": (
            case["outcome"],
            case["tokens"],
            CONTENT["texts"][case["answer"]],
        )
        for user, question, case in CASES
        if (case["setting"], case["memory"]) == (0, name)
    }
    assert found == {q: (answer["outcome"], answer["tokens"], answer["text"]) for q, answer in wrong.items()}


@pytest.mark.parametrize("name", SHOWN)
@pytest.mark.parametrize("place", range(len(GROUPS)))
def test_has_as_many_wrong_answers_as_the_tables_of_the_large_run(place: int, name: Name) -> None:
    memory, found = GROUPS[place]["memories"][name], count(place + 1, name)
    for hard, numbers in ((False, memory["numbers"]), (True, memory["in other words"])):
        for measure, (right, asked) in numbers["right"].items():
            assert found[measure, hard] == asked - right, (measure, hard)
    unasked = memory["numbers"]["without a question"]
    assert found[Measure.REMIND, False] == unasked["reminded"][1] - unasked["reminded"][0]
    assert found[Measure.QUIET, False] == unasked["false alarms"][0]


def test_has_no_text_but_that_of_made_up_users() -> None:
    plan = LARGE["plan"]
    worlds = {"small": SMALL.world()}
    for number in range(plan["worlds"]):
        worlds[f"large/{number}"] = plant(plan["users"], plan["seed"] + number, hard=True)
    ours = set[str]()
    for world in worlds.values():
        ours |= {turn.text for session in (*world.sessions, *world.later) for turn in session.turns}
        ours |= {question.text for question in world.questions} | {request.text for request in world.requests}
    # The rest was written by a model: answers, and the stores of the small run, which has no other histories.
    written = {case["answer"] for *_, case in CASES}
    for user in CONTENT["users"]:
        assert ("stores" in user) is user["name"].startswith("small/")
        written |= {place for stores in user.get("stores", ()) for kept in stores.values() for place in kept}
        world, _, name = user["name"].rpartition("/")
        talks = [session for session in worlds[world].sessions if session.user == name]
        assert [[day, *(CONTENT["texts"][place] for place in said)] for day, *said in user["talks"]] == [
            [str(session.day), *(turn.text for turn in session.turns)] for session in talks
        ]
    assert {text for place, text in enumerate(CONTENT["texts"]) if place not in written} <= ours
    assert all("stores" in user or user["mixed in"] for user in CONTENT["users"])


def test_only_the_vectors_of_another_processor_make_a_difference() -> None:
    assert {case["memory"] for *_, case in CASES if case["again"]} == {Name.VECTOR}


def test_the_page_has_a_name_for_everything_in_the_cases() -> None:
    measures = {question["id"].split("/")[1] for _, question, _ in CASES}
    assert measures >= SITUATIONS | {Measure.FORGOTTEN, Measure.UNKNOWN}
    names = (key for *_, case in CASES for key in (case["memory"], case["outcome"], case["stage"]))
    for name in {*names, *measures}:
        assert f'"{name}"' in PAGE, name


def test_the_page_is_small_and_loads_nothing_from_elsewhere() -> None:
    assert sum(file.stat().st_size for file in (ROOT / "docs").iterdir()) < 1_000_000
    assert not re.search(r"<(script|img|iframe|link)[^>]*(src|href)=\"?https?:|@import|url\(", PAGE)
    links = re.findall(r"https?://[^\s\"<]+", PAGE)
    assert links
    assert all(link.startswith("https://github.com/TirthBorasaniya/memory-eval") for link in links)
    assert json.dumps(CONTENT).count("http") == 0


@pytest.mark.skipif(which("node") is None, reason="Node.js is not installed")
def test_the_script_of_the_page_has_no_syntax_error(tmp_path: Path) -> None:
    script = re.search(r"<script>(.*)</script>", PAGE, re.DOTALL)
    assert script
    (tmp_path / "page.js").write_text(script[1], encoding="utf-8")
    subprocess.run([str(which("node")), "--check", str(tmp_path / "page.js")], check=True)
