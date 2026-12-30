"""The page for the labels, from the side of a browser, and what it leaves in the file."""

import http.client
import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from threading import Thread
from typing import Any

import pytest

from memory_eval.judge import CHOOSE, LOCOMO, TEST, Case, Label
from memory_eval.label import read_labels, server
from memory_eval.public import Open

JSON = "application/json"
DRAWN = [
    (
        part,
        Case(key, LOCOMO, Open(key, "u", kind, f"What is {key}?", "a kite", date(2024, 1, 12), ()), key, 5),
    )
    for part, key, kind in (
        (CHOOSE, "one", "single-hop"),
        (CHOOSE, "two", "single-session-preference"),
        (TEST, "three", "multi-hop"),
    )
]


class Browser:
    def __init__(self, port: int) -> None:
        self.port = port

    def ask(self, way: str, path: str, body: bytes | None = None, **headers: str) -> tuple[int, bytes]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        connection.request(way, path, body, {name.replace("_", "-"): text for name, text in headers.items()})
        answer = connection.getresponse()
        content = answer.status, answer.read()
        connection.close()
        return content

    def cases(self) -> dict[str, Any]:
        content: dict[str, Any] = json.loads(self.ask("GET", "/cases")[1])
        return content

    def send(self, *labels: tuple[str, str, float], **headers: str) -> int:
        entries = [{"key": key, "label": label, "seconds": seconds} for key, label, seconds in labels]
        headers = {"Content_Type": JSON} | headers
        return self.ask("POST", "/labels", json.dumps(entries).encode(), **headers)[0]


@pytest.fixture
def file(tmp_path: Path) -> Path:
    return tmp_path / "results" / "labels.jsonl"


@pytest.fixture
def browser(file: Path) -> Iterator[Browser]:
    with server(DRAWN, file, 0) as page:
        Thread(target=page.serve_forever, daemon=True).start()
        yield Browser(page.server_port)
        page.shutdown()


def test_shows_the_answers_without_the_memories_behind_them(browser: Browser) -> None:
    status, page = browser.ask("GET", "/")
    assert (status, page[:15]) == (200, b"<!doctype html>")
    # It loads nothing from anywhere else.
    assert b"http" not in page
    shown = browser.cases()
    first, second, third = shown["cases"]
    assert first == {
        "key": "one",
        "first": True,
        "asked": "12 January 2024",
        "advice": False,
        "seconds": 5.7,
        "question": "What is one?",
        "expected": "a kite",
        "reply": "one",
    }
    assert (second["advice"], third["first"]) == (True, False)
    assert shown["labels"] == {}
    assert browser.ask("GET", "/other")[0] == 404


def test_saves_every_label_and_goes_on_later(browser: Browser, file: Path) -> None:
    assert browser.send(("one", "right", 3.5)) == 200
    assert browser.send(("two", "unclear", 8), ("one", "wrong", 3.5)) == 200
    # The last one counts, and the others stay in the file.
    assert read_labels(file) == {"one": Label.WRONG, "two": Label.UNCLEAR}
    lines = [json.loads(line) for line in file.read_text().splitlines()]
    assert [(line["key"], line["part"], line["label"], line["seconds"]) for line in lines] == [
        ("one", "choose", "right", 3.5),
        ("two", "choose", "unclear", 8),
        ("one", "choose", "wrong", 3.5),
    ]
    # No text of a benchmark, because this file can become part of the repository.
    assert all(line.keys() == {"key", "part", "label", "seconds", "at"} for line in lines)
    # Somebody who opens the page again finds them.
    assert {key: entry["label"] for key, entry in browser.cases()["labels"].items()} == {
        "one": "wrong",
        "two": "unclear",
    }


@pytest.mark.parametrize("wrong", [("four", "right", 1), ("one", "maybe", 1), ("one", "right", "x")])
def test_saves_nothing_if_a_part_of_it_makes_no_sense(browser: Browser, file: Path, wrong: Any) -> None:
    assert browser.send(("one", "right", 1), wrong) == 400
    assert not file.exists()


def test_takes_no_labels_from_other_websites(browser: Browser, file: Path) -> None:
    # A page from elsewhere can send this without asking, but not as JSON.
    assert browser.send(("one", "right", 1), Content_Type="text/plain") == 403
    # A name that has been pointed at this computer.
    assert browser.send(("one", "right", 1), Host="example.org:80") == 403
    assert browser.ask("GET", "/cases", Host="example.org:80")[0] == 403
    assert not file.exists()


def test_there_are_no_labels_before_the_first_one(tmp_path: Path) -> None:
    assert read_labels(tmp_path / "missing.jsonl") == {}
