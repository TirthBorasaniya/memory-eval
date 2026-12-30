"""A page on this computer on which a person labels answers, without knowing which memory they come from."""

import json
import re
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from threading import Lock
from typing import Any, Final

from memory_eval.judge import CHOOSE, RULES, Case, Label

ADDRESS: Final = "127.0.0.1"
# Before the pace of the person is known: seconds to decide, and words that are read in a second.
DECIDE: Final = 4
READ: Final = 3.5


def read_labels(file: Path) -> dict[str, Label]:
    """Return the labels by the key of their case. The last one counts if somebody has changed their mind."""
    if not file.exists():
        return {}
    entries = map(json.loads, file.read_text(encoding="utf-8").splitlines())
    return {entry["key"]: Label(entry["label"]) for entry in entries}


def describe(drawn: Sequence[tuple[str, Case]], file: Path) -> dict[str, Any]:
    """Return what the page shows. The memories, and how many of them gave an answer, are not in it."""
    entries = file.read_text(encoding="utf-8").splitlines() if file.exists() else []
    cases = []
    for part, case in drawn:
        question = case.question
        texts = {"question": question.text, "expected": question.answer, "reply": case.reply}
        words = sum(len(text.split()) for text in texts.values())
        cases.append(
            {
                "key": case.key,
                "first": part == CHOOSE,
                "asked": f"{question.day.day} {question.day:%B %Y}",
                "advice": question.kind == "single-session-preference",
                "seconds": round(DECIDE + words / READ, 1),
                **texts,
            }
        )
    return {
        "rules": RULES,
        "cases": cases,
        "labels": {entry["key"]: entry for entry in map(json.loads, entries)},
        "file": str(file),
    }


def server(drawn: Sequence[tuple[str, Case]], file: Path, port: int) -> ThreadingHTTPServer:
    """Return the server of the page. It writes every label to the file before it answers."""
    keys, lock = {case.key: part for part, case in drawn}, Lock()

    def save(sent: Iterable[Any]) -> None:
        lines = []
        for entry in sent:
            key, seconds = entry["key"], float(entry["seconds"])
            line = {"key": key, "part": keys[key], "label": Label(entry["label"]).value, "seconds": seconds}
            lines.append(json.dumps(line | {"at": datetime.now(UTC).isoformat(timespec="seconds")}))
        file.parent.mkdir(parents=True, exist_ok=True)
        with lock, file.open("a", encoding="utf-8") as output:
            output.write("".join(f"{line}\n" for line in lines))

    class Page(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if not self.is_from_here():
                self.reply(HTTPStatus.FORBIDDEN)
            elif self.path == "/":
                page = files("memory_eval").joinpath("label.html").read_bytes()
                self.reply(HTTPStatus.OK, page, "text/html; charset=utf-8")
            elif self.path == "/cases":
                self.reply(HTTPStatus.OK, json.dumps(describe(drawn, file)).encode())
            else:
                self.reply(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            # Another website could send something here, but not with this type and not under this name.
            if self.path != "/labels" or not self.is_from_here() or not self.is_json():
                self.reply(HTTPStatus.FORBIDDEN)
                return
            try:
                save(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            except (KeyError, TypeError, ValueError) as problem:
                self.reply(HTTPStatus.BAD_REQUEST, repr(problem).encode(), "text/plain")
            else:
                self.reply(HTTPStatus.OK, b"{}")

        def is_from_here(self) -> bool:
            return re.fullmatch(r"(127\.0\.0\.1|localhost):\d+", self.headers.get("Host", "")) is not None

        def is_json(self) -> bool:
            return self.headers.get("Content-Type") == "application/json"

        def reply(self, status: HTTPStatus, body: bytes = b"", kind: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_: object) -> None:
            pass

    return ThreadingHTTPServer((ADDRESS, port), Page)


def serve(drawn: Sequence[tuple[str, Case]], file: Path, port: int, ready: Callable[[str], object]) -> None:
    """Show the page until somebody stops it."""
    with server(drawn, file, port) as page:
        ready(f"http://{ADDRESS}:{page.server_port}/")
        try:
            page.serve_forever()
        except KeyboardInterrupt:
            print(f"\n{len(read_labels(file))} of {len(drawn)} answers have a label in {file}")
