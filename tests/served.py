"""Stands in for ``vllm serve``. It speaks the same web interface, but answers with the scripted model.

python tests/served.py serve FOLDER --served-model-name NAME --uds SOCKET [other options]
"""

import argparse
import json
import os
import re
import sys
from collections import Counter
from http.server import BaseHTTPRequestHandler
from socketserver import ThreadingUnixStreamServer
from threading import Lock
from typing import Any, ClassVar

from memory_eval.prompts import BRIEF
from tests.scripted import Scripted


class Speaks(Scripted):
    """Knows no question in advance, so it can only repeat what is in front of it."""

    def __init__(self) -> None:
        pass

    def reply(self, system: str, text: str, as_json: bool) -> str:
        if as_json:
            said = text.split("## New Messages\n")[1].split("\n\n## Observation Date")[0].splitlines()
            facts = [line.removeprefix("user: ") for line in said if line.startswith("user: ")]
            return json.dumps({"memory": [{"id": str(n), "text": fact} for n, fact in enumerate(facts)]})
        if system.startswith("You keep a summary"):
            return " ".join(text.split()[:40])
        if system == BRIEF:
            return "dark red" if "dark red" in text else "NOT STATED"
        # The last made-up name in the memory.
        names = re.findall(r"\b[A-Z][a-z]+(?:bick|dorn|fask|gorn|kest|lund|mott|nask|pex|rusk)\b", text)
        return names[-1] if names else "NOT STATED"


# What vLLM says about itself, next to other counters that have similar names.
METRICS = """\
# HELP vllm:prompt_tokens_total Number of prefill tokens processed.
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{{engine="0",model_name="{model}"}} {read}
vllm:prompt_tokens_created{{engine="0",model_name="{model}"}} 1.7669e+09
vllm:prompt_tokens_by_source_total{{engine="0",model_name="{model}",source="local_compute"}} 5.0
vllm:prompt_tokens_cached_total{{engine="0",model_name="{model}"}} {reused}
vllm:generation_tokens_total{{engine="0",model_name="{model}"}} {written}
vllm:request_success_total{{engine="0",finished_reason="stop",model_name="{model}"}} {stop}
vllm:request_success_total{{engine="0",finished_reason="length",model_name="{model}"}} {length}
"""


class Handler(BaseHTTPRequestHandler):
    model = Speaks()
    counts: ClassVar[Counter[str]] = Counter()
    lock = Lock()

    def do_GET(self) -> None:
        if self.path == "/metrics":
            names = ("read", "reused", "written", "stop", "length")
            numbers = {name: float(self.counts[name]) for name in names}
            self.send(200, METRICS.format(model="reader", **numbers).encode())
        else:
            self.answer(200, {})

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/embeddings":
            assert request["model"] == "embedder"
            vectors = self.model.embed(request["input"], query=False).tolist()
            # In another order, because the interface promises none.
            data = [{"index": index, "embedding": vector} for index, vector in enumerate(vectors)][::-1]
            self.answer(200, {"data": data})
            return
        system, text = (message["content"] for message in request["messages"])
        assert request["model"] == "reader"
        assert request["temperature"] == 0
        assert request["chat_template_kwargs"] == {"enable_thinking": False}
        if "too long" in text:
            self.answer(400, {"error": {"message": "This model's maximum context length is 200000 tokens."}})
            return
        reply = self.model.reply(system, text, "response_format" in request)
        words = " ".join(reply.split(" ")[: request["max_tokens"]])
        usage: dict[str, Any] = {
            "prompt_tokens": len(f"{system} {text}".split()),
            "completion_tokens": len(words.split()),
            "prompt_tokens_details": {"cached_tokens": len(system.split())},
        }
        with self.lock:
            self.counts["read"] += usage["prompt_tokens"]
            self.counts["reused"] += len(system.split())
            self.counts["written"] += usage["completion_tokens"]
            self.counts["stop" if words == reply else "length"] += 1
        self.answer(200, {"choices": [{"message": {"content": words}}], "usage": usage})

    def answer(self, status: int, content: Any) -> None:
        self.send(status, json.dumps(content).encode())

    def send(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def address_string(self) -> str:
        return "a socket"

    def log_message(self, *_: Any) -> None:
        pass


class Server(ThreadingUnixStreamServer):
    daemon_threads = True
    request_queue_size = 128


def main(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["serve"])
    parser.add_argument("folder")
    parser.add_argument("--served-model-name", required=True)
    parser.add_argument("--uds", required=True)
    options, others = parser.parse_known_args(arguments)
    server = Server(options.uds, Handler)
    if "--mamba-block-size" in others and os.environ.get("REFUSES_BLOCKS"):
        sys.exit("this model has no such blocks")
    print("serving", options.served_model_name, "from", options.folder, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
