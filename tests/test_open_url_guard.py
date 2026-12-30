# mutates: tools/open_url.py
"""The tools that send a token refuse a redirect answer.

Two local servers: the first answers every request with a redirect to the second.
Each tool must report the answer and send the second server nothing. The tools
run in a subprocess, because the test session itself may not open a connection.
"""

from __future__ import annotations

import ast
import http.server
import pathlib
import shutil
import subprocess
import sys
import threading

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
HELPER = "open_url.py"

#: One line per request a tool makes with a token; ``base`` is the first server.
CALLS = {
    "publish_ready_made": (
        "status, _, _ = tool.send(urllib.request.Request(\n"
        "    base, data=b'x', method='POST', headers={'Authorization': 'Token t'}))\n"
        "print('answer', status)"
    ),
    "contract_copies": "tool._get(base, 'application/json', 't')",
    "ingest_category_contract": "tool.API = base; tool.fetch_http('o', 'develop', 't')",
    "ingest_category_contract resolve": "tool.API = base; tool._resolve_sha('o', 'develop', 't')",
    "sync_engine_pins": "tool._get(base, 't', raw=False)",
}


@pytest.fixture
def servers():
    """``(url of the first, list of what reached the second, set_status)``."""
    reached = []
    status = [302]

    class Second(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            reached.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        do_POST = do_GET

        def log_message(self, *args):
            pass

    second = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Second)

    class First(Second):
        def do_GET(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(status[0])
            self.send_header("Location", f"http://127.0.0.1:{second.server_port}/")
            self.end_headers()

        do_POST = do_GET

    first = http.server.ThreadingHTTPServer(("127.0.0.1", 0), First)
    for server in (first, second):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{first.server_port}", reached, lambda code: status.__setitem__(0, code)
    for server in (first, second):
        server.shutdown()
        server.server_close()


def run(call: str, base: str, tools: pathlib.Path = TOOLS) -> str:
    """What the tool printed and raised for ``call``."""
    script = (
        "import sys, urllib.request\n"
        f"sys.path.insert(0, {str(tools)!r})\n"
        f"import {call.split()[0]} as tool\n"
        f"base = {base!r}\n{CALLS[call]}\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
        env={"PATH": "", "NO_PROXY": "127.0.0.1"},
    )
    return out.stdout + out.stderr


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("call", CALLS)
def test_a_redirect_answer_is_refused(servers, call, status):
    base, reached, answer_with = servers
    answer_with(status)
    said = run(call, base)
    assert reached == [], f"{call} followed the redirect"
    assert str(status) in said, said


def test_every_tool_sends_its_requests_through_the_helper():
    """A tool that opens a URL another way is not held by the tests above."""
    direct = [
        f"{path.name}:{node.lineno}"
        for path in sorted(TOOLS.glob("*.py"))
        if path.name != HELPER
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if (isinstance(node, ast.Attribute) and node.attr in ("urlopen", "build_opener"))
        or (isinstance(node, ast.alias) and node.name in ("urlopen", "build_opener", "requests"))
    ]
    assert direct == [], f"these open a URL without tools/{HELPER}: {direct}"


def test_row_a_helper_that_follows_redirects_is_caught(servers, tmp_path):
    base, reached, _ = servers
    tools = tmp_path / "tools"
    shutil.copytree(TOOLS, tools)
    assert "302" in run("contract_copies", base, tools)
    assert reached == []
    helper = tools / HELPER
    source = helper.read_text(encoding="utf-8")
    assert source.count("build_opener(_NoRedirect)") == 1
    helper.write_text(source.replace("build_opener(_NoRedirect)", "build_opener()"), encoding="utf-8")
    run("contract_copies", base, tools)
    assert reached == ["Bearer t"]
