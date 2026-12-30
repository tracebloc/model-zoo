"""``tools/publish_ready_made.py``: what it sends for each template, and how it
reads the backend's answers. The backend is faked; nothing leaves the runner."""

from __future__ import annotations

import email.parser
import email.policy
import http.client
import importlib.util
import json
import pathlib
import sys
import urllib.error
import zipfile

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "publish_ready_made", ROOT / "tools/publish_ready_made.py"
    )
    mod = importlib.util.module_from_spec(spec)
    # Registered first: its dataclass resolves its annotations through it.
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


tool = _load()
URL = "https://backend.example/"


def row(template_id, upload, **extra):
    category, framework = template_id.split("/")[:2]
    return {
        "id": template_id,
        "upload": upload,
        "category": category,
        "framework": framework,
        "model_type": "",
        "label": "Net",
        "batch": 8,
        "params": None,
        "averageable": True,
        **extra,
    }


@pytest.fixture
def zoo(tmp_path):
    root = tmp_path / "zoo"
    files = root / "model_zoo"
    (files / "text_classification/pytorch").mkdir(parents=True)
    (files / "object_detection/pytorch").mkdir(parents=True)
    (files / "text_classification/pytorch/net.py").write_text(
        'tokenizer_file = "net_tokenizer.json"\n'
    )
    (files / "text_classification/pytorch/net_tokenizer.json").write_bytes(b'{"t": 1}')
    with zipfile.ZipFile(files / "object_detection/pytorch/det.zip", "w") as z:
        z.writestr("model.py", "x = 1\n")
        z.writestr("loss.py", "y = 2\n")
    rows = [
        row("text_classification/pytorch/net", "text_classification/pytorch/net.py"),
        row(
            "object_detection/pytorch/det/model",
            "object_detection/pytorch/det.zip",
            model_type=None,
        ),
    ]
    (files / "index.v1.json").write_text(json.dumps({"version": 1, "templates": rows}))
    return root


def parts(request):
    """The multipart form ``request`` carries, as ``{name: (filename, bytes)}``."""
    head = f"Content-Type: {request.get_header('Content-type')}\r\n\r\n".encode()
    message = email.parser.BytesParser(policy=email.policy.default).parsebytes(
        head + request.data
    )
    return {
        p.get_param("name", header="content-disposition"): (
            p.get_filename(),
            p.get_payload(decode=True),
        )
        for p in message.iter_parts()
    }


class Backend:
    """Answers each request in turn and keeps what it was sent."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def ok(outcome="created", **extra):
    return 200, {}, {"outcome": outcome, "version": 1, "over_run_tab_limit": False, **extra}


def test_each_template_is_sent_with_its_facts_its_file_and_its_tokenizer(zoo, monkeypatch, capsys):
    monkeypatch.setenv("TRACEBLOC_PUBLISH_URL", URL)
    monkeypatch.setenv("TRACEBLOC_PUBLISH_TOKEN", "secret-token")
    backend = Backend(ok(), ok("unchanged"))
    assert tool.main([], root=zoo, transport=backend) == 0
    text, det = (parts(r) for r in backend.requests)
    assert backend.requests[0].full_url == URL + "ready-made-models/publish/"
    assert backend.requests[0].get_header("Authorization") == "Token secret-token"
    assert text["template_id"] == (None, b"text_classification/pytorch/net")
    assert text["upload_file"] == ("net.py", b'tokenizer_file = "net_tokenizer.json"\n')
    assert text["upload_tokenizer"] == ("net_tokenizer.json", b'{"t": 1}')
    assert text["model_type"] == (None, b"")
    assert det["upload_file"][0] == "det.zip"
    assert "upload_tokenizer" not in det
    assert "model_type" not in det, "null means the template declares none"
    out = capsys.readouterr()
    assert "created    text_classification/pytorch/net v1" in out.out
    assert "secret-token" not in out.out + out.err


def test_a_refusal_fails_the_run_after_the_rest(zoo, monkeypatch, capsys):
    monkeypatch.setenv("TRACEBLOC_PUBLISH_URL", URL)
    monkeypatch.setenv("TRACEBLOC_PUBLISH_TOKEN", "t")
    backend = Backend((422, {}, {"outcome": "refused", "message": "no"}), ok())
    assert tool.main([], root=zoo, transport=backend) == 1
    assert len(backend.requests) == 2
    assert "refused    text_classification/pytorch/net: no" in capsys.readouterr().out


@pytest.mark.parametrize("status", [429, 503])
def test_a_busy_backend_is_asked_again_after_retry_after(zoo, status):
    slept = []
    item = tool.template(zoo, tool.index_rows(zoo)[0])
    backend = Backend((status, {"Retry-After": "7"}, {}), ok())
    assert tool.publish(URL, "t", item, backend, slept.append)[0]
    assert slept == [7.0]
    assert backend.requests[0].data == backend.requests[1].data


@pytest.mark.parametrize("status", [429, 503])
def test_a_backend_that_stays_busy_is_an_error_after_the_last_retry(zoo, status):
    slept = []
    item = tool.template(zoo, tool.index_rows(zoo)[0])
    always_busy = Backend(*[(status, {"Retry-After": "1"}, {})] * (tool.RETRIES + 1))
    published, line = tool.publish(URL, "t", item, always_busy, slept.append)
    assert not published and f"HTTP {status}" in line
    assert always_busy.answers == []
    assert slept == [5.0, 10.0, 20.0]


@pytest.mark.parametrize(
    "asked, wait",
    [(None, 5.0), ("1", 5.0), ("30", 30.0), ("86400", 60.0), ("nan", 5.0), ("Tue, 29 Dec 2026 06:00:00 GMT", 5.0)],
)
def test_the_wait_is_bounded_and_an_unreadable_retry_after_counts_as_absent(asked, wait):
    assert tool.retry_wait({} if asked is None else {"Retry-After": asked}, 0) == wait


DROPPED = [
    ConnectionResetError("reset"),
    urllib.error.URLError(ConnectionRefusedError("refused")),
    http.client.RemoteDisconnected("closed"),
    http.client.IncompleteRead(b"{"),
]


@pytest.mark.parametrize("dropped", DROPPED, ids=lambda e: type(e).__name__)
def test_a_dropped_connection_is_tried_again(zoo, dropped):
    slept = []
    item = tool.template(zoo, tool.index_rows(zoo)[0])
    backend = Backend(dropped, ok("unchanged"))
    assert tool.publish(URL, "t", item, backend, slept.append)[0]
    assert slept == [5.0]
    assert backend.requests[0].data == backend.requests[1].data


@pytest.mark.parametrize("dropped", DROPPED, ids=lambda e: type(e).__name__)
def test_a_connection_that_keeps_dropping_is_an_error_after_the_last_retry(zoo, dropped):
    slept = []
    item = tool.template(zoo, tool.index_rows(zoo)[0])
    backend = Backend(*[dropped] * (tool.RETRIES + 1))
    published, line = tool.publish(URL, "t", item, backend, slept.append)
    assert not published and line.startswith(f"error      {item.id}: ")
    assert backend.answers == []
    assert slept == [5.0, 10.0, 20.0]


def test_an_unreachable_backend_is_waited_for_once_not_once_per_template(zoo, monkeypatch, capsys):
    monkeypatch.setenv("TRACEBLOC_PUBLISH_URL", URL)
    monkeypatch.setenv("TRACEBLOC_PUBLISH_TOKEN", "t")
    slept = []
    backend = Backend(*[ConnectionRefusedError("refused")] * (tool.RETRIES + 2))
    assert tool.main([], root=zoo, transport=backend, sleep=slept.append) == 1
    assert slept == [5.0, 10.0, 20.0]
    assert backend.answers == [], "the second template is still tried, once"
    assert capsys.readouterr().out.count("refused") == 2


def test_a_backend_that_answers_again_gets_its_retries_back(zoo):
    slept = []
    item = tool.template(zoo, tool.index_rows(zoo)[0])
    link = tool.Link(down=True)
    assert tool.publish(URL, "t", item, Backend(ok()), slept.append, link)[0]
    again = Backend(ConnectionResetError("reset"), ok())
    assert tool.publish(URL, "t", item, again, slept.append, link)[0]
    assert slept == [5.0]


@pytest.mark.parametrize("timeout", [TimeoutError("late"), urllib.error.URLError(TimeoutError("late"))])
def test_a_timeout_is_not_tried_again(zoo, timeout):
    slept = []
    item = tool.template(zoo, tool.index_rows(zoo)[0])
    published, line = tool.publish(URL, "t", item, Backend(timeout, ok()), slept.append)
    assert (published, slept) == (False, [])
    assert "late" in line


@pytest.mark.parametrize("status", [400, 401, 403, 500])
def test_any_other_answer_is_an_error(zoo, status):
    item = tool.template(zoo, tool.index_rows(zoo)[0])
    published, line = tool.publish(URL, "t", item, Backend((status, {}, {})))
    assert not published and f"HTTP {status}" in line


def test_only_the_named_templates_are_sent(zoo, monkeypatch):
    monkeypatch.setenv("TRACEBLOC_PUBLISH_URL", URL)
    monkeypatch.setenv("TRACEBLOC_PUBLISH_TOKEN", "t")
    backend = Backend(ok())
    assert tool.main(["--template", "object_detection/pytorch/det/model"], root=zoo, transport=backend) == 0
    assert len(backend.requests) == 1
    assert tool.main(["--template", "nope/x/y"], root=zoo, transport=backend) == 2


@pytest.mark.parametrize(
    "env",
    [{}, {"TRACEBLOC_PUBLISH_URL": URL}, {"TRACEBLOC_PUBLISH_URL": "http://plain/", "TRACEBLOC_PUBLISH_TOKEN": "t"}],
)
def test_no_https_target_and_token_is_an_error_before_anything_is_sent(zoo, monkeypatch, env):
    monkeypatch.delenv("TRACEBLOC_PUBLISH_URL", raising=False)
    monkeypatch.delenv("TRACEBLOC_PUBLISH_TOKEN", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    backend = Backend()
    assert tool.main([], root=zoo, transport=backend) == 2
    assert backend.requests == []


def test_an_index_listing_an_archived_template_sends_nothing(zoo, monkeypatch, capsys):
    monkeypatch.setenv("TRACEBLOC_PUBLISH_URL", URL)
    monkeypatch.setenv("TRACEBLOC_PUBLISH_TOKEN", "t")
    archived = zoo / tool.ARCHIVE / "text_classification/pytorch/net.py"
    archived.parent.mkdir(parents=True)
    archived.write_text("x = 1\n")
    backend = Backend()
    assert tool.main([], root=zoo, transport=backend) == 2
    assert backend.requests == []
    assert "lists archived templates: text_classification/pytorch/net" in capsys.readouterr().err


def test_an_archived_template_absent_from_the_index_is_no_concern(zoo):
    archived = zoo / tool.ARCHIVE / "tabular_regression/sklearn/knn.py"
    archived.parent.mkdir(parents=True)
    archived.write_text("x = 1\n")
    assert tool.archived(zoo) == {"tabular_regression/sklearn/knn"}
    tool.refuse_archived(zoo, tool.index_rows(zoo))


def test_a_dry_run_sends_nothing_and_needs_no_target(zoo, monkeypatch, capsys):
    monkeypatch.delenv("TRACEBLOC_PUBLISH_URL", raising=False)
    assert tool.main(["--dry-run"], root=zoo, transport=Backend()) == 0
    assert "would send text_classification/pytorch/net: net.py + net_tokenizer.json" in capsys.readouterr().out


def test_the_real_index_reads_in_full():
    rows = tool.index_rows(ROOT)
    items = [tool.template(ROOT, r) for r in rows]
    assert len(items) == len(rows) > 0
    text = [i for i in items if i.row["category"] == "text_classification"]
    assert text and all(i.tokenizer is not None for i in text)
