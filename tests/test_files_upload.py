"""client.files.upload: a local file becomes the link an agent input takes.

Offline HTTP fixtures only: this proves what the SDK sends and how it reads the answer
of ``POST /api/v1/agents/agent-file-chat-upload/`` (multipart ``file`` and
``external_id``; 201 ``{id, external_id, public_url, execution_id, message_index}``).
"""

import asyncio
import builtins
import inspect
import io
import json
import os
import threading
from contextlib import contextmanager

import httpx
import pytest
import respx

import flymyai
from flymyai.agents import (
    UPLOAD_MAX_BYTES,
    AgentClient,
    AsyncAgentClient,
    AsyncFiles,
    FileTooLargeError,
    Files,
    FlyMyAIAgentError,
    UploadedFile,
)
from flymyai.agents import _files

ORIGIN = "https://sdk-uploads.invalid"
UPLOAD = ORIGIN + "/api/v1/agents/agent-file-chat-upload/"
API_KEY = "synthetic-caller-key"
VIDEO = b"\x00\x00\x00\x18ftypmp42" + b"\x01\x02" * 64
LINK = "https://agent-files.example.test/agent-files/7/ingests/ab12/cd34/clip.mp4"


def stored(**changes):
    value = {
        "id": 501,
        "external_id": "clip-upload-1",
        "public_url": LINK,
        "execution_id": None,
        "message_index": None,
    }
    value.update(changes)
    return value


def answer(value, status=201):
    return httpx.Response(status, json=value)


def echo(request):
    """The server's answer for the upload it received: its own external_id."""
    sent = form_of(request)["external_id"][1].decode()
    return answer(stored(external_id=sent))


@pytest.fixture(autouse=True)
def http():
    with respx.mock(assert_all_mocked=True, assert_all_called=False) as router:
        yield router


@contextmanager
def files_client(mode):
    cls = AgentClient if mode == "sync" else AsyncAgentClient
    client = cls(api_key=API_KEY, base_url=ORIGIN)

    def call(*args, **kwargs):
        result = client.files.upload(*args, **kwargs)
        return asyncio.run(result) if inspect.isawaitable(result) else result

    try:
        yield client, call
    finally:
        client.close() if mode == "sync" else asyncio.run(client.close())


def form_of(request):
    """The multipart fields of a request, by name: (header lines, bytes)."""
    boundary = request.headers["Content-Type"].split("boundary=")[1].encode()
    fields = {}
    for piece in request.content.split(b"--" + boundary)[1:-1]:
        head, _, body = piece[2:-2].partition(b"\r\n\r\n")
        lines = head.decode().split("\r\n")
        name = lines[0].split('name="')[1].split('"')[0]
        fields[name] = (lines, body)
    return fields


def test_both_clients_have_files_and_the_names_are_exported():
    with files_client("sync") as (client, _):
        assert isinstance(client.files, Files)
    with files_client("async") as (client, _):
        assert isinstance(client.files, AsyncFiles)
    assert flymyai.FileTooLargeError is FileTooLargeError
    assert issubclass(FileTooLargeError, FlyMyAIAgentError)
    assert UPLOAD_MAX_BYTES == 96 * 1024 * 1024
    for files in (Files, AsyncFiles):
        params = inspect.signature(files.upload).parameters
        assert list(params) == ["self", "file", "name", "content_type", "external_id"]
        for argument in ("name", "content_type", "external_id"):
            assert params[argument].kind is inspect.Parameter.KEYWORD_ONLY
            assert params[argument].default is None


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("source", ["str-path", "path", "bytes", "stream", "bytesio"])
def test_upload_sends_one_file_and_returns_its_link(mode, source, http, tmp_path):
    route = http.post(UPLOAD).mock(return_value=answer(stored()))
    local = tmp_path / "clip.mp4"
    local.write_bytes(VIDEO)
    options = {"external_id": "clip-upload-1"}
    if source == "str-path":
        file = str(local)
    elif source == "path":
        file = local
    elif source == "bytes":
        file = VIDEO
        options["name"] = "clip.mp4"
    elif source == "stream":
        file = local.open("rb")
    else:
        file = io.BytesIO(VIDEO)
        options["name"] = "clip.mp4"
    try:
        with files_client(mode) as (_, call):
            uploaded = call(file, **options)
    finally:
        if source == "stream":
            # the caller's own stream stays open for the caller to close
            assert not file.closed
            file.close()

    assert isinstance(uploaded, UploadedFile)
    assert uploaded.url == LINK
    assert uploaded.id == 501
    assert uploaded.external_id == "clip-upload-1"
    assert uploaded.name == "clip.mp4"
    assert uploaded.execution_id is None and uploaded.message_index is None
    assert route.call_count == 1 and len(http.calls) == 1
    request = route.calls[0].request
    assert request.headers["X-API-KEY"] == API_KEY
    assert request.headers["Content-Type"].startswith("multipart/form-data; boundary=")
    assert int(request.headers["Content-Length"]) > len(VIDEO)
    fields = form_of(request)
    assert sorted(fields) == ["external_id", "file"]
    assert fields["external_id"][1] == b"clip-upload-1"
    head, body = fields["file"]
    assert 'filename="clip.mp4"' in head[0]
    assert head[1] == "Content-Type: video/mp4"
    assert body == VIDEO
    # sending up to 96 MiB has no write limit and ten minutes for the answer
    timeout = request.extensions["timeout"]
    assert timeout["write"] is None and timeout["read"] == 600.0


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_each_call_without_an_external_id_is_a_new_upload(mode, http):
    route = http.post(UPLOAD).mock(side_effect=echo)
    with files_client(mode) as (_, call):
        first = call(VIDEO, name="clip.mp4")
        second = call(VIDEO, name="clip.mp4")
    sent = [form_of(c.request)["external_id"][1].decode() for c in route.calls]
    assert [first.external_id, second.external_id] == sent
    assert sent[0] != sent[1]
    for value in sent:
        assert len(value) == 32 and int(value, 16) >= 0


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_the_same_external_id_and_file_send_the_same_upload(mode, http):
    """What makes a retry of the whole call safe: the server replays the stored file
    for the same external_id and the same file, name and type."""
    route = http.post(UPLOAD).mock(return_value=answer(stored()))
    with files_client(mode) as (_, call):
        call(VIDEO, name="clip.mp4", external_id="clip-upload-1")
        call(VIDEO, name="clip.mp4", external_id="clip-upload-1")
    first, second = (form_of(c.request) for c in route.calls)
    assert first == second


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_the_callers_name_and_type_win(mode, http, tmp_path):
    route = http.post(UPLOAD).mock(return_value=answer(stored()))
    local = tmp_path / "raw.bin"
    local.write_bytes(VIDEO)
    with files_client(mode) as (_, call):
        uploaded = call(local, name="promo clip.mov", content_type="video/quicktime")
    head, body = form_of(route.calls[0].request)["file"]
    assert 'filename="promo clip.mov"' in head[0]
    assert head[1] == "Content-Type: video/quicktime" and body == VIDEO
    assert uploaded.name == "promo clip.mov"


@pytest.mark.parametrize(
    "name,expected",
    [
        ("logo.png", "image/png"),
        ("photo.jpg", "image/jpeg"),
        ("voice.mp3", "audio/"),
        ("notes.pdf", "application/pdf"),
        ("no-extension", "application/octet-stream"),
    ],
)
def test_the_type_defaults_from_the_name(name, expected, http):
    route = http.post(UPLOAD).mock(return_value=answer(stored()))
    with files_client("sync") as (_, call):
        call(b"x", name=name)
    head, _ = form_of(route.calls[0].request)["file"]
    assert head[1].startswith("Content-Type: " + expected)


def test_unknown_answer_fields_are_kept(http):
    http.post(UPLOAD).mock(
        return_value=answer(stored(execution_id="abc-defg-hij", sha256="f" * 64))
    )
    with files_client("sync") as (_, call):
        uploaded = call(VIDEO, name="clip.mp4")
    assert uploaded.execution_id == "abc-defg-hij"
    assert uploaded.model_extra == {"sha256": "f" * 64}


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_path_is_opened_and_closed_by_the_sdk(mode, http, tmp_path, monkeypatch):
    http.post(UPLOAD).mock(return_value=answer(stored()))
    local = tmp_path / "clip.mp4"
    local.write_bytes(VIDEO)
    handles = []
    real_open = builtins.open

    def tracking_open(*args, **kwargs):
        handle = real_open(*args, **kwargs)
        handles.append(handle)
        return handle

    monkeypatch.setattr(builtins, "open", tracking_open)
    with files_client(mode) as (_, call):
        call(local)
    monkeypatch.undo()
    ours = [handle for handle in handles if handle.name == str(local)]
    assert len(ours) == 1 and ours[0].closed


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_stream_without_a_size_is_read_and_sent_whole(mode, http):
    route = http.post(UPLOAD).mock(return_value=answer(stored()))
    read_fd, write_fd = os.pipe()
    with os.fdopen(write_fd, "wb") as writer:
        writer.write(VIDEO)
    with os.fdopen(read_fd, "rb") as pipe:
        with files_client(mode) as (_, call):
            call(pipe, name="clip.mp4")
    request = route.calls[0].request
    assert form_of(request)["file"][1] == VIDEO
    # read first, so the request has a length, never a chunked body of a pipe
    assert int(request.headers["Content-Length"]) > len(VIDEO)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a named pipe")
def test_a_path_to_a_pipe_is_read_and_sent_whole(http, tmp_path):
    """Such as ``/dev/stdin`` or a shell's ``<(...)``: its size says nothing."""
    route = http.post(UPLOAD).mock(return_value=answer(stored()))
    pipe = tmp_path / "clip.mp4"
    os.mkfifo(pipe)

    def feed():
        with open(pipe, "wb") as writer:
            writer.write(VIDEO)

    writer = threading.Thread(target=feed, daemon=True)
    writer.start()
    try:
        with files_client("sync") as (_, call):
            uploaded = call(pipe)
    finally:
        writer.join(timeout=10)
    request = route.calls[0].request
    head, body = form_of(request)["file"]
    assert body == VIDEO and 'filename="clip.mp4"' in head[0]
    assert int(request.headers["Content-Length"]) > len(VIDEO)
    assert uploaded.name == "clip.mp4"


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_file_over_96_mib_is_refused_before_anything_is_sent(mode, http, tmp_path):
    local = tmp_path / "long take.mp4"
    with local.open("wb") as handle:
        handle.truncate(UPLOAD_MAX_BYTES + 1)  # sparse: nothing is written
    with files_client(mode) as (_, call):
        with pytest.raises(FileTooLargeError) as raised:
            call(local)
    assert len(http.calls) == 0
    error = raised.value
    assert error.status_code == 0 and error.response_body is None
    assert error.size_bytes == UPLOAD_MAX_BYTES + 1
    assert error.limit_bytes == UPLOAD_MAX_BYTES
    assert "long take.mp4" in str(error)
    assert "96 MiB" in str(error) and str(UPLOAD_MAX_BYTES) in str(error)


def test_a_file_of_exactly_96_mib_is_sent(http, tmp_path):
    route = http.post(UPLOAD).mock(return_value=answer(stored()))
    local = tmp_path / "clip.mp4"
    with local.open("wb") as handle:
        handle.truncate(UPLOAD_MAX_BYTES)
    with files_client("sync") as (_, call):
        call(local)
    assert route.call_count == 1


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("source", ["bytes", "bytesio", "pipe"])
def test_bytes_and_streams_over_the_limit_are_refused_too(
    mode, source, http, monkeypatch
):
    monkeypatch.setattr(_files, "UPLOAD_MAX_BYTES", 16)
    data = b"x" * 17
    if source == "bytes":
        file = data
    elif source == "bytesio":
        file = io.BytesIO(data)
        file.seek(5)  # httpx sends a stream from its start, so the size is all of it
    else:
        read_fd, write_fd = os.pipe()
        with os.fdopen(write_fd, "wb") as writer:
            writer.write(data)
        file = os.fdopen(read_fd, "rb")
    try:
        with files_client(mode) as (_, call):
            with pytest.raises(FileTooLargeError) as raised:
                call(file, name="clip.mp4")
    finally:
        if source == "pipe":
            file.close()
    assert len(http.calls) == 0
    assert raised.value.status_code == 0
    # a pipe is read only up to the limit, so its whole size stays unknown
    assert raised.value.size_bytes == (None if source == "pipe" else 17)


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_the_servers_413_is_a_clear_error(mode, http):
    page = "<html><head><title>413 Request Entity Too Large</title></head></html>"
    http.post(UPLOAD).mock(return_value=httpx.Response(413, text=page))
    with files_client(mode) as (_, call):
        with pytest.raises(FileTooLargeError) as raised:
            call(VIDEO, name="clip.mp4")
    error = raised.value
    assert error.status_code == 413
    assert error.response_body == page
    assert error.size_bytes == len(VIDEO)
    assert error.limit_bytes == UPLOAD_MAX_BYTES
    assert "clip.mp4" in str(error) and "HTTP 413" in str(error)
    assert "96 MiB" in str(error)
    assert "<html>" not in str(error)
    assert isinstance(error.__cause__, FlyMyAIAgentError)


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "status,body",
    [
        (400, {"detail": "AgentFile ingest request identity changed."}),
        (409, {"detail": "Agent file upload is already in progress."}),
        (503, {"detail": "Temporary file capacity is currently unavailable."}),
    ],
)
def test_other_refusals_keep_their_status(mode, status, body, http):
    http.post(UPLOAD).mock(return_value=httpx.Response(status, json=body))
    with files_client(mode) as (_, call):
        with pytest.raises(FlyMyAIAgentError) as raised:
            call(VIDEO, name="clip.mp4", external_id="clip-upload-1")
    assert not isinstance(raised.value, FileTooLargeError)
    assert raised.value.status_code == status
    assert raised.value.response_body == body


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "file,options,error",
    [
        (VIDEO, {}, ValueError),  # bytes need a name
        (io.BytesIO(VIDEO), {}, ValueError),  # so does an unnamed stream
        (VIDEO, {"name": "  "}, ValueError),
        (VIDEO, {"name": "a.mp4", "external_id": ""}, ValueError),
        (VIDEO, {"name": "a.mp4", "external_id": " spaced "}, ValueError),
        (VIDEO, {"name": "a.mp4", "external_id": "x" * 513}, ValueError),
        (VIDEO, {"name": "a.mp4", "external_id": "line\nbreak"}, ValueError),
        (VIDEO, {"name": "a.mp4", "external_id": 7}, ValueError),
        (VIDEO, {"name": "a.mp4", "content_type": "video/mp4\r\nX: y"}, ValueError),
        (VIDEO, {"name": "a.mp4", "content_type": ""}, ValueError),
        ("https://example.com/clip.mp4", {}, ValueError),  # a link is already a link
        (io.StringIO("text"), {"name": "a.txt"}, TypeError),
        (12345, {"name": "a.mp4"}, TypeError),
    ],
)
def test_upload_refuses_before_http(mode, file, options, error, http):
    with files_client(mode) as (_, call):
        with pytest.raises(error):
            call(file, **options)
    assert len(http.calls) == 0


def test_a_text_mode_file_is_refused(http, tmp_path):
    local = tmp_path / "notes.txt"
    local.write_text("hello")
    with local.open("r") as text, files_client("sync") as (_, call):
        with pytest.raises(TypeError, match="binary"):
            call(text)
    assert len(http.calls) == 0


def test_a_string_is_a_path_and_never_the_files_content(http):
    with files_client("sync") as (_, call):
        with pytest.raises(FileNotFoundError):
            call("not a real path.mp4")
    assert len(http.calls) == 0


def test_the_longest_external_id_is_sent(http):
    route = http.post(UPLOAD).mock(return_value=answer(stored()))
    with files_client("sync") as (_, call):
        call(b"x", name="a.png", external_id="k" * 512)
    assert form_of(route.calls[0].request)["external_id"][1] == b"k" * 512


def test_an_answer_without_a_link_is_not_taken_for_one(http):
    http.post(UPLOAD).mock(return_value=answer({"id": 501, "external_id": "x"}))
    with files_client("sync") as (_, call):
        with pytest.raises(ValueError):
            call(VIDEO, name="clip.mp4")


def test_the_uploaded_file_serializes_with_url(http):
    http.post(UPLOAD).mock(return_value=answer(stored()))
    with files_client("sync") as (_, call):
        uploaded = call(VIDEO, name="clip.mp4")
    dumped = uploaded.model_dump()
    assert dumped["url"] == LINK and "public_url" not in dumped
    assert json.loads(uploaded.model_dump_json(by_alias=True))["public_url"] == LINK
