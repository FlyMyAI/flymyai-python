"""Your own files as links an agent takes (``client.files``).

``client.files.upload(file)`` stores one file - a path, bytes or a binary file object -
in FlyMyAI's agent file storage, the way the web chat uploads one
(``POST /api/v1/agents/agent-file-chat-upload/``), and returns :class:`UploadedFile`.
Its ``url`` is a plain https link that every agent input taking a link accepts: put it
in the ``variables`` of ``client.compilations.run_instruction`` or of any other run.

One upload takes a file of at most 96 MiB (:data:`UPLOAD_MAX_BYTES`): a larger file
raises :class:`~flymyai.agents.FileTooLargeError` before anything is sent, and so does
the server's own answer 413.

``external_id`` names one upload: the same ``external_id`` with the same file, name and
content type returns the file already stored, while another file under it is refused.
Without one, each call generates its own (a uuid4), so pass yours to make a retry of the
whole call safe. Unknown answer fields are kept on the model (``extra="allow"``).

For a native model operation's file input use ``client.model_proxy.upload_file``: it
answers an exact artifact reference instead of a link.
"""

from __future__ import annotations

import io
import mimetypes
import os
import stat
from contextlib import contextmanager
from typing import Any, BinaryIO, Dict, Iterator, Optional, Union
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field

_UPLOAD_PATH = "/api/v1/agents/agent-file-chat-upload/"
#: The largest file one upload takes: the server's cap on the file part. The whole
#: request carries at most 100 MiB; the public ingress answers 413 above that.
UPLOAD_MAX_BYTES = 96 * 1024 * 1024
_EXTERNAL_ID_MAX_CHARS = 512
# Sending up to 96 MiB and the server storing it take longer than an ordinary call:
# no limit on sending, ten minutes for the answer.
_UPLOAD_TIMEOUT = httpx.Timeout(60.0, write=None, read=600.0)
_CHUNK = 1024 * 1024

FileInput = Union[str, "os.PathLike[str]", bytes, bytearray, BinaryIO]


class UploadedFile(BaseModel):
    """A stored file. ``url`` (the answer's ``public_url``) is the link to put in an
    agent input. ``id`` is the stored file's id, ``external_id`` the id of the upload
    and ``name`` the file name it was sent with; the link ends with that name, made
    safe for storage."""

    model_config = ConfigDict(
        extra="allow", hide_input_in_errors=True, populate_by_name=True
    )

    id: int
    url: str = Field(alias="public_url")
    external_id: str
    name: str
    execution_id: Optional[str] = None
    message_index: Optional[int] = None


class _Upload:
    """One file ready to send."""

    def __init__(
        self, content: Any, name: str, content_type: str, external_id: str, size: int
    ) -> None:
        self.content = content
        self.name = name
        self.content_type = content_type
        self.external_id = external_id
        self.size = size

    def request(self) -> Dict[str, Any]:
        return {
            "files": {"file": (self.name, self.content, self.content_type)},
            "data": {"external_id": self.external_id},
            "timeout": _UPLOAD_TIMEOUT,
        }


def _mib(size: int) -> str:
    return f"{size / (1024 * 1024):.1f} MiB"


def _limit() -> str:
    return f"one upload takes at most 96 MiB ({UPLOAD_MAX_BYTES} bytes)"


def _too_large(message: str, **kwargs: Any) -> Exception:
    from flymyai.agents._client import FileTooLargeError

    return FileTooLargeError(message, limit_bytes=UPLOAD_MAX_BYTES, **kwargs)


def _external_id(value: Optional[str]) -> str:
    if value is None:
        return uuid4().hex
    if (
        not isinstance(value, str)
        or not value.strip()
        or value != value.strip()
        or len(value) > _EXTERNAL_ID_MAX_CHARS
        or not value.isprintable()
    ):
        raise ValueError(
            "external_id must be 1-512 printable characters without spaces at the"
            " edges."
        )
    return value


def _stream_size(stream: Any) -> Optional[int]:
    """How many bytes the request sends from a stream: all of it, from its start
    (httpx reads a file part from position 0). None when only reading tells."""
    try:
        status = os.fstat(stream.fileno())
    except (AttributeError, OSError, ValueError):
        pass
    else:
        # a pipe or a socket says nothing true about its size
        return status.st_size if stat.S_ISREG(status.st_mode) else None
    try:
        if not stream.seekable():
            return None
        position = stream.tell()
        size = stream.seek(0, io.SEEK_END)
        stream.seek(position)
    except (AttributeError, OSError, ValueError):
        return None
    return size if isinstance(size, int) else None


def _read_bounded(stream: Any, name: str) -> bytes:
    """A stream whose size only reading tells, read up to the limit."""
    data = bytearray()
    while True:
        chunk = stream.read(_CHUNK)
        if not chunk:
            return bytes(data)
        if not isinstance(chunk, (bytes, bytearray)):
            raise TypeError("file must be opened in binary mode ('rb').")
        data.extend(chunk)
        if len(data) > UPLOAD_MAX_BYTES:
            raise _too_large(
                f"{name} is larger than 96 MiB: {_limit()}.", status_code=0
            )


@contextmanager
def _prepared(
    file: FileInput,
    name: Optional[str],
    content_type: Optional[str],
    external_id: Optional[str],
) -> Iterator[_Upload]:
    """The file, checked before anything is sent. A path is opened and closed here;
    a string is always a path, never the file's content."""
    external_id = _external_id(external_id)
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("name must be a non-empty file name, such as clip.mp4.")
    if content_type is not None and (
        not isinstance(content_type, str)
        or not content_type.strip()
        or not content_type.isprintable()
        or len(content_type) > 255
    ):
        raise ValueError("content_type must be a media type, such as video/mp4.")
    opened: Optional[BinaryIO] = None
    try:
        content: Any
        if isinstance(file, (str, os.PathLike)):
            path = os.fsdecode(os.fspath(file))
            if path.startswith(("http://", "https://")):
                raise ValueError(
                    "file is a link already: put it in the agent input as it is."
                    " upload() takes a local file."
                )
            opened = open(path, "rb")
            content = opened
            size: Optional[int] = _stream_size(opened)
            name = name or os.path.basename(path)
        elif isinstance(file, (bytes, bytearray, memoryview)):
            content = bytes(file)
            size = len(content)
        elif isinstance(file, io.TextIOBase):
            raise TypeError("file must be opened in binary mode ('rb').")
        elif callable(getattr(file, "read", None)):
            own = getattr(file, "name", None)
            if name is None and isinstance(own, (str, bytes)):
                name = os.path.basename(os.fsdecode(own)) or None
            content = file
            size = _stream_size(file)
        else:
            raise TypeError(
                "file must be a path, bytes or a binary file object, not "
                + type(file).__name__
                + "."
            )
        if not name:
            raise ValueError(
                "name is required for bytes or a stream without a file name, such as"
                " name='clip.mp4'."
            )
        if size is None:
            content = _read_bounded(content, name)
            size = len(content)
        if size > UPLOAD_MAX_BYTES:
            raise _too_large(
                f"{name} is {_mib(size)}: {_limit()}.",
                status_code=0,
                size_bytes=size,
            )
        kind = (
            content_type or mimetypes.guess_type(name)[0] or "application/octet-stream"
        )
        yield _Upload(content, name, kind, external_id, size)
    finally:
        if opened is not None:
            opened.close()


def _refused_as_too_large(error: Any, upload: _Upload) -> Exception:
    """The server's answer 413 as :class:`FileTooLargeError`."""
    return _too_large(
        f"The server refused {upload.name} ({_mib(upload.size)}) as too large"
        f" (HTTP 413): {_limit()}.",
        status_code=413,
        response_body=error.response_body,
        size_bytes=upload.size,
    )


def _uploaded(data: Any, upload: _Upload) -> UploadedFile:
    if not isinstance(data, dict):
        raise ValueError("The upload answer is not a JSON object.")
    return UploadedFile.model_validate({"name": upload.name, **data})


class Files:
    """``client.files``: your own files as links an agent input takes."""

    def __init__(self, client: Any) -> None:
        self._c = client

    def upload(
        self,
        file: FileInput,
        *,
        name: Optional[str] = None,
        content_type: Optional[str] = None,
        external_id: Optional[str] = None,
    ) -> UploadedFile:
        """Store ``file`` and return it with its link, ``url``, for an agent input.

        ``file`` is a path (``str`` or ``pathlib.Path``), ``bytes`` or a binary file
        object such as ``open(path, "rb")`` or ``io.BytesIO``; a ``str`` is always a
        path. ``name`` defaults to the file's own name and is required for bytes and a
        stream without one; ``content_type`` defaults from the name. ``external_id``
        (at most 512 characters) names this upload: the same ``external_id`` and file
        return the file already stored, so pass your own to make a retry of the whole
        call safe. Without it each call generates a new one.

        A file over 96 MiB raises :class:`~flymyai.agents.FileTooLargeError` before
        anything is sent; the server's answer 413 raises it too. Other refusals raise
        :class:`~flymyai.agents.FlyMyAIAgentError`: after a 409 or 503 answer, call
        again, with the same ``external_id`` when you passed one.
        """
        from flymyai.agents._client import FlyMyAIAgentError

        with _prepared(file, name, content_type, external_id) as upload:
            try:
                data = self._c._request("POST", _UPLOAD_PATH, **upload.request())
            except FlyMyAIAgentError as error:
                if error.status_code == 413:
                    raise _refused_as_too_large(error, upload) from error
                raise
            return _uploaded(data, upload)


class AsyncFiles:
    """``client.files`` of :class:`AsyncAgentClient`."""

    def __init__(self, client: Any) -> None:
        self._c = client

    async def upload(
        self,
        file: FileInput,
        *,
        name: Optional[str] = None,
        content_type: Optional[str] = None,
        external_id: Optional[str] = None,
    ) -> UploadedFile:
        """Async variant of :meth:`Files.upload`."""
        from flymyai.agents._client import FlyMyAIAgentError

        with _prepared(file, name, content_type, external_id) as upload:
            try:
                data = await self._c._request("POST", _UPLOAD_PATH, **upload.request())
            except FlyMyAIAgentError as error:
                if error.status_code == 413:
                    raise _refused_as_too_large(error, upload) from error
                raise
            return _uploaded(data, upload)
