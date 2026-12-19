"""Local multi-process writer coordinator server."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ._native import PublicationDiagnostics, WriterServer as _NativeWriterServer

PathLike = str | os.PathLike[str]


class WriterServer:
    """Localhost authenticated TCP writer coordinator for high-throughput multi-process writes.

    Supports ``with WriterServer(path) as server:`` (automatically starts in a
    background thread and shuts down cleanly on exit) as well as explicit
    :meth:`start`, :meth:`serve_forever`, and :meth:`close`.
    """

    __slots__ = ("_inner", "_path", "__weakref__")

    def __init__(self, path: PathLike, bind_addr: str = "127.0.0.1:0") -> None:
        raw_path = os.fspath(path)
        self._path = Path(raw_path)
        self._inner = _NativeWriterServer(raw_path, bind_addr)

    @property
    def path(self) -> Path:
        """Filesystem path to the coordinated SQLite store."""
        return self._path

    @property
    def endpoint(self) -> str:
        """Authenticated endpoint URI (``host:port?token=...``) to pass to sessions."""
        return self._inner.endpoint

    @property
    def closed(self) -> bool:
        """Whether this server has been closed."""
        return self._inner.closed

    def start(self) -> str:
        """Start serving client connections on a background thread and return :attr:`endpoint`."""
        return self._inner.start()

    def serve_forever(self) -> None:
        """Run the accept loop on the current thread until stopped."""
        self._inner.serve_forever()

    def close(self) -> None:
        """Stop the background server thread and release the listener socket."""
        self._inner.close()

    def stats(self) -> dict[str, Any]:
        """Return live server throughput and connection counters."""
        return self._inner.stats()

    def publication_diagnostics(self, scope: str) -> PublicationDiagnostics | None:
        """Return live publication diagnostics for ``scope`` on this server, if opened."""
        return self._inner.publication_diagnostics(scope)

    def __enter__(self) -> WriterServer:
        self._inner.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        return self._inner.__exit__(exc_type, exc_val, exc_tb)

    def __repr__(self) -> str:
        state = "closed" if self.closed else "open"
        return f"WriterServer(path={str(self._path)!r}, state={state!r})"


__all__ = ["WriterServer"]
