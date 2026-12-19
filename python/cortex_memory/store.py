"""Top-level Cortex memory store manager."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import weakref

from .errors import SessionClosedError
from .logging import (
    LogConfig,
    MemoryEntry,
    MemoryLogger,
    StoreSnapshot,
    dump_store_path,
    inspect_store_path,
    resolve_logger,
)
from .server import WriterServer
from .session import LlmSession, Session

PathLike = str | os.PathLike[str]
LoggerInput = MemoryLogger | LogConfig | PathLike | None

_INHERIT_LOGGER: Any = object()


class Cortex:
    """High-level entry point for a local Cortex memory store.

    Centralizes the database path, default scope, optional multi-process
    :class:`WriterServer`, optional :class:`MemoryLogger`, and session lifecycle
    management. Closing the store (or exiting a ``with Cortex(...) as store:``
    block) closes all sessions opened from it, stops any managed writer server,
    and closes any logger owned by the store.
    """

    __slots__ = (
        "_path",
        "_default_scope",
        "_writer_endpoint",
        "_managed_server",
        "_logger",
        "_owns_logger",
        "_sessions",
        "_closed",
        "__weakref__",
    )

    def __init__(
        self,
        path: PathLike,
        *,
        default_scope: str = "default",
        writer_endpoint: str | None = None,
        start_writer_server: bool = False,
        bind_addr: str = "127.0.0.1:0",
        logger: LoggerInput = None,
    ) -> None:
        if start_writer_server and writer_endpoint is not None:
            raise ValueError(
                "cannot specify both writer_endpoint and start_writer_server=True"
            )
        raw_path = os.fspath(path)
        resolved_logger, owns_logger = resolve_logger(logger)
        self._path = Path(raw_path)
        self._default_scope = default_scope
        self._closed = False
        self._sessions: weakref.WeakSet[Session | LlmSession] = weakref.WeakSet()
        self._managed_server: WriterServer | None = None
        self._writer_endpoint: str | None = writer_endpoint
        self._logger: MemoryLogger | None = resolved_logger
        self._owns_logger = owns_logger

        if start_writer_server:
            try:
                server = WriterServer(self._path, bind_addr=bind_addr)
                self._writer_endpoint = server.start()
                self._managed_server = server
            except Exception:
                if self._owns_logger and self._logger is not None:
                    self._logger.close()
                raise

    @property
    def path(self) -> Path:
        """Filesystem path to the SQLite memory store."""
        return self._path

    @property
    def default_scope(self) -> str:
        """Default namespace scope used when :meth:`session` omits ``scope``."""
        return self._default_scope

    @property
    def writer_endpoint(self) -> str | None:
        """Configured or managed :class:`WriterServer` endpoint, if any."""
        return self._writer_endpoint

    @property
    def logger(self) -> MemoryLogger | None:
        """Optional :class:`MemoryLogger` inherited by child sessions."""
        return self._logger

    @property
    def closed(self) -> bool:
        """Whether this store handle has been closed."""
        return self._closed

    def _require_open(self) -> None:
        if self._closed:
            raise SessionClosedError("Cortex store is closed")

    def _find_open_host_session(self, scope: str) -> Session | None:
        for sess in list(self._sessions):
            if isinstance(sess, Session) and not sess.closed and sess.scope == scope:
                return sess
        return None

    def session(
        self,
        identity: str,
        *,
        scope: str | None = None,
        origin_id: str | None = None,
        lineage_id: str | None = None,
        writer_endpoint: str | None = None,
        logger: Any = _INHERIT_LOGGER,
    ) -> Session:
        """Open a host-trusted :class:`Session` bound to this store.

        By default, inherits ``store.logger``. Pass ``logger=None`` to disable
        logging for this session or pass a :class:`MemoryLogger` / :class:`LogConfig` /
        file path to override it.
        """
        self._require_open()
        effective_logger = self._logger if logger is _INHERIT_LOGGER else logger
        sess = Session(
            self._path,
            scope=scope if scope is not None else self._default_scope,
            identity=identity,
            origin_id=origin_id,
            lineage_id=lineage_id,
            writer_endpoint=(
                writer_endpoint if writer_endpoint is not None else self._writer_endpoint
            ),
            logger=effective_logger,
        )
        self._sessions.add(sess)
        return sess

    def llm_session(
        self,
        identity: str,
        *,
        scope: str | None = None,
        origin_id: str | None = None,
        lineage_id: str | None = None,
        writer_endpoint: str | None = None,
        logger: Any = _INHERIT_LOGGER,
    ) -> LlmSession:
        """Open a restricted untrusted :class:`LlmSession` bound to this store.

        By default, inherits ``store.logger``. Pass ``logger=None`` to disable
        logging for this session or pass a :class:`MemoryLogger` / :class:`LogConfig` /
        file path to override it.
        """
        self._require_open()
        effective_logger = self._logger if logger is _INHERIT_LOGGER else logger
        sess = LlmSession(
            self._path,
            scope=scope if scope is not None else self._default_scope,
            identity=identity,
            origin_id=origin_id,
            lineage_id=lineage_id,
            writer_endpoint=(
                writer_endpoint if writer_endpoint is not None else self._writer_endpoint
            ),
            logger=effective_logger,
        )
        self._sessions.add(sess)
        return sess

    def inspect_store(
        self,
        *,
        scope: str | None = None,
        include_memories: bool = False,
        memory_limit: int = 20,
        topic: str | None = None,
        subject: str | None = None,
        include_retired: bool = False,
    ) -> StoreSnapshot:
        """Inspect the store strictly read-only without disturbing live indexes or publication state."""
        self._require_open()
        target_scope = scope if scope is not None else self._default_scope
        open_sess = self._find_open_host_session(target_scope)
        if open_sess is not None:
            return open_sess.inspect_store(
                include_memories=include_memories,
                memory_limit=memory_limit,
                topic=topic,
                subject=subject,
                include_retired=include_retired,
            )
        return inspect_store_path(
            self._path,
            target_scope,
            include_memories=include_memories,
            memory_limit=memory_limit,
            topic=topic,
            subject=subject,
            include_retired=include_retired,
        )

    def dump_memories(
        self,
        *,
        scope: str | None = None,
        limit: int | None = 50,
        topic: str | None = None,
        subject: str | None = None,
        include_retired: bool = False,
    ) -> list[MemoryEntry]:
        """Return recent or filtered stored memories strictly read-only."""
        self._require_open()
        target_scope = scope if scope is not None else self._default_scope
        open_sess = self._find_open_host_session(target_scope)
        if open_sess is not None:
            return open_sess.dump_memories(
                limit=limit,
                topic=topic,
                subject=subject,
                include_retired=include_retired,
            )
        return dump_store_path(
            self._path,
            target_scope,
            limit=limit,
            topic=topic,
            subject=subject,
            include_retired=include_retired,
        )

    def writer_server(self, bind_addr: str = "127.0.0.1:0") -> WriterServer:
        """Create an unbound :class:`WriterServer` targeting this store's path."""
        self._require_open()
        return WriterServer(self._path, bind_addr=bind_addr)

    def close(self) -> None:
        """Close all open child sessions, stop any managed server, and close any owned logger."""
        if self._closed:
            return
        self._closed = True
        try:
            for sess in list(self._sessions):
                sess.close()
            self._sessions.clear()
            if self._managed_server is not None:
                self._managed_server.close()
                self._managed_server = None
        finally:
            if self._owns_logger and self._logger is not None:
                self._logger.close()

    def __enter__(self) -> Cortex:
        self._require_open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.close()
        return False

    def __repr__(self) -> str:
        state = "closed" if self._closed else "open"
        return (
            f"Cortex(path={str(self._path)!r}, default_scope={self._default_scope!r}, "
            f"state={state!r})"
        )


MemoryStore = Cortex

__all__ = ["Cortex", "MemoryStore"]
