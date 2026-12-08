"""Production-hardened Speakeasy (UZH ATAI) integration adapter.

Matches the exact `speakeasypy` API used by the legacy submission (`old/main.py`):
  - `Speakeasy(host=HOST, username=..., password=..., logger=logger)`
  - `speakeasy.login()`
  - `speakeasy.register_callback(on_new_message, EventType.MESSAGE)`
  - `speakeasy.start_listening()`
  - `room.room_id` and `room.post_messages(reply)`

Hardening over legacy:
  - UTF-8 / Latin-1 mojibake repair (preserves accented titles & names cleanly).
  - Exponential backoff reconnect on transient network drops + clean Ctrl+C exit.
  - Safe chunking if a reply ever exceeds Speakeasy's practical message length.
  - Per-room non-blocking execution (delegated to `ConversationalAgent`'s per-room
    locks so concurrent evaluation chatrooms run in parallel!).
  - Zero hardcoded credentials in source code — reads CLI flags or env/`.env`.
  - Dependency-injectable `speakeasy_cls` / `event_type` for full offline unit tests.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Optional

DEFAULT_SPEAKEASY_HOST = "https://speakeasy.ifi.uzh.ch"
FALLBACK_ERROR_REPLY = "Sorry, an unexpected error occurred while processing your message."
_MOJIBAKE_RE = re.compile(r"[ÃÂâ]")


def fix_mojibake(text: str) -> str:
    """Repair common UTF-8-decoded-as-Latin-1 sequences seen on Speakeasy chat inputs."""
    if text and _MOJIBAKE_RE.search(text):
        try:
            fixed = text.encode("latin-1").decode("utf-8")
            return fixed
        except (UnicodeEncodeError, UnicodeDecodeError):
            return text
    return text


def split_long_message(text: str, max_len: int = 3800) -> list[str]:
    """Split oversized replies cleanly at paragraph or sentence boundaries."""
    s = (text or "").strip()
    if len(s) <= max_len:
        return [s] if s else []
    chunks: list[str] = []
    cur = ""
    for para in re.split(r"\n+", s):
        if len(cur) + len(para) + 1 <= max_len:
            cur = f"{cur}\n{para}".strip() if cur else para
        else:
            if cur:
                chunks.append(cur)
                cur = ""
            while len(para) > max_len:
                cut = para.rfind(". ", 0, max_len)
                cut = (cut + 1) if cut > max_len // 2 else max_len
                chunks.append(para[:cut].strip())
                para = para[cut:].strip()
            cur = para
    if cur:
        chunks.append(cur)
    return chunks


class SpeakeasyBot:
    """Drop-in Speakeasy listener wrapping `ConversationalAgent`."""

    def __init__(
        self,
        agent: Any,
        username: str,
        password: str,
        host: str = DEFAULT_SPEAKEASY_HOST,
        logger: Optional[Any] = None,
        speakeasy_cls: Optional[Any] = None,
        event_type_message: Optional[Any] = None,
    ):
        self.agent = agent
        self.username = (username or "").strip()
        self.password = (password or "").strip()
        self.host = (host or DEFAULT_SPEAKEASY_HOST).strip().rstrip("/")
        if not self.username or not self.password:
            raise ValueError(
                "Missing Speakeasy credentials. Set SPEAKEASY_USERNAME and SPEAKEASY_PASSWORD "
                "in your .env file (or pass --username / --password)."
            )

        if speakeasy_cls is None or event_type_message is None:
            try:
                from speakeasypy import EventType, Speakeasy, get_logger
            except ImportError as exc:
                raise ImportError(
                    "The 'speakeasypy' package is required for --speakeasy mode. "
                    "Install it via: pip install -r requirements.txt "
                    "(pinned speakeasypy @ git+https://github.com/Alan-s-Speakeasy/Speakeasy-Python-Client-Library.git@4419d9c6563633b864eecee05db4b84c93f30a60)."
                ) from exc
            self._speakeasy_cls = speakeasy_cls or Speakeasy
            self._event_msg = event_type_message if event_type_message is not None else EventType.MESSAGE
            self.logger = logger or get_logger("speakeasy_bot")
        else:
            self._speakeasy_cls = speakeasy_cls
            self._event_msg = event_type_message
            self.logger = logger or logging.getLogger("speakeasy_bot")

        self.speakeasy: Optional[Any] = None
        self.handled_messages = 0
        self.failed_messages = 0

    def connect(self) -> None:
        self.logger.info(
            f"[speakeasy] Connecting to {self.host} as '{self.username}' "
            f"(llm={self.agent.llm.describe()}, routing={self.agent.routing_mode}, reasoning={self.agent.reasoning_mode})"
        )
        se = self._speakeasy_cls(
            host=self.host,
            username=self.username,
            password=self.password,
            logger=self.logger,
        )
        se.login()
        se.register_callback(self.on_new_message, self._event_msg)
        self.speakeasy = se

    def on_new_message(self, message: str, room: Any) -> None:
        room_id = str(getattr(room, "room_id", "unknown"))
        clean_msg = fix_mojibake(message or "")
        t0 = time.perf_counter()
        self.logger.info(f"[user] room={room_id}: {clean_msg}")
        try:
            res = self.agent.respond(clean_msg, room_id=room_id)
            parts = split_long_message(res.reply)
            if not parts:
                parts = [FALLBACK_ERROR_REPLY]
            for part in parts:
                room.post_messages(part)
            self.handled_messages += 1
            dt_s = time.perf_counter() - t0
            self.logger.info(
                f"[bot] room={room_id} route={res.route} topic={res.topic_action or '-'} "
                f"labels={res.safety_labels} llm={res.llm_calls}c/{res.llm_retries}r "
                f"tok={res.prompt_tokens}+{res.completion_tokens} think={res.used_thinking} "
                f"({dt_s:.2f}s): {res.reply[:200]}"
            )
        except Exception:
            self.failed_messages += 1
            self.logger.exception(f"[error] room={room_id} reply failed")
            try:
                room.post_messages(FALLBACK_ERROR_REPLY)
            except Exception:
                self.logger.exception(f"[error] room={room_id} failed to post fallback reply")

    def listen(self, max_reconnects: int = 8, base_backoff_s: float = 2.0) -> None:
        """Start listening with exponential backoff reconnection on transient drops."""
        attempt = 0
        while True:
            try:
                if self.speakeasy is None:
                    self.connect()
                self.logger.info("[speakeasy] Listening for messages (Ctrl+C to stop)...")
                self.speakeasy.start_listening()
                return  # clean exit
            except KeyboardInterrupt:
                self.logger.info("[speakeasy] Shutting down cleanly on Ctrl+C.")
                return
            except Exception as exc:
                attempt += 1
                self.speakeasy = None
                if attempt > max_reconnects:
                    self.logger.error(f"[speakeasy] Exceeded {max_reconnects} reconnect attempts: {exc}")
                    raise
                delay = min(base_backoff_s * (2 ** (attempt - 1)), 60.0)
                self.logger.warning(
                    f"[speakeasy] Connection interrupted ({type(exc).__name__}: {exc}). "
                    f"Reconnecting in {delay:.1f}s (attempt {attempt}/{max_reconnects})..."
                )
                time.sleep(delay)
