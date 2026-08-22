"""
SQS Listener — event-driven message consumption for FL clients and servers.

Usage
-----
    from fl_framework.sqs_listener import SQSListener
    from fl_framework.events import FLEvent, FLEventType

    def handle(event: FLEvent, receipt: str, ack: Callable) -> None:
        print("Received:", event.event)
        process(event)
        ack()   # deletes message from queue

    listener = SQSListener(config)
    listener.register(FLEventType.ROUND_START, handle)
    listener.listen()           # blocking
    # or:
    listener.listen_async()     # background thread
    listener.stop()

Handler signature
-----------------
    def handler(event: FLEvent, receipt_handle: str, ack: Callable[[], None]) -> None
        - ``event``          Parsed FLEvent
        - ``receipt_handle`` Raw SQS receipt (for manual deletion if needed)
        - ``ack()``          Deletes the message from the queue; call when done.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Dict, Optional

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from fl_framework.config import FLConfig
from fl_framework.events import FLEvent, FLEventType
from fl_framework.exceptions import SQSError

logger = logging.getLogger(__name__)

HandlerFn = Callable[[FLEvent, str, Callable[[], None]], None]


class SQSListener:
    """
    Long-poll SQS listener with per-event-type handler dispatch.

    Thread-safe: ``listen_async`` spawns a daemon thread; ``stop`` signals it.
    """

    def __init__(self, config: FLConfig, queue_url: Optional[str] = None) -> None:
        self._cfg = config
        self._queue_url = queue_url or config.sqs_queue_url
        if not self._queue_url:
            raise SQSError(
                "SQSListener requires a queue URL. "
                "Set FLConfig.sqs_queue_url or pass queue_url= explicitly."
            )
        self._handlers: Dict[FLEventType, list[HandlerFn]] = {}
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._sqs = boto3.client("sqs", region_name=config.sqs_region)

    # ── Handler registration ──────────────────────────────────────────

    def register(self, event_type: FLEventType, handler: HandlerFn) -> None:
        """Register a handler for a specific event type (multiple allowed)."""
        self._handlers.setdefault(event_type, []).append(handler)

    def register_many(self, mapping: Dict[FLEventType, HandlerFn]) -> None:
        """Register multiple handlers at once."""
        for event_type, handler in mapping.items():
            self.register(event_type, handler)

    # ── Blocking listen ───────────────────────────────────────────────

    def listen(self) -> None:
        """
        Block the calling thread, polling SQS until ``stop()`` is called.
        Handles reconnection automatically on transient AWS errors.
        """
        logger.info("[sqs] Listening on %s", self._queue_url)
        self._stop_event.clear()
        while not self._stop_event.is_set():
            try:
                self._poll_once()
            except SQSError as exc:
                logger.error("[sqs] Error: %s — retrying in 5s", exc)
                time.sleep(5)
            except Exception as exc:
                logger.exception("[sqs] Unexpected error: %s — retrying in 10s", exc)
                time.sleep(10)

    # ── Non-blocking listen ───────────────────────────────────────────

    def listen_async(self) -> threading.Thread:
        """
        Spawn a daemon thread that runs ``listen()``.
        Returns the thread so callers can ``join()`` if desired.
        """
        if self._thread and self._thread.is_alive():
            return self._thread
        self._thread = threading.Thread(
            target=self.listen,
            name=f"fl-sqs-listener-{self._cfg.client_id[:8]}",
            daemon=True,
        )
        self._thread.start()
        logger.info("[sqs] Listener thread started: %s", self._thread.name)
        return self._thread

    def stop(self) -> None:
        """Signal the listener to stop after the current poll completes."""
        self._stop_event.set()
        logger.info("[sqs] Stop signal sent")

    # ── Internal poll ─────────────────────────────────────────────────

    def _poll_once(self) -> None:
        try:
            response = self._sqs.receive_message(
                QueueUrl=self._queue_url,
                MaxNumberOfMessages=10,
                WaitTimeSeconds=self._cfg.sqs_wait_time_s,
                VisibilityTimeout=self._cfg.sqs_visibility_timeout_s,
                AttributeNames=["All"],
                MessageAttributeNames=["All"],
            )
        except (BotoCoreError, ClientError) as exc:
            raise SQSError(f"SQS receive_message failed: {exc}") from exc

        messages = response.get("Messages", [])
        for msg in messages:
            self._dispatch(msg)

    def _dispatch(self, raw_msg: dict) -> None:
        body = raw_msg.get("Body", "")
        receipt = raw_msg["ReceiptHandle"]

        try:
            event = FLEvent.from_sqs_body(body)
        except Exception as exc:
            logger.warning(
                "[sqs] Failed to parse SQS message — deleting\n"
                "  Error: %s: %s\n"
                "  Message body (first 200 chars): %s",
                type(exc).__name__, str(exc), body[:200]
            )
            self._delete(receipt)
            return

        handlers = self._handlers.get(event.event, [])
        if not handlers:
            logger.debug("[sqs] No handler for event %s — skipping", event.event)
            return

        def ack() -> None:
            self._delete(receipt)

        for handler in handlers:
            try:
                handler(event, receipt, ack)
            except Exception as exc:
                logger.exception(
                    "[sqs] Handler for %s raised %s", event.event, exc
                )

    def _delete(self, receipt_handle: str) -> None:
        try:
            self._sqs.delete_message(
                QueueUrl=self._queue_url,
                ReceiptHandle=receipt_handle,
            )
        except (BotoCoreError, ClientError) as exc:
            logger.warning("[sqs] Could not delete message: %s", exc)

    # ── Send helper (useful for server → client broadcasts) ───────────

    def send(self, event: FLEvent, queue_url: Optional[str] = None) -> str:
        """
        Publish an FLEvent to SQS.

        Returns the SQS MessageId.
        """
        target = queue_url or self._queue_url
        try:
            # Build send_message kwargs
            kwargs = {
                "QueueUrl": target,
                "MessageBody": event.to_sqs_body(),
            }
            
            # For FIFO queues, add required attributes
            if target.endswith(".fifo"):
                kwargs["MessageGroupId"] = event.model_id
                kwargs["MessageDeduplicationId"] = (
                    f"{event.event.value}-{event.round}-{event.client_id}"
                )
            
            resp = self._sqs.send_message(**kwargs)
            msg_id = resp["MessageId"]
            logger.info(
                "[sqs] Sent event=%s model=%s round=%d → %s (id=%s)",
                event.event.value, event.model_id, event.round, target, msg_id,
            )
            return msg_id
        except (BotoCoreError, ClientError) as exc:
            raise SQSError(f"Failed to send SQS message: {exc}") from exc
