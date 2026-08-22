"""
FLServer — the orchestration server for federated rounds.

Responsibilities
----------------
1. Listen for WEIGHTS_SUBMIT events from all clients.
2. Once enough clients have submitted (>= min_clients), run FedAvg aggregation.
3. Push aggregated weights to the Backend REST API.
4. Broadcast MODEL_BROADCAST and ROUND_COMPLETE events to client queues.
5. Optionally auto-start the next round.

Usage
-----
    from fl_framework import FLServer, FLConfig

    config = FLConfig(
        backend_url="https://api.example.com",
        sqs_queue_url="https://sqs.us-east-1.amazonaws.com/…/fl-server-queue",
        sqs_server_queue_url="https://sqs.us-east-1.amazonaws.com/…/fl-server-queue",
        client_id="fl-server",
        model_id="my_model_v1",
        min_clients_for_aggregation=3,
        max_rounds=20,
    )

    server = FLServer(config=config, client_queue_urls=[
        "https://sqs.us-east-1.amazonaws.com/…/fl-client-1",
        "https://sqs.us-east-1.amazonaws.com/…/fl-client-2",
    ])
    server.start_round(round_=0, global_weights=initial_weights)
    server.start()           # blocking; auto-advances rounds
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Dict, List, Optional

from fl_framework.aggregator import Aggregator, ClientUpdate
from fl_framework.config import FLConfig
from fl_framework.events import FLEvent, FLEventType
from fl_framework.exceptions import AggregationError, FLFrameworkError, RoundTimeoutError
from fl_framework.model_contract import FLModel
from fl_framework.sqs_listener import SQSListener
from fl_framework.mongo_storage import MongoStorage
# WeightTransport is imported lazily inside __init__ — only when use_mongodb=False

logger = logging.getLogger(__name__)


class FLServer:
    """
    Central FL orchestration server.

    Parameters
    ----------
    config:
        Framework configuration.  ``sqs_queue_url`` should be the *server's*
        inbound queue; ``sqs_server_queue_url`` is the same URL.
    client_queue_urls:
        List of SQS queue URLs for each registered client.
        Used to deliver ROUND_START and MODEL_BROADCAST events.
    on_round_complete:
        Optional callback invoked after each successful aggregation.
        Signature: ``(round_: int, aggregated_weights: dict, metrics: dict) -> None``
    """

    def __init__(
        self,
        config: FLConfig,
        client_queue_urls: Optional[List[str]] = None,
        on_round_complete: Optional[Callable[[int, Dict, Dict], None]] = None,
    ) -> None:
        self._cfg = config
        self._client_queues = client_queue_urls or []
        self._on_round_complete_cb = on_round_complete
        self._aggregator = Aggregator()
        
        # Choose storage backend: MongoDB or HTTP API
        if config.use_mongodb:
            logger.info("[server] using MongoDB storage backend")
            self._storage = MongoStorage(config)
        else:
            # Lazy import — keeps requests out of the import graph in MongoDB mode
            from fl_framework.transport import WeightTransport  # noqa: PLC0415
            logger.info("[server] using HTTP API transport backend")
            self._storage = WeightTransport(config)

        # The server listens on the server-side queue
        server_queue = config.sqs_server_queue_url or config.sqs_queue_url
        self._listener = SQSListener(config, queue_url=server_queue)
        self._listener.register(FLEventType.WEIGHTS_SUBMIT, self._on_weights_submit)

        # Round state (protected by lock)
        self._lock = threading.Lock()
        self._current_round: int = -1
        self._pending_updates: Dict[int, List[ClientUpdate]] = {}  # round → updates
        self._aggregated_rounds: set = set()  # rounds already aggregated
        self._global_weights: Optional[Dict] = None
        self._round_event = threading.Event()

    # ── Lifecycle ─────────────────────────────────────────────────────

    def start(self, auto_advance: bool = True) -> None:
        """
        Blocking event loop.

        Parameters
        ----------
        auto_advance:
            If True, automatically starts the next round after each
            successful aggregation (up to ``config.max_rounds``).
        """
        logger.info(
            "[server] starting | model=%s min_clients=%d",
            self._cfg.model_id, self._cfg.min_clients_for_aggregation,
        )
        self._listener.listen()

    def start_async(self) -> threading.Thread:
        """Background thread version of ``start``."""
        return self._listener.listen_async()

    def stop(self) -> None:
        self._listener.stop()

    # ── Round control ─────────────────────────────────────────────────

    def start_round(
        self,
        round_: int,
        global_weights: Optional[Dict] = None,
        local_epochs: Optional[int] = None,
    ) -> None:
        """
        Broadcast ROUND_START to all registered client queues.

        Parameters
        ----------
        round_:        Round number.
        global_weights: Current global weights to distribute.
        local_epochs:  Hint for how many epochs clients should train.
        """
        with self._lock:
            self._current_round = round_
            self._pending_updates.setdefault(round_, [])
            if global_weights is not None:
                self._global_weights = global_weights

        # When using MongoDB: save weights to DB and send a ref signal only.
        # Avoids exceeding the SQS 256 KB message size limit.
        weights_in_message = global_weights
        weights_ref = False
        if self._cfg.use_mongodb and global_weights is not None:
            try:
                self._storage.save_global_weights(
                    round_=round_,
                    weights=global_weights,
                    metrics={},
                    client_id="fl-server",
                )
                weights_in_message = None  # don't embed in SQS
                weights_ref = True         # tell clients to fetch from MongoDB
                logger.info(
                    "[server] saved round=%d global weights to MongoDB (SQS ref only)",
                    round_,
                )
            except Exception as exc:
                logger.warning(
                    "[server] could not pre-save weights to MongoDB, embedding in SQS: %s", exc
                )

        event = FLEvent.round_start(
            model_id=self._cfg.model_id,
            round_=round_,
            global_weights=weights_in_message,
            local_epochs=local_epochs or self._cfg.local_epochs,
        )
        if weights_ref:
            event.weights_ref = "mongodb"

        for queue_url in self._client_queues:
            try:
                self._listener.send(event, queue_url=queue_url)
            except Exception as exc:
                logger.error("[server] could not broadcast to %s: %s", queue_url, exc)

        logger.info(
            "[server] ROUND_START round=%d → %d clients",
            round_, len(self._client_queues),
        )

    def wait_for_round(
        self,
        round_: int,
        timeout_s: Optional[float] = None,
    ) -> Dict:
        """
        Block until either aggregation completes or timeout elapses.

        Returns the aggregated global weights.
        """
        deadline = time.monotonic() + (timeout_s or self._cfg.round_timeout_s)
        while time.monotonic() < deadline:
            with self._lock:
                if round_ in self._aggregated_rounds:
                    return self._global_weights
                updates = self._pending_updates.get(round_, [])
                if len(updates) >= self._cfg.min_clients_for_aggregation:
                    self._aggregated_rounds.add(round_)  # claim before releasing lock
                    return self._aggregate_and_broadcast(round_, updates)
            time.sleep(1.0)

        raise RoundTimeoutError(
            f"Round {round_} did not complete within "
            f"{timeout_s or self._cfg.round_timeout_s:.0f}s "
            f"(got {len(self._pending_updates.get(round_, []))} / "
            f"{self._cfg.min_clients_for_aggregation} updates)"
        )

    # ── SQS handler ───────────────────────────────────────────────────

    def _on_weights_submit(
        self,
        event: FLEvent,
        receipt: str,
        ack: Callable[[], None],
    ) -> None:
        if event.model_id != self._cfg.model_id:
            logger.debug(
                "[server] ignoring message for model_id=%s (ours=%s)",
                event.model_id, self._cfg.model_id,
            )
            ack()
            return

        # If weights are not in SQS message, fetch from backend
        client_weights = event.weights
        if client_weights is None:
            logger.info(
                "[server] weights not in SQS message, fetching from storage for client=%s round=%d",
                event.client_id, event.round
            )
            try:
                # Fetch all client submissions for this round
                submissions = self._storage.get_client_weights(
                    model_id=event.model_id,
                    round_=event.round
                )
                # Find this specific client's submission
                for sub in submissions:
                    if sub["client_id"] == event.client_id:
                        client_weights = sub["weights"]
                        break
                
                if client_weights is None:
                    logger.warning(
                        "[server] weights for client=%s round=%d not found in backend",
                        event.client_id, event.round
                    )
                    ack()
                    return
            except Exception as exc:
                logger.error(
                    "[server] failed to fetch weights from backend: %s", exc
                )
                # Do NOT ack - allow retry
                return

        update = ClientUpdate(
            client_id=event.client_id,
            weights=client_weights,
            num_samples=event.num_samples,
            metrics=event.metrics,
        )

        should_aggregate = False
        with self._lock:
            bucket = self._pending_updates.setdefault(event.round, [])
            # Deduplicate: one submission per client per round
            if any(u.client_id == event.client_id for u in bucket):
                logger.warning(
                    "[server] duplicate submission from client=%s round=%d — ignoring",
                    event.client_id, event.round,
                )
                ack()
                return
            bucket.append(update)
            logger.info(
                "[server] received update from %s round=%d (%d/%d)",
                event.client_id, event.round,
                len(bucket), self._cfg.min_clients_for_aggregation,
            )
            if len(bucket) >= self._cfg.min_clients_for_aggregation:
                should_aggregate = True

        ack()

        if should_aggregate:
            with self._lock:
                if event.round in self._aggregated_rounds:
                    return  # already claimed by wait_for_round
                self._aggregated_rounds.add(event.round)  # claim before releasing lock
                updates = list(self._pending_updates.get(event.round, []))
            try:
                self._aggregate_and_broadcast(event.round, updates)
            except AggregationError as exc:
                logger.error("[server] aggregation failed: %s", exc)

    # ── Aggregation ───────────────────────────────────────────────────

    def _aggregate_and_broadcast(
        self,
        round_: int,
        updates: List[ClientUpdate],
    ) -> Dict:
        logger.info(
            "[server] aggregating round=%d with %d updates",
            round_, len(updates),
        )
        aggregated = self._aggregator.aggregate(updates)
        agg_metrics = self._aggregator.aggregate_metrics(updates)
        self._global_weights = aggregated

        # Push to storage (MongoDB or Backend API)
        try:
            total_samples = sum(u.num_samples for u in updates)
            self._storage.send_weights(
                weights=aggregated,
                round_=round_,
                num_samples=total_samples,
                metrics={**agg_metrics, "clients": len(updates)},
            )
        except Exception as exc:
            logger.error("[server] failed to push aggregated weights to storage: %s", exc)

        # Broadcast MODEL_BROADCAST to clients
        # Note: Weights are already stored in backend, so don't include them
        # in SQS message to avoid size limits. Clients will fetch from backend.
        broadcast = FLEvent(
            event=FLEventType.MODEL_BROADCAST,
            model_id=self._cfg.model_id,
            round=round_,
            client_id="*",
            weights=None,  # Don't include weights - already in backend
            metrics=agg_metrics,
        )
        for queue_url in self._client_queues:
            try:
                self._listener.send(broadcast, queue_url=queue_url)
            except Exception as exc:
                logger.error("[server] broadcast to %s failed: %s", queue_url, exc)

        # Publish ROUND_COMPLETE
        complete = FLEvent.round_complete(
            model_id=self._cfg.model_id,
            round_=round_,
            metrics=agg_metrics,
            participating_clients=[u.client_id for u in updates],
        )
        logger.info("[server] round %d complete | metrics=%s", round_, agg_metrics)

        if self._on_round_complete_cb:
            try:
                self._on_round_complete_cb(round_, aggregated, agg_metrics)
            except Exception as exc:
                logger.warning("[server] on_round_complete callback raised: %s", exc)

        # Clean up round state
        with self._lock:
            self._pending_updates.pop(round_, None)

        self._round_event.set()
        self._round_event.clear()

        return aggregated

    # ── Manual aggregation (testing / notebooks) ──────────────────────

    def aggregate_manually(
        self,
        updates: List[ClientUpdate],
    ) -> Dict:
        """
        Aggregate a list of ClientUpdate objects without any SQS interaction.

        Useful for unit tests and notebooks.

        Returns
        -------
        Aggregated weight dict.
        """
        return self._aggregator.aggregate(updates)
