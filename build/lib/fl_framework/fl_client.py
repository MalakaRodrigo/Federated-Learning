"""
FLClient — the edge-side FL participant.

Responsibilities
----------------
1. Listen on its SQS queue for ROUND_START / MODEL_BROADCAST events.
2. On ROUND_START:
    a. Apply received global weights to the local model.
    b. Run local training.
    c. Evaluate locally.
    d. Send updated weights to the Backend via WeightTransport.
    e. Publish WEIGHTS_SUBMIT to the server SQS queue.
3. On MODEL_BROADCAST:
    a. Apply aggregated weights to the local model (no training).

Usage
-----
    from fl_framework import FLClient, FLConfig
    from my_package import MyModel       # implements FLModel

    config = FLConfig(
        backend_url="https://api.example.com",
        sqs_queue_url="https://sqs.us-east-1.amazonaws.com/…/fl-client-queue",
        sqs_server_queue_url="https://sqs.us-east-1.amazonaws.com/…/fl-server-queue",
        client_id="edge-node-1",
        model_id="my_model_v1",
    )

    client = FLClient(model=MyModel(), config=config)
    client.start()          # blocking — listens until stop()
    # or:
    client.start_async()    # background thread
    client.stop()
"""
from __future__ import annotations

import logging
import threading
from typing import Callable, Dict, Optional

from fl_framework.config import FLConfig
from fl_framework.events import FLEvent, FLEventType
from fl_framework.exceptions import FLFrameworkError, WeightTransportError
from fl_framework.model_contract import FLModel
from fl_framework.sqs_listener import SQSListener
from fl_framework.mongo_storage import MongoStorage
# WeightTransport is imported lazily inside __init__ — only when use_mongodb=False

logger = logging.getLogger(__name__)


class FLClient:
    """
    Edge FL participant.

    Parameters
    ----------
    model:   Any object that implements the FLModel interface.
    config:  Framework configuration.
    train_data_fn:
        Callable that returns a ``pd.DataFrame`` of training data.
        Called on every ROUND_START.  Supports dynamic datasets (e.g. DB queries).
    eval_data_fn:
        Callable that returns a ``pd.DataFrame`` for evaluation.
        If omitted, the same data as training is used for eval (not recommended).
    """

    def __init__(
        self,
        model: FLModel,
        config: FLConfig,
        train_data_fn: Optional[Callable] = None,
        eval_data_fn: Optional[Callable] = None,
    ) -> None:
        self._model = model
        self._cfg = config
        self._train_data_fn = train_data_fn
        self._eval_data_fn = eval_data_fn or train_data_fn
        
        # Choose storage backend: MongoDB or HTTP API
        if config.use_mongodb:
            logger.info("[client:%s] using MongoDB storage backend", config.client_id)
            self._storage = MongoStorage(config)
        else:
            # Lazy import — keeps requests out of the import graph in MongoDB mode
            from fl_framework.transport import WeightTransport  # noqa: PLC0415
            logger.info("[client:%s] using HTTP API transport backend", config.client_id)
            self._storage = WeightTransport(config)
        
        self._listener = SQSListener(config, queue_url=config.sqs_queue_url)
        self._current_round: int = -1
        self._stop_event = threading.Event()

        # Wire SQS event handlers
        self._listener.register_many(
            {
                FLEventType.ROUND_START: self._on_round_start,
                FLEventType.MODEL_BROADCAST: self._on_model_broadcast,
            }
        )

    # ── Lifecycle ─────────────────────────────────────────────────────

    def start(self) -> None:
        """Blocking: start listening for SQS events."""
        logger.info(
            "[client:%s] starting — model=%s queue=%s",
            self._cfg.client_id, self._cfg.model_id, self._cfg.sqs_queue_url,
        )
        self._listener.listen()

    def start_async(self) -> threading.Thread:
        """Non-blocking: start listener in a background daemon thread."""
        return self._listener.listen_async()

    def stop(self) -> None:
        """Signal the listener to stop."""
        self._listener.stop()
        logger.info("[client:%s] stop signal sent", self._cfg.client_id)

    # ── Event handlers ────────────────────────────────────────────────

    def _on_round_start(
        self,
        event: FLEvent,
        receipt: str,
        ack: Callable[[], None],
    ) -> None:
        try:
            logger.info(
                "[client:%s] ROUND_START round=%d", self._cfg.client_id, event.round
            )
            self._current_round = event.round

            # 1. Apply global weights if provided in event
            if event.weights:
                logger.debug("[client:%s] applying global weights from event", self._cfg.client_id)
                self._model.set_weights(event.weights)
                self._model.on_round_start(event.round, event.weights)
            elif event.weights_ref:
                # Weights sent as S3/external URL — fetch via storage
                result = self._storage.get_global_weights(event.round)
                if result:
                    self._model.set_weights(result["weights"])
                    self._model.on_round_start(event.round, result["weights"])

            # 2. Local training
            local_epochs = int(event.extra.get("local_epochs", self._cfg.local_epochs))
            train_df = self._train_data_fn() if self._train_data_fn else None
            if train_df is None:
                logger.warning("[client:%s] No training data — skipping round", self._cfg.client_id)
                ack()
                return

            logger.info(
                "[client:%s] training — epochs=%d samples=%d",
                self._cfg.client_id, local_epochs, len(train_df),
            )
            train_meta = self._model.train(train_df, epochs=local_epochs)
            num_samples = int(train_meta.get("samples", len(train_df)))

            # 3. Evaluate
            eval_df = self._eval_data_fn() if self._eval_data_fn else train_df
            metrics = self._model.evaluate(eval_df) if eval_df is not None else {}
            self._model.on_round_end(event.round, metrics)
            logger.info("[client:%s] metrics: %s", self._cfg.client_id, metrics)

            # 4. Get updated weights
            updated_weights = self._model.get_weights()

            # 5. Send weights to storage (MongoDB or Backend REST API)
            self._storage.send_weights(
                weights=updated_weights,
                round_=event.round,
                num_samples=num_samples,
                metrics=metrics,
            )

            # 6. Publish WEIGHTS_SUBMIT to server SQS queue
            # Note: Weights are already sent to storage, so we don't
            # include them in the SQS message to avoid size limits (256KB for SQS)
            if self._cfg.sqs_server_queue_url:
                submit_event = FLEvent(
                    event=FLEventType.WEIGHTS_SUBMIT,
                    model_id=self._cfg.model_id,
                    round=event.round,
                    client_id=self._cfg.client_id,
                    num_samples=num_samples,
                    weights=None,  # Don't include weights in SQS - already in backend
                    metrics=metrics,
                )
                self._listener.send(submit_event, queue_url=self._cfg.sqs_server_queue_url)

            ack()

        except WeightTransportError as exc:
            logger.error("[client:%s] transport error: %s", self._cfg.client_id, exc)
            # Do NOT ack — allow visibility timeout to retry
        except FLFrameworkError as exc:
            logger.error("[client:%s] framework error: %s", self._cfg.client_id, exc)
            ack()  # Framework error is unrecoverable per message — safe to ack
        except Exception as exc:
            logger.exception("[client:%s] unexpected error: %s", self._cfg.client_id, exc)

    def _on_model_broadcast(
        self,
        event: FLEvent,
        receipt: str,
        ack: Callable[[], None],
    ) -> None:
        """Apply aggregated weights without re-training (hot model update)."""
        try:
            logger.info(
                "[client:%s] MODEL_BROADCAST round=%d", self._cfg.client_id, event.round
            )
            
            # Get weights from SQS message or fetch from backend
            weights = event.weights
            if weights is None:
                logger.info(
                    "[client:%s] weights not in broadcast, fetching from storage",
                    self._cfg.client_id
                )
                try:
                    result = self._storage.get_global_weights(round_=event.round)
                    if result:
                        weights = result["weights"]
                except Exception as exc:
                    logger.error(
                        "[client:%s] failed to fetch weights from storage: %s",
                        self._cfg.client_id, exc
                    )
                    # Don't ack - allow retry
                    return
            
            if weights:
                self._model.set_weights(weights)
                logger.info("[client:%s] model updated from broadcast", self._cfg.client_id)
            
            ack()
        except Exception as exc:
            logger.exception("[client:%s] broadcast apply failed: %s", self._cfg.client_id, exc)

    # ── Manual trigger (for testing / direct usage) ───────────────────

    def run_round(
        self,
        round_: int,
        *,
        global_weights: Optional[Dict] = None,
        local_epochs: Optional[int] = None,
    ) -> Dict:
        """
        Run a complete FL round manually (without SQS).

        Useful for integration tests and notebooks.

        Returns
        -------
        dict with keys: ``weights``, ``num_samples``, ``metrics``
        """
        if global_weights:
            self._model.set_weights(global_weights)
            self._model.on_round_start(round_, global_weights)

        train_df = self._train_data_fn() if self._train_data_fn else None
        if train_df is None:
            raise FLFrameworkError("No training data provided — set train_data_fn")

        epochs = local_epochs or self._cfg.local_epochs
        train_meta = self._model.train(train_df, epochs=epochs)
        num_samples = int(train_meta.get("samples", len(train_df)))

        eval_df = self._eval_data_fn() if self._eval_data_fn else train_df
        metrics = self._model.evaluate(eval_df)
        self._model.on_round_end(round_, metrics)

        weights = self._model.get_weights()
        return {"weights": weights, "num_samples": num_samples, "metrics": metrics}
