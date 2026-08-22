"""
MongoDB Storage — direct database storage/retrieval for FL weights and models.

This module provides an alternative to WeightTransport (HTTP backend API)
by storing weights directly in MongoDB.

Collections
-----------
1. fl_client_weights:  Client weight submissions per round
2. fl_global_weights:  Aggregated global weights per round
3. fl_models:          Initial model weights and metadata

Usage
-----
    from fl_framework import FLConfig
    from fl_framework.mongo_storage import MongoStorage

    config = FLConfig(
        mongo_uri="mongodb://localhost:27017/",
        mongo_db="waste_valorization",
        model_id="waste_predictor_v4",
    )

    storage = MongoStorage(config)

    # Store client weights
    storage.save_client_weights(
        round_=1,
        client_id="edge_client_1",
        weights={"layer1": np.array([...])},
        num_samples=500,
        metrics={"r2": 0.95}
    )

    # Retrieve all client weights for aggregation
    clients = storage.get_client_weights(round_=1)

    # Store aggregated global weights
    storage.save_global_weights(
        round_=1,
        weights=aggregated_weights,
        metrics={"avg_r2": 0.93}
    )

    # Retrieve global weights
    result = storage.get_global_weights(round_=1)
"""
from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
from pymongo import MongoClient, DESCENDING
from pymongo.errors import PyMongoError

from fl_framework.config import FLConfig
from fl_framework.events import encode_weights, decode_weights
from fl_framework.exceptions import WeightTransportError

logger = logging.getLogger(__name__)


class MongoStorage:
    """
    Direct MongoDB storage for FL weights and models.
    
    This class provides an alternative to the HTTP-based WeightTransport,
    storing all weights directly in MongoDB collections.
    """

    def __init__(self, config: FLConfig) -> None:
        """
        Initialize MongoDB connection.
        
        Parameters
        ----------
        config : FLConfig
            Framework configuration with mongo_uri and mongo_db settings
        """
        self._cfg = config
        self._client: Optional[MongoClient] = None
        self._db = None
        self._connect()

    def _connect(self) -> None:
        """Establish MongoDB connection."""
        try:
            mongo_uri = getattr(self._cfg, 'mongo_uri', 'mongodb://localhost:27017/')
            mongo_db = getattr(self._cfg, 'mongo_db', 'waste_valorization')
            
            logger.info(f"[mongo] connecting to {mongo_uri}")
            self._client = MongoClient(
                mongo_uri,
                serverSelectionTimeoutMS=5000,
                connectTimeoutMS=5000,
            )
            # Test connection
            self._client.server_info()
            self._db = self._client[mongo_db]
            logger.info(f"[mongo] connected to database: {mongo_db}")
            
        except PyMongoError as exc:
            raise WeightTransportError(f"Failed to connect to MongoDB: {exc}") from exc

    def close(self) -> None:
        """Close MongoDB connection."""
        if self._client:
            self._client.close()
            logger.info("[mongo] connection closed")

    # ── Client Weights ────────────────────────────────────────────────

    def send_weights(
        self,
        weights: Dict[str, np.ndarray],
        round_: int,
        num_samples: int,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Unified method to send weights (client or server).
        
        If client_id is "fl-server", saves as global weights.
        Otherwise, saves as client weights.
        
        This matches the WeightTransport interface for compatibility.
        
        Parameters
        ----------
        weights : dict
            Model weights (numpy arrays)
        round_ : int
            Training round number
        num_samples : int
            Number of training samples used
        metrics : dict, optional
            Training/aggregation metrics
        """
        # Check if this is the server submitting aggregated weights
        if self._cfg.client_id == "fl-server":
            self.save_global_weights(
                round_=round_,
                weights=weights,
                metrics=metrics,
                client_id=self._cfg.client_id,
            )
        else:
            self.save_client_weights(
                round_=round_,
                client_id=self._cfg.client_id,
                weights=weights,
                num_samples=num_samples,
                metrics=metrics,
            )

    def save_client_weights(
        self,
        round_: int,
        client_id: str,
        weights: Dict[str, np.ndarray],
        num_samples: int,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Save client weight submission to MongoDB.
        
        Parameters
        ----------
        round_ : int
            Training round number
        client_id : str
            Unique client identifier
        weights : dict
            Model weights (numpy arrays)
        num_samples : int
            Number of training samples used
        metrics : dict, optional
            Training metrics (e.g., loss, accuracy)
        """
        collection = self._db.fl_client_weights
        
        document = {
            "model_id": self._cfg.model_id,
            "round": round_,
            "client_id": client_id,
            "weights": encode_weights(weights),  # Base64 encoded
            "num_samples": num_samples,
            "metrics": metrics or {},
            "timestamp": datetime.utcnow(),
        }
        
        try:
            # Upsert: update if exists, insert if not
            collection.update_one(
                {
                    "model_id": self._cfg.model_id,
                    "round": round_,
                    "client_id": client_id,
                },
                {"$set": document},
                upsert=True
            )
            logger.info(
                "[mongo] saved client weights | model=%s round=%d client=%s samples=%d",
                self._cfg.model_id, round_, client_id, num_samples
            )
        except PyMongoError as exc:
            raise WeightTransportError(
                f"Failed to save client weights: {exc}"
            ) from exc

    def get_client_weights(
        self,
        round_: int,
        model_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve all client weight submissions for a specific round.
        
        Used by the FL server for aggregation.
        
        Parameters
        ----------
        round_ : int
            Training round number
        model_id : str, optional
            Model identifier (defaults to config.model_id)
        
        Returns
        -------
        list of dict
            Each dict contains: client_id, weights (decoded), num_samples, metrics
        """
        collection = self._db.fl_client_weights
        model_id = model_id or self._cfg.model_id
        
        try:
            cursor = collection.find({
                "model_id": model_id,
                "round": round_,
            })
            
            clients = []
            for doc in cursor:
                clients.append({
                    "client_id": doc["client_id"],
                    "weights": decode_weights(doc["weights"]),
                    "num_samples": doc["num_samples"],
                    "metrics": doc.get("metrics", {}),
                    "timestamp": doc.get("timestamp"),
                })
            
            logger.info(
                "[mongo] retrieved %d client submissions | model=%s round=%d",
                len(clients), model_id, round_
            )
            return clients
            
        except PyMongoError as exc:
            raise WeightTransportError(
                f"Failed to retrieve client weights: {exc}"
            ) from exc

    # ── Global Weights ────────────────────────────────────────────────

    def save_global_weights(
        self,
        round_: int,
        weights: Dict[str, np.ndarray],
        metrics: Optional[Dict[str, Any]] = None,
        client_id: str = "fl-server",
    ) -> None:
        """
        Save aggregated global weights to MongoDB.
        
        Parameters
        ----------
        round_ : int
            Training round number
        weights : dict
            Aggregated model weights
        metrics : dict, optional
            Aggregated metrics
        client_id : str
            Identifier for the aggregator (default: "fl-server")
        """
        collection = self._db.fl_global_weights
        
        document = {
            "model_id": self._cfg.model_id,
            "round": round_,
            "client_id": client_id,
            "weights": encode_weights(weights),
            "metrics": metrics or {},
            "timestamp": datetime.utcnow(),
        }
        
        try:
            collection.update_one(
                {
                    "model_id": self._cfg.model_id,
                    "round": round_,
                },
                {"$set": document},
                upsert=True
            )
            logger.info(
                "[mongo] saved global weights | model=%s round=%d",
                self._cfg.model_id, round_
            )
        except PyMongoError as exc:
            raise WeightTransportError(
                f"Failed to save global weights: {exc}"
            ) from exc

    def get_global_weights(
        self,
        round_: int,
        model_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieve aggregated global weights for a specific round.
        
        Parameters
        ----------
        round_ : int
            Training round number
        model_id : str, optional
            Model identifier (defaults to config.model_id)
        
        Returns
        -------
        dict or None
            Contains: weights (decoded), metrics, round
            Returns None if weights not available yet
        """
        collection = self._db.fl_global_weights
        model_id = model_id or self._cfg.model_id
        
        try:
            doc = collection.find_one({
                "model_id": model_id,
                "round": round_,
            })
            
            if doc is None:
                logger.debug(
                    "[mongo] global weights not found | model=%s round=%d",
                    model_id, round_
                )
                return None
            
            result = {
                "weights": decode_weights(doc["weights"]),
                "metrics": doc.get("metrics", {}),
                "round": doc["round"],
                "timestamp": doc.get("timestamp"),
            }
            
            logger.info(
                "[mongo] retrieved global weights | model=%s round=%d",
                model_id, round_
            )
            return result
            
        except PyMongoError as exc:
            raise WeightTransportError(
                f"Failed to retrieve global weights: {exc}"
            ) from exc

    def poll_global_weights(
        self,
        round_: int,
        poll_interval_s: float = 5.0,
        timeout_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Blocking poll until global weights are available for the given round.
        
        Parameters
        ----------
        round_ : int
            Training round number
        poll_interval_s : float
            Seconds between poll attempts
        timeout_s : float, optional
            Maximum seconds to wait (defaults to config.round_timeout_s)
        
        Returns
        -------
        dict
            Global weights and metrics
        
        Raises
        ------
        WeightTransportError
            If timeout elapses without receiving weights
        """
        deadline = time.monotonic() + (timeout_s or self._cfg.round_timeout_s)
        attempt = 0
        
        while time.monotonic() < deadline:
            attempt += 1
            result = self.get_global_weights(round_)
            if result is not None:
                logger.info(
                    "[mongo] global weights received (attempt %d)", attempt
                )
                return result
            
            logger.debug(
                "[mongo] waiting for round %d global weights (attempt %d)…",
                round_, attempt
            )
            time.sleep(poll_interval_s)

        raise WeightTransportError(
            f"Timeout waiting for round {round_} global weights "
            f"after {timeout_s or self._cfg.round_timeout_s}s"
        )

    # ── Initial Model Storage ─────────────────────────────────────────

    def save_initial_model(
        self,
        weights: Dict[str, np.ndarray],
        metadata: Optional[Dict[str, Any]] = None,
        version: Optional[str] = None,
    ) -> None:
        """
        Save initial model weights and metadata to MongoDB.
        
        Parameters
        ----------
        weights : dict
            Initial model weights
        metadata : dict, optional
            Model metadata (architecture, hyperparameters, etc.)
        version : str, optional
            Model version identifier
        """
        collection = self._db.fl_models
        
        document = {
            "model_id": self._cfg.model_id,
            "version": version or "1.0",
            "weights": encode_weights(weights),
            "metadata": metadata or {},
            "created_at": datetime.utcnow(),
        }
        
        try:
            collection.update_one(
                {"model_id": self._cfg.model_id},
                {"$set": document},
                upsert=True
            )
            logger.info(
                "[mongo] saved initial model | model=%s version=%s",
                self._cfg.model_id, version or "1.0"
            )
        except PyMongoError as exc:
            raise WeightTransportError(
                f"Failed to save initial model: {exc}"
            ) from exc

    def get_initial_model(
        self,
        model_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieve initial model weights from MongoDB.
        
        Parameters
        ----------
        model_id : str, optional
            Model identifier (defaults to config.model_id)
        
        Returns
        -------
        dict or None
            Contains: weights (decoded), metadata, version
            Returns None if model not found
        """
        collection = self._db.fl_models
        model_id = model_id or self._cfg.model_id
        
        try:
            doc = collection.find_one(
                {"model_id": model_id},
                sort=[("created_at", DESCENDING)]
            )
            
            if doc is None:
                logger.warning(
                    "[mongo] initial model not found | model=%s",
                    model_id
                )
                return None
            
            result = {
                "weights": decode_weights(doc["weights"]),
                "metadata": doc.get("metadata", {}),
                "version": doc.get("version"),
                "created_at": doc.get("created_at"),
            }
            
            logger.info(
                "[mongo] retrieved initial model | model=%s version=%s",
                model_id, result["version"]
            )
            return result
            
        except PyMongoError as exc:
            raise WeightTransportError(
                f"Failed to retrieve initial model: {exc}"
            ) from exc

    def get_latest_round(
        self,
        model_id: Optional[str] = None,
    ) -> int:
        """
        Get the latest round number with global weights.
        
        Parameters
        ----------
        model_id : str, optional
            Model identifier (defaults to config.model_id)
        
        Returns
        -------
        int
            Latest round number, or 0 if no rounds exist
        """
        collection = self._db.fl_global_weights
        model_id = model_id or self._cfg.model_id
        
        try:
            doc = collection.find_one(
                {"model_id": model_id},
                sort=[("round", DESCENDING)]
            )
            
            if doc:
                return doc["round"]
            return 0
            
        except PyMongoError as exc:
            logger.warning(f"Failed to get latest round: {exc}")
            return 0
