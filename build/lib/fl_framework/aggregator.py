"""
FedAvg Aggregator — server-side weight aggregation.

Strategy per weight type
------------------------
* Keys containing tensors (float16/32/64 arrays): weighted average (FedAvg).
* Keys containing serialised tree models (uint8 arrays): quality-weighted
  model selection — the client whose weight in the weighted sum is highest wins.
  Trees are not additively composable; selection is the safest alternative.

The aggregator is intentionally stateless: it takes a list of
(weights, sample_count, metric_dict) tuples and returns one weights dict.
State (round number, client tracking) is delegated to FLServer.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, NamedTuple, Optional

import numpy as np

from fl_framework.exceptions import AggregationError

logger = logging.getLogger(__name__)


class ClientUpdate(NamedTuple):
    """Container for one client's FL round submission."""
    client_id: str
    weights: Dict[str, np.ndarray]
    num_samples: int
    metrics: Dict[str, Any]


class Aggregator:
    """
    Stateless FedAvg aggregator.

    The aggregation strategy per parameter key:
    * float16/32/64 dtype  → weighted average across clients.
    * uint8 dtype          → treated as a serialised blob (tree model);
                             select the update from the highest-weight client.
    """

    def aggregate(
        self,
        updates: List[ClientUpdate],
        *,
        strategy: str = "fedavg",
    ) -> Dict[str, np.ndarray]:
        """
        Aggregate a list of client updates into global weights.

        Parameters
        ----------
        updates:
            List of ClientUpdate namedtuples.
        strategy:
            ``"fedavg"`` (default) — sample-weighted averaging.
            ``"uniform"`` — equal weight per client regardless of samples.

        Returns
        -------
        Aggregated weights dict (same keys as each client's dict).

        Raises
        ------
        AggregationError if the update list is empty or keys are inconsistent.
        """
        if not updates:
            raise AggregationError("Cannot aggregate: no client updates provided")

        if strategy == "uniform":
            raw_weights = np.ones(len(updates))
        elif strategy == "fedavg":
            raw_weights = np.array([u.num_samples for u in updates], dtype=float)
            if raw_weights.sum() == 0:
                logger.warning("[aggregator] All num_samples=0, falling back to uniform")
                raw_weights = np.ones(len(updates))
        else:
            raise AggregationError(f"Unknown aggregation strategy: {strategy!r}")

        norm_weights = raw_weights / raw_weights.sum()

        # Validate all clients have the same keys
        ref_keys = set(updates[0].weights.keys())
        for upd in updates[1:]:
            if set(upd.weights.keys()) != ref_keys:
                raise AggregationError(
                    f"Client {upd.client_id} has different weight keys. "
                    f"Expected {sorted(ref_keys)}, got {sorted(upd.weights.keys())}"
                )

        aggregated: Dict[str, np.ndarray] = {}
        for key in ref_keys:
            arrays = [upd.weights[key] for upd in updates]
            aggregated[key] = self._aggregate_key(key, arrays, norm_weights, updates)

        logger.info(
            "[aggregator] aggregated %d client updates (strategy=%s) — keys: %s",
            len(updates), strategy, sorted(aggregated.keys()),
        )
        return aggregated

    def _aggregate_key(
        self,
        key: str,
        arrays: List[np.ndarray],
        weights: np.ndarray,
        updates: List[ClientUpdate],
    ) -> np.ndarray:
        sample_arr = arrays[0]

        if sample_arr.dtype == np.uint8:
            # Serialised blob (tree model) — select best client by sample weight
            best_idx = int(np.argmax(weights))
            logger.debug(
                "[aggregator] key=%s (blob) → selecting client %s",
                key, updates[best_idx].client_id,
            )
            return arrays[best_idx]

        # Numeric tensor — weighted average
        try:
            result = sum(
                weights[i] * arrays[i].astype(np.float64)
                for i in range(len(arrays))
            )
            # Restore original dtype
            return result.astype(sample_arr.dtype)
        except Exception as exc:
            raise AggregationError(
                f"Failed to average key={key!r}: {exc}"
            ) from exc

    # ── Convenience: aggregate_metrics ───────────────────────────────

    def aggregate_metrics(
        self,
        updates: List[ClientUpdate],
    ) -> Dict[str, float]:
        """
        Return sample-weighted averages of all numeric client metrics.
        """
        if not updates:
            return {}

        total_samples = sum(u.num_samples for u in updates)
        if total_samples == 0:
            return {}

        keys: set[str] = set()
        for u in updates:
            keys.update(k for k, v in u.metrics.items() if isinstance(v, (int, float)))

        result: Dict[str, float] = {}
        for key in keys:
            weighted_sum = sum(
                u.metrics.get(key, 0.0) * u.num_samples
                for u in updates
            )
            result[key] = round(weighted_sum / total_samples, 6)
        return result
