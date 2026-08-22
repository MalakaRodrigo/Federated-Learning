"""
Abstract model contract (interface) every model must satisfy.

The framework is completely agnostic of model internals.
Any scikit-learn pipeline, PyTorch module, XGBoost model,
or custom ensemble can participate in FL by wrapping itself
in a class that implements ``FLModel``.

Minimal example
---------------
    import numpy as np
    import pandas as pd
    from fl_framework.model_contract import FLModel

    class MySklearnModel(FLModel):
        MODEL_ID = "my_sklearn_v1"

        def __init__(self):
            from sklearn.linear_model import Ridge
            self._model = Ridge()

        def get_weights(self) -> dict[str, np.ndarray]:
            return {"coef": self._model.coef_, "intercept": np.array([self._model.intercept_])}

        def set_weights(self, weights: dict[str, np.ndarray]) -> None:
            self._model.coef_ = weights["coef"]
            self._model.intercept_ = weights["intercept"][0]

        def train(self, data: pd.DataFrame, **kwargs) -> dict:
            X = data.drop(columns=["target"])
            y = data["target"]
            self._model.fit(X, y)
            return {"samples": len(data)}

        def evaluate(self, data: pd.DataFrame) -> dict[str, float]:
            from sklearn.metrics import r2_score
            X = data.drop(columns=["target"])
            y = data["target"]
            return {"r2": r2_score(y, self._model.predict(X))}

        def serialize(self) -> bytes:
            import pickle
            return pickle.dumps(self._model, protocol=4)

        @classmethod
        def deserialize(cls, data: bytes) -> "MySklearnModel":
            import pickle
            instance = cls.__new__(cls)
            instance._model = pickle.loads(data)
            return instance
"""
from __future__ import annotations

import abc
from typing import Any, Dict, List, Optional, Type

import numpy as np
import pandas as pd


class FLModel(abc.ABC):
    """
    Abstract interface every model must implement to participate in FL.

    The framework calls exactly these methods — nothing else:
        * ``get_weights``  → extract current parameters
        * ``set_weights``  → apply received parameters
        * ``train``        → local training pass
        * ``evaluate``     → local evaluation
        * ``serialize``    → full model → bytes  (for backup/broadcast)
        * ``deserialize``  → bytes → model instance
    """

    #: Unique stable identifier.  Used to match SQS messages to adapters.
    MODEL_ID: str = ""

    # ── Core interface ────────────────────────────────────────────────

    @abc.abstractmethod
    def get_weights(self) -> Dict[str, np.ndarray]:
        """
        Return the model's trainable parameters as a flat dict.

        Keys are arbitrary strings; values are ``numpy.ndarray``.
        The same keys must be accepted by ``set_weights``.

        For neural networks: map layer name → weight tensor (as numpy).
        For tree/ensemble:   serialise the whole model into a 1-D uint8
                             array and return ``{"model": <uint8 array>}``.
        """

    @abc.abstractmethod
    def set_weights(self, weights: Dict[str, np.ndarray]) -> None:
        """
        Apply a weight dict received from the aggregation server.

        Must accept any dict that was previously produced by ``get_weights``.
        """

    @abc.abstractmethod
    def train(self, data: pd.DataFrame, **kwargs: Any) -> Dict[str, Any]:
        """
        Run one or more local training epochs.

        Parameters
        ----------
        data:    Local training DataFrame.
        kwargs:  Framework-supplied hints, e.g. ``epochs=10``.

        Returns
        -------
        Metadata dict, e.g. ``{"samples": 1000, "loss": 0.12}``.
        The ``samples`` key is used for weighted FedAvg if present.
        """

    @abc.abstractmethod
    def evaluate(self, data: pd.DataFrame) -> Dict[str, float]:
        """
        Evaluate on held-out data and return a metrics dict.

        Must include at least one numeric key (the framework logs all keys).
        Recommended keys: ``r2``, ``mae``, ``loss``, ``accuracy``.
        """

    @abc.abstractmethod
    def serialize(self) -> bytes:
        """Serialise the full model to a bytes blob."""

    @classmethod
    @abc.abstractmethod
    def deserialize(cls, data: bytes) -> "FLModel":
        """Reconstruct a model instance from bytes produced by ``serialize``."""

    # ── Optional hooks (no-op defaults) ──────────────────────────────

    def on_round_start(self, round_: int, global_weights: Dict[str, np.ndarray]) -> None:
        """Called by the client just before local training begins."""

    def on_round_end(self, round_: int, metrics: Dict[str, float]) -> None:
        """Called by the client just after local training and evaluation."""


# ── Registry ──────────────────────────────────────────────────────────────────

_MODEL_REGISTRY: Dict[str, Type[FLModel]] = {}


def register(cls: Type[FLModel]) -> Type[FLModel]:
    """
    Class decorator that registers a FLModel subclass.

        @register
        class MyModel(FLModel):
            MODEL_ID = "my_model_v1"
            ...
    """
    if not cls.MODEL_ID:
        raise ValueError(f"{cls.__name__} must define a non-empty MODEL_ID class attribute")
    _MODEL_REGISTRY[cls.MODEL_ID] = cls
    return cls


def get_model_class(model_id: str) -> Type[FLModel]:
    """Look up a registered model class by MODEL_ID."""
    try:
        return _MODEL_REGISTRY[model_id]
    except KeyError:
        available = list(_MODEL_REGISTRY)
        raise KeyError(
            f"No FLModel registered for model_id={model_id!r}. "
            f"Available: {available}. "
            "Did you forget to apply the @register decorator?"
        )


def list_registered_models() -> List[str]:
    return list(_MODEL_REGISTRY.keys())
