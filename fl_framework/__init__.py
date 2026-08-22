"""
fl_framework — model-agnostic Federated Learning framework with SQS event bus.

Public API
----------
    from fl_framework import FLClient, FLServer, FLConfig
    from fl_framework import FLModel, register
    from fl_framework.events import FLEvent, FLEventType
    from fl_framework.aggregator import Aggregator, ClientUpdate
    from fl_framework.transport import WeightTransport
    from fl_framework.mongo_storage import MongoStorage
    from fl_framework.sqs_listener import SQSListener
    from fl_framework.exceptions import (
        FLFrameworkError, WeightTransportError, SQSError, AggregationError
    )
"""
from importlib.metadata import PackageNotFoundError, version

from fl_framework.config import FLConfig
from fl_framework.fl_client import FLClient
from fl_framework.fl_server import FLServer
from fl_framework.model_contract import FLModel, register, get_model_class, list_registered_models
from fl_framework.data_loaders import load_dataframe, is_google_sheets_url, convert_sheets_url_to_csv

try:
    __version__: str = version("fl-framework")
except PackageNotFoundError:
    __version__ = "0.0.0.dev"

__all__ = [
    # Core
    "FLClient",
    "FLServer",
    "FLConfig",
    # Model contract
    "FLModel",
    "register",
    "get_model_class",
    "list_registered_models",
    # Data utilities
    "load_dataframe",
    "is_google_sheets_url",
    "convert_sheets_url_to_csv",
    # Meta
    "__version__",
]
