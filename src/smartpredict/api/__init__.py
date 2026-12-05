"""FastAPI serving layer.

The application object is created explicitly through
:func:`smartpredict.api.app.create_app`; importing this package never loads
artifacts or constructs an application.
"""

from smartpredict.api.app import create_app
from smartpredict.api.dependencies import ModelArtifacts, load_model_artifacts

__all__ = ["ModelArtifacts", "create_app", "load_model_artifacts"]
