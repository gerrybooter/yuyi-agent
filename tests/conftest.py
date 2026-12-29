"""Importing yuyi.app creates the default ASGI app. Keep it away from real settings and messages."""
import os
from tempfile import TemporaryDirectory

_app_dir = TemporaryDirectory(prefix="yuyi-test-")
os.environ.update(PYTEST_DEBUG_TEMPROOT=_app_dir.name,
                  YUYI_DATA_DIR=_app_dir.name, YUYI_PROVIDER="demo", YUYI_EMBEDDING_MODEL="",
                  YUYI_PERSONA_MODE="v2_banter", YUYI_TEMPERATURE="0.7", YUYI_REASONING_EFFORT="")
