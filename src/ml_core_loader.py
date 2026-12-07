"""Load the local ml_core Python binding."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ML_PROJECT_ROOT = PROJECT_ROOT.parent / "machineLearning"


def load_ml_core() -> ModuleType:
    """Load ml_core from the environment or a sibling machineLearning build."""
    build_dirs: list[Path] = []
    for build_root in (
        ML_PROJECT_ROOT / "build-dev",
        ML_PROJECT_ROOT / "build",
    ):
        build_dirs.extend(
            [
                build_root / "lib",
                *sorted(build_root.glob("lib.*")),
                build_root / "pybinding",
            ]
        )
    build_dirs.append(ML_PROJECT_ROOT / "src")
    for build_dir in build_dirs:
        if str(build_dir) in sys.path:
            sys.path.remove(str(build_dir))
    for build_dir in reversed(build_dirs):
        if build_dir.is_dir():
            sys.path.insert(0, str(build_dir))

    module_error: ModuleNotFoundError | None = None
    try:
        return importlib.import_module("ml_core")
    except ModuleNotFoundError as error:
        if error.name != "ml_core":
            raise
        module_error = error

    if sys.version_info[:2] != (3, 11):
        raise RuntimeError(
            "ml_core requires Python 3.11 (>=3.11,<3.12); "
            "run this project with Python 3.11."
        ) from module_error
    raise ModuleNotFoundError(
        "ml_core is not installed and no compatible sibling build was found; "
        "build or install ../machineLearning first."
    ) from module_error
