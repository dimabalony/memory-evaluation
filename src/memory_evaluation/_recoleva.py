"""Load optional SDK modules under the import name declared by the pinned wheel."""

from functools import cache
from importlib import import_module
from importlib.metadata import distribution
from types import ModuleType


@cache
def sdk_namespace() -> str:
    name = (distribution("recoleva").read_text("top_level.txt") or "").strip()
    if not name.isidentifier():
        raise ImportError("Recoleva must declare a single top-level Python package")
    return name


def sdk_module(path: str = "") -> ModuleType:
    name = sdk_namespace()
    return import_module(f"{name}.{path}" if path else name)
