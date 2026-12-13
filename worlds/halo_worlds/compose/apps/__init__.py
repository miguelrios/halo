"""Declared train-only apps. Each module here holds one DECL dict; see compose/engine.py for the format.

HALO_COMPOSE_APPS (comma-separated module names) limits which are loaded, for drafting one app while others change.
"""

import importlib
import os
import pkgutil

_ONLY = [name for name in os.environ.get("HALO_COMPOSE_APPS", "").split(",") if name]
DECLS = [importlib.import_module(f"{__name__}.{m.name}").DECL for m in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name)
         if not m.name.startswith("_") and (not _ONLY or m.name in _ONLY)]
