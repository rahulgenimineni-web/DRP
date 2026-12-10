# RetinaScan AI - SQLite Clinical Database Module (Forwarding / Mirror)
import importlib.util
import os

_db_path = os.path.join(os.path.dirname(__file__), "database", "database.py")
_spec = importlib.util.spec_from_file_location("database_subpkg", _db_path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

# Expose everything to callers
for _k, _v in _mod.__dict__.items():
    if not _k.startswith("__"):
        globals()[_k] = _v
