# -*- coding: utf-8 -*-
"""
RetinaScan AI - Primary Server Launcher
Starts the full-stack FastAPI + Uvicorn server for RetinaScan AI.
"""

import os
import sys

# Ensure project root is in sys.path
root_dir = os.path.dirname(os.path.abspath(__file__))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import uvicorn

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print("=" * 70)
    print(f"  Starting RetinaScan AI Clinical Suite on http://localhost:{port}")
    print(f"  Administrative Superuser: admin           (Password: Admin@2026)")
    print(f"  Clinician Staff Demo:     dr.thorne       (Password: Doctor@2026)")
    print("=" * 70)
    uvicorn.run("backend.app:app", host="0.0.0.0", port=port, app_dir=root_dir)
