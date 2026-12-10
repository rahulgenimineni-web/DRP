"""
RetinaScan AI - Unified Launcher & Service Controller
Hybrid CNN-LSTM Attention Network for Automated Diabetic Retinopathy Detection and Severity Grading
Paper Baseline: ijo-19-04-637

Usage:
    python run.py [--host 0.0.0.0] [--port 8000]
"""

import os
import sys
import socket
import argparse

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sub_paths = [PROJECT_ROOT, os.path.join(PROJECT_ROOT, "backend"), os.path.join(PROJECT_ROOT, "scripts"), os.path.join(PROJECT_ROOT, "database")]
for p in sub_paths:
    if p not in sys.path:
        sys.path.insert(0, p)


def get_lan_ip():
    """Detects primary local area network IP address."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # Does not actually establish connection; selects outward-facing interface
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip


def verify_system_integrity():
    """Validates PyTorch, dataset availability, and trained model weights."""
    print("=" * 70)
    print("       RetinaScan AI - Clinical Diagnostic Suite (v2.0)")
    print("   Hybrid CNN-LSTM Attention Diagnostic Network (ijo-19-04-637)")
    print("=" * 70)

    # 1. Check PyTorch & Device
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[OK] PyTorch {torch.__version__} initialized on device: {device.upper()}")
    except ImportError:
        print("[!] PyTorch is not installed. Please install torch and torchvision.")
        sys.exit(1)

    # 2. Check Dataset Status (local dataset/ or C:\data_set_for_project)
    local_ds = os.path.join(PROJECT_ROOT, "dataset")
    global_ds = local_ds if os.path.exists(local_ds) else r"C:\data_set_for_project"
    if os.path.exists(global_ds):
        train_p = os.path.join(global_ds, "train_images")
        val_p = os.path.join(global_ds, "val_images")
        test_p = os.path.join(global_ds, "test_images")
        n_tr = len(os.listdir(train_p)) if os.path.exists(train_p) else 0
        n_vl = len(os.listdir(val_p)) if os.path.exists(val_p) else 0
        n_ts = len(os.listdir(test_p)) if os.path.exists(test_p) else 0
        print(f"[OK] Dataset Partitions Verified ({global_ds}):")
        print(f"     • Train: {n_tr:,} images in train_images (train_1.csv)")
        print(f"     • Val:   {n_vl:,} images in val_images (valid.csv)")
        print(f"     • Test:  {n_ts:,} images in test_images (test.csv)")
    else:
        dataset_dir = os.path.join(PROJECT_ROOT, "dataset")
        train_images_dir = os.path.join(dataset_dir, "train_images")
        if os.path.exists(train_images_dir):
            num_images = len(os.listdir(train_images_dir))
            print(f"[OK] Authentic Kaggle DR Dataset: {num_images:,} images in {train_images_dir}")

    # 4. Check Trained Weights
    weights_path = os.path.join(PROJECT_ROOT, "weights", "best_model.pth")
    if os.path.exists(weights_path):
        size_mb = os.path.getsize(weights_path) / (1024 * 1024)
        print(f"[OK] Trained Model Checkpoint: weights/best_model.pth ({size_mb:.2f} MB)")
    else:
        print(f"[!] Warning: weights/best_model.pth not found at {weights_path}")

    # 5. Check Agent Sri Avatar
    avatar_path = os.path.join(PROJECT_ROOT, "frontend", "static", "img", "agent_sri_avatar.png")
    if not os.path.exists(avatar_path):
        avatar_path = os.path.join(PROJECT_ROOT, "web", "static", "img", "agent_sri_avatar.png")
    if os.path.exists(avatar_path):
        print(f"[OK] Agent Sri 3D Robot Mascot: {os.path.relpath(avatar_path, PROJECT_ROOT)} verified")

    # 6. Check 3-Tier Structure
    fe_ok = os.path.exists(os.path.join(PROJECT_ROOT, "frontend", "templates", "index.html"))
    be_ok = os.path.exists(os.path.join(PROJECT_ROOT, "backend", "app.py"))
    db_ok = os.path.exists(os.path.join(PROJECT_ROOT, "database", "retinascan.db"))
    if fe_ok and be_ok and db_ok:
        print("[OK] 3-Tier Enterprise Structure:")
        print("     • Frontend: frontend/ (UI Templates & Static Assets)")
        print("     • Backend:  backend/ (FastAPI Microservice & Neural Network)")
        print("     • Database: database/ (SQLite EHR & Audit Trail)")

    print("-" * 70)


def main():
    parser = argparse.ArgumentParser(description="RetinaScan AI System Launcher")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host interface (0.0.0.0 for LAN access)")
    parser.add_argument("--port", type=int, default=8000, help="Port number (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    args = parser.parse_args()

    verify_system_integrity()

    app_target = "backend.app:app" if os.path.exists(os.path.join(PROJECT_ROOT, "backend", "app.py")) else "web.app:app"

    lan_ip = get_lan_ip()
    print(f"\n[*] Launching RetinaScan AI Diagnostic Microservice...")
    print(f"     • Architecture Target: {app_target}")
    print(f"     • Local Workstation:   http://localhost:{args.port}")
    print(f"     • LAN / Mobile Access: http://{lan_ip}:{args.port}")
    print(f"     • Supervisor Agent:    Agent Sri (Clinical Vision Specialist)")
    print(f"     • Press Ctrl+C to gracefully stop the server.\n")
    print("=" * 70 + "\n")

    import uvicorn
    uvicorn.run(
        app_target,
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info"
    )


if __name__ == "__main__":
    main()
