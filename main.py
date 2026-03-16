#!/usr/bin/env python3
# main.py — project entry point
"""
Usage:
  python main.py train       # download real data, build sentiment, train model
  python main.py synthetic   # generate synthetic data then train (no internet needed)
  python main.py api         # start FastAPI server
  python main.py dashboard   # launch Streamlit dashboard
  python main.py all         # train then start api + dashboard
"""

import sys
import subprocess


def run_synthetic():
    print("── Step 0: Generate synthetic prices + headlines ────────────")
    subprocess.run([sys.executable, "data/generate_synthetic.py"], check=True)

    print("\n── Step 1: Build FinBERT sentiment from synthetic headlines ─")
    subprocess.run([sys.executable, "data/sentiment.py"], check=True)

    print("\n── Step 2: Train PatchTST + evaluate baselines ─────────────")
    subprocess.run([sys.executable, "models/train.py", "--synthetic"], check=True)


def run_train():
    print("── Step 1: Build sentiment scores ──────────────────────────")
    subprocess.run([sys.executable, "data/sentiment.py"], check=True)

    print("\n── Step 2: Train PatchTST + evaluate baselines ─────────────")
    subprocess.run([sys.executable, "models/train.py"], check=True)


def run_api():
    print("Starting FastAPI server at http://localhost:8000")
    subprocess.run([
        sys.executable, "-m", "uvicorn",
        "app.api:app",
        "--host", "0.0.0.0",
        "--port", "8000",
        "--reload",
    ])


def run_dashboard():
    print("Starting Streamlit dashboard at http://localhost:8501")
    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        "app/dashboard.py",
        "--server.port", "8501",
    ])


def run_all():
    run_train()
    import threading
    t = threading.Thread(target=run_api, daemon=True)
    t.start()
    run_dashboard()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    if cmd == "train":
        run_train()
    elif cmd == "synthetic":
        run_synthetic()
    elif cmd == "api":
        run_api()
    elif cmd == "dashboard":
        run_dashboard()
    elif cmd == "all":
        run_all()
    else:
        print(__doc__)
