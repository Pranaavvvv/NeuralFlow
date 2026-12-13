"""Local dev launcher: starts the Celery worker, the API and the Next.js UI in separate windows.

Requires Redis on localhost:6379 (e.g. `docker run -p 6379:6379 -d redis:7-alpine`).
For everything in containers use `docker compose up --build` instead.
"""
import os
import platform
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
IS_WINDOWS = platform.system() == "Windows"

SERVICES = [
    ("NeuralFlow worker",
     f'"{sys.executable}" -m celery -A backend.app.celery_app worker --loglevel=info' + (" -P solo" if IS_WINDOWS else ""), ROOT),
    ("NeuralFlow API", f'"{sys.executable}" -m uvicorn backend.app.main:app --reload --port 8000', ROOT),
    ("NeuralFlow UI", "npm run dev", os.path.join(ROOT, "frontend")),
]


def launch(title: str, command: str, cwd: str) -> None:
    if IS_WINDOWS:
        subprocess.Popen(f'start "{title}" cmd /k {command}', shell=True, cwd=cwd)
    else:
        subprocess.Popen(command, shell=True, cwd=cwd)


if __name__ == "__main__":
    for title, command, cwd in SERVICES:
        print(f"Starting {title}...")
        launch(title, command, cwd)
    print("API: http://localhost:8000/docs   UI: http://localhost:3000")
