import subprocess
import sys


def main():
    api = subprocess.Popen([
        sys.executable,
        "-m", "uvicorn",
        "src.api.main:app",
        "--host", "127.0.0.1",
        "--port", "8000",
    ])

    try:
        subprocess.run([
            sys.executable,
            "-m", "src.frontend.app",
        ], check=True)

    finally:
        api.terminate()
        api.wait()


if __name__ == "__main__":
    main()