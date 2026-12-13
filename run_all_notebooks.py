"""
Run all Data Mining project notebooks sequentially, save all outputs,
and open all 3 executed notebooks live inside Jupyter Notebook.
Works cross-platform (Windows, macOS, Linux).
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import secrets
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

ROOT = Path(__file__).resolve().parent
NB_DIR = ROOT / "notebooks"
REQ_FILE = ROOT / "requirements.txt"

NOTEBOOKS = [
    ("Classification #4 - Customer Churn Prediction", NB_DIR / "01_classification_churn.ipynb", ROOT / "outputs" / "classification"),
    ("Regression #4     - Energy Consumption Prediction", NB_DIR / "02_regression_energy.ipynb", ROOT / "outputs" / "regression"),
    ("Association #2    - Product Recommendation System", NB_DIR / "03_association_retail.ipynb", ROOT / "outputs" / "association"),
]

REQUIRED_IMPORTS = [
    "numpy",
    "pandas",
    "matplotlib",
    "seaborn",
    "sklearn",
    "apyori",
    "nbformat",
    "nbclient",
    "ipykernel",
    "jupyter_client",
    "notebook",
]


def ensure_dependencies() -> None:
    missing = []
    for mod in REQUIRED_IMPORTS:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(mod)

    if not missing:
        return

    print(f"Missing packages detected: {', '.join(missing)}")
    if not REQ_FILE.exists():
        raise FileNotFoundError(f"Cannot install missing packages: {REQ_FILE} not found.")

    print(f"Installing dependencies from {REQ_FILE.name} ...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(REQ_FILE)])
    print("Dependencies installed successfully.\n")


def run_single_notebook(nb_path: Path) -> float:
    import nbformat
    from jupyter_client.manager import AsyncKernelManager
    from nbclient import NotebookClient

    class ActivePythonKernelManager(AsyncKernelManager):
        """Force Jupyter to launch ipykernel with the active sys.executable."""

        def format_kernel_cmd(self, extra_arguments=None):
            cmd = [sys.executable, "-m", "ipykernel_launcher", "-f", self.connection_file]
            if extra_arguments:
                cmd.extend(extra_arguments)
            return cmd

    t0 = time.time()
    nb = nbformat.read(nb_path, as_version=4)
    km = ActivePythonKernelManager()
    client = NotebookClient(
        nb,
        timeout=600,
        startup_timeout=120,
        km=km,
        resources={"metadata": {"path": str(nb_path.parent)}},
    )
    client.execute()
    nbformat.write(nb, nb_path)
    return time.time() - t0


def find_free_port(preferred: int = 8888) -> int:
    for port in [preferred] + list(range(preferred + 1, preferred + 50)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def launch_jupyter_and_open_notebooks() -> int:
    port = find_free_port(8888)
    token = secrets.token_hex(16)
    base_url = f"http://127.0.0.1:{port}"

    print("\nStarting Jupyter Notebook server ...")
    cmd = [
        sys.executable,
        "-m",
        "notebook",
        "--no-browser",
        f"--notebook-dir={NB_DIR}",
        f"--ServerApp.port={port}",
        "--ServerApp.port_retries=0",
        f"--ServerApp.token={token}",
        "--ServerApp.open_browser=False",
    ]
    proc = subprocess.Popen(cmd)

    # Wait until the Jupyter server responds
    ready = False
    for _ in range(60):
        if proc.poll() is not None:
            print("[ERROR] Jupyter Notebook exited unexpectedly.")
            return proc.returncode or 1
        try:
            with urllib.request.urlopen(f"{base_url}/api", timeout=1) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.5)

    if not ready:
        print("[ERROR] Timed out waiting for Jupyter Notebook server to start.")
        proc.terminate()
        return 1

    print(f"Jupyter Notebook is running at: {base_url}/tree?token={token}")
    print("Opening all 3 executed notebooks in your browser ...\n")

    for _, nb_path, _ in NOTEBOOKS:
        url = f"{base_url}/notebooks/{nb_path.name}?token={token}"
        print(f"  -> {url}")
        webbrowser.open_new_tab(url)
        time.sleep(0.4)

    print("\n" + "=" * 72)
    print("  Jupyter Notebook is open! Keep this window running while viewing.")
    print("  Press Ctrl+C (or close this window) when you are done.")
    print("=" * 72)

    try:
        return proc.wait()
    except KeyboardInterrupt:
        print("\nShutting down Jupyter Notebook server ...")
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute all project notebooks and open them in Jupyter Notebook.")
    parser.add_argument("--no-jupyter", action="store_true", help="Only execute notebooks without launching Jupyter Notebook UI.")
    args = parser.parse_args()

    print("=" * 72)
    print("  DATA MINING PROJECT - RUN ALL NOTEBOOKS IN JUPYTER")
    print("=" * 72)
    print(f"Project folder : {ROOT}")
    print(f"Python runtime : {sys.executable}\n")

    ensure_dependencies()

    total_start = time.time()
    results: list[tuple[str, float, Path]] = []

    for idx, (label, nb_path, out_dir) in enumerate(NOTEBOOKS, 1):
        if not nb_path.exists():
            print(f"[{idx}/{len(NOTEBOOKS)}] ERROR: Notebook not found -> {nb_path}")
            return 1

        print(f"[{idx}/{len(NOTEBOOKS)}] Running {label}")
        print(f"      Notebook: {nb_path.relative_to(ROOT)}")
        try:
            elapsed = run_single_notebook(nb_path)
        except Exception as exc:
            print(f"      FAILED: {exc}")
            return 1

        print(f"      DONE in {elapsed:.1f}s -> outputs saved to {out_dir.relative_to(ROOT)}/\n")
        results.append((label, elapsed, out_dir))

    total_elapsed = time.time() - total_start
    print("=" * 72)
    print(f"  ALL {len(results)} NOTEBOOKS EXECUTED SUCCESSFULLY in {total_elapsed:.1f}s!")
    print("=" * 72)
    for label, elapsed, out_dir in results:
        n_files = len(list(out_dir.glob("*"))) if out_dir.exists() else 0
        print(f"  * {label} ({elapsed:5.1f}s) | {n_files} output files in {out_dir.relative_to(ROOT)}/")
    print("=" * 72)

    if args.no_jupyter:
        return 0

    return launch_jupyter_and_open_notebooks()


if __name__ == "__main__":
    raise SystemExit(main())
