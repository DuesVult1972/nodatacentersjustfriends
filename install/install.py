"""One-file installer for Nodatacentersjustfriends (macOS and Windows).

    python install/install.py                 # coordinator + worker on this Mac
    python install/install.py --worker        # this machine is a friend's worker

The launchers next to this file (Mac-Install.command, Windows-Install.bat) just call
it, so there is one implementation to keep correct. Nothing is installed
system-wide; everything lives in .venv and this folder.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


def log(message: str) -> None:
    print(message, flush=True)


def fail(message: str) -> None:
    log("")
    log(f"INSTALL FAILED: {message}")
    log("Fix the cause above, then run the installer again.")
    sys.exit(1)


def find_python() -> str:
    if sys.version_info >= (3, 10):
        return sys.executable
    for candidate in ("python3.13", "python3.12", "python3.11", "py", "python3", "python"):
        found = shutil.which(candidate)
        if found:
            probe = subprocess.run([found, "-c",
                                    "import sys; print(sys.version_info >= (3, 10))"],
                                   capture_output=True, text=True)
            if probe.stdout.strip() == "True":
                return found
    fail("no Python 3.10+ found. Install it from python.org and run this again.")
    return ""


def venv_python() -> Path:
    venv = ROOT / ".venv"
    if not venv.exists():
        base = find_python()
        log(f"creating virtual environment with {base}")
        subprocess.run([base, "-m", "venv", str(venv)], check=False)
    candidate = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not candidate.exists():
        fail("could not create .venv (is python3-venv installed?)")
    return candidate


def install_deps(python: Path) -> None:
    log("installing dependencies (torch is large; a few minutes on first run)")
    subprocess.run([str(python), "-m", "pip", "install", "--quiet", "--upgrade", "pip"],
                   check=False)
    if os.name == "nt":
        subprocess.run([str(python), "-m", "pip", "install", "--quiet", "torch",
                        "--index-url", "https://download.pytorch.org/whl/cu124"],
                       check=False)
    else:
        subprocess.run([str(python), "-m", "pip", "install", "--quiet", "torch"],
                       check=False)
    subprocess.run([str(python), "-m", "pip", "install", "--quiet",
                    "transformers", "safetensors", "numpy"], check=False)
    probe = subprocess.run([str(python), "-c",
                            "import torch, transformers, safetensors, huggingface_hub"],
                           capture_output=True, text=True)
    if probe.returncode != 0:
        fail(f"dependencies are not importable: {probe.stderr.strip()[:400]}")


def device_report(python: Path) -> str:
    code = (
        "import torch\n"
        "if torch.cuda.is_available():\n"
        "    print('cuda:' + torch.cuda.get_device_name(0))\n"
        "elif torch.backends.mps.is_available():\n"
        "    print('mps')\n"
        "else:\n"
        "    print('cpu')\n"
    )
    out = subprocess.run([str(python), "-c", code], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def download_model(python: Path, repo: str, dest: Path) -> None:
    if (dest / "model.safetensors").exists() or (dest / "model.safetensors.index.json").exists():
        log(f"model already present: {dest}")
        return
    log(f"downloading {repo} into {dest} (~1.5 GB for 0.6B, ~28 GB for 14B)")
    dest.mkdir(parents=True, exist_ok=True)
    script = (
        "import sys\n"
        "from huggingface_hub import snapshot_download\n"
        "snapshot_download(sys.argv[1], local_dir=sys.argv[2],\n"
        "                  allow_patterns=['*.json', '*.txt', '*.safetensors'])\n"
    )
    result = subprocess.run([str(python), "-c", script, repo, str(dest)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        fail(f"model download failed: {result.stderr.strip()[:600]}")


def build_native_worker() -> None:
    if os.name == "nt" or not shutil.which("swiftc"):
        log("skipping the native Swift worker (needs macOS + swiftc) — optional")
        return
    script = ROOT / "swift" / "build-macos.sh"
    if not script.exists():
        return
    log("building the native Swift + Metal worker")
    result = subprocess.run([str(script)], cwd=ROOT / "swift", capture_output=True, text=True)
    if result.returncode != 0:
        log("  (native build failed; the Python worker still works)")


def write_coordinator_config(model_id: str, model_dir: Path, layers: list[int] | None,
                             memory_gb: float) -> Path:
    device = "mps" if platform.system() == "Darwin" else "cpu"
    node = {"name": platform.node() or "mac", "local": True, "device": device,
            "weight": 1, "memory_gb": memory_gb}
    if layers:
        node["layers"] = layers
    config = {
        "model_id": model_id,
        "model_path": str(model_dir),
        "dtype": "float32",
        "coordinator_device": device,
        "nodes": [node],
    }
    path = ROOT / "nodes.json"
    if path.exists():
        log(f"keeping the existing {path}")
        return path
    path.write_text(json.dumps(config, indent=2) + "\n")
    log(f"wrote {path} (single machine so far — add peers with the PC's snippet)")
    return path


def write_worker_bundle(model_id: str, model_dir: Path, layers: list[int] | None,
                        token: str, port: int, name: str) -> Path:
    layer_arg = f"{layers[0]}:{layers[1]}" if layers else "11:28"
    bat = ROOT / "Start-Worker.bat"
    python = ROOT / ".venv" / "Scripts" / "python.exe"
    bat.write_text(
        "@echo off\r\n"
        "title Nodatacentersjustfriends worker\r\n"
        f'cd /d "{ROOT}"\r\n'
        f'"{python}" -m mesh.worker --model "{model_dir}" --layers {layer_arg} '
        f"--device auto --dtype bfloat16 --threads 4 --name {name} --host 0.0.0.0 "
        f"--port {port} --token={token} --model-id {model_id}\r\n"
        "pause\r\n"
    )
    snippet = {
        "name": name,
        "host": "<this PC's Tailscale IP, e.g. 100.64.1.20>",
        "port": port,
        "token": token,
        "device": "cuda",
        "layers": [int(layer_arg.split(":")[0]), int(layer_arg.split(":")[1])],
        "weight": 2,
        "memory_gb": 20,
    }
    snippet_path = ROOT / "node-snippet.json"
    snippet_path.write_text(json.dumps(snippet, indent=2) + "\n")
    return snippet_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Install Nodatacentersjustfriends on this machine")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--worker", action="store_true",
                        help="this machine only serves layers (a friend's PC)")
    parser.add_argument("--layers", default=None, help="a:b assigned by the coordinator")
    parser.add_argument("--port", type=int, default=9101)
    parser.add_argument("--name", default=None)
    parser.add_argument("--token", default=None)
    parser.add_argument("--memory-gb", type=float, default=12.0)
    parser.add_argument("--skip-deps", action="store_true")
    parser.add_argument("--no-prompt", action="store_true")
    args = parser.parse_args(argv)

    log(f"Nodatacentersjustfriends installer — {platform.system()} {platform.machine()}")
    log(f"repo: {ROOT}")
    python = venv_python()
    if not args.skip_deps:
        install_deps(python)
    device = device_report(python)
    log(f"compute: {device}")
    if args.worker and device == "cpu":
        log("WARNING: no GPU detected — this peer will be slow. That is fine for a"
            " first test but not for a real workload.")
    if args.worker and device.startswith("cuda") is False and os.name == "nt":
        log("WARNING: torch.cuda is not available. Reinstall the CUDA wheel:")
        log("  .venv\\Scripts\\pip install torch --index-url "
            "https://download.pytorch.org/whl/cu124")

    model_dir = Path(args.model_dir) if args.model_dir else ROOT / "models" / args.model.split("/")[-1]
    download_model(python, args.model, model_dir)
    model_id = args.model.split("/")[-1].lower()

    layers = None
    if args.layers:
        try:
            start, end = (int(v) for v in args.layers.split(":"))
        except ValueError:
            fail("--layers must look like 11:28")
        layers = [start, end]

    if args.worker:
        token = args.token or secrets.token_urlsafe(24)
        name = args.name or (platform.node() or "worker")
        build_native_worker()
        snippet = write_worker_bundle(model_id, model_dir, layers, token, args.port, name)
        log("")
        log("Worker is ready. Start it by double-clicking 'Start-Worker.bat'.")
        log("Then send this file to the coordinator (it contains the token):")
        log(f"  {snippet}")
        log("Replace <this PC's Tailscale IP> with the address from `tailscale ip -4`.")
    else:
        build_native_worker()
        config = write_coordinator_config(model_id, model_dir, layers, args.memory_gb)
        log("")
        log("Ready. Next:")
        log("  1. double-click install/Mac-Start.command  (chat window, local only)")
        log("  2. to add friends' PCs, paste their node-snippet.json entry into")
        log(f"     {config.name}, then double-click install/Mac-Start-Cluster.command")
        log("  3. check the split with:  python -m mesh.cli plan --config "
            f"{model_dir}/config.json --nodes nodes.json")

    if args.no_prompt:
        return 0
    input("\nPress return to close… ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
