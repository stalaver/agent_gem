"""Helpers to detect, install, and wait for a local Ollama API."""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import time

import httpx

DEFAULT_OLLAMA_BASE = "http://127.0.0.1:11434"


def ollama_binary() -> str | None:
    return shutil.which("ollama")


def ollama_api_up(base_url: str = DEFAULT_OLLAMA_BASE, timeout: float = 2.0) -> bool:
    base = base_url.rstrip("/")
    try:
        r = httpx.get(f"{base}/api/tags", timeout=timeout)
        return r.status_code == 200
    except httpx.HTTPError:
        return False
    except Exception:
        return False


def run_install_ollama_macos_brew() -> bool:
    brew = shutil.which("brew")
    if not brew:
        return False
    r = subprocess.run([brew, "install", "ollama"], capture_output=True, text=True)
    return r.returncode == 0


def run_install_ollama_windows_winget() -> bool:
    winget = shutil.which("winget")
    if not winget:
        return False
    r = subprocess.run(
        [
            winget,
            "install",
            "-e",
            "--id",
            "Ollama.Ollama",
            "--accept-package-agreements",
            "--accept-source-agreements",
        ],
        capture_output=True,
        text=True,
    )
    return r.returncode == 0


def run_install_ollama_linux_curl() -> bool:
    r = subprocess.run(
        ["sh", "-c", "curl -fsSL https://ollama.com/install.sh | sh"],
        capture_output=True,
        text=True,
    )
    return r.returncode == 0


def install_ollama_for_platform() -> bool:
    system = platform.system()
    if system == "Darwin":
        return run_install_ollama_macos_brew()
    if system == "Windows":
        return run_install_ollama_windows_winget()
    if system == "Linux":
        return run_install_ollama_linux_curl()
    return False


def open_ollama_app_macos() -> bool:
    if platform.system() != "Darwin":
        return False
    r = subprocess.run(["open", "-a", "Ollama"], capture_output=True)
    return r.returncode == 0


def spawn_ollama_serve() -> subprocess.Popen[bytes] | None:
    binary = ollama_binary()
    if not binary:
        return None
    args = [binary, "serve"]
    if sys.platform == "win32":
        return subprocess.Popen(
            args,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
    return subprocess.Popen(
        args,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def wait_for_api(
    base_url: str = DEFAULT_OLLAMA_BASE,
    total_seconds: float = 90.0,
    poll_interval: float = 1.5,
) -> bool:
    deadline = time.time() + total_seconds
    while time.time() < deadline:
        if ollama_api_up(base_url):
            return True
        time.sleep(poll_interval)
    return False
