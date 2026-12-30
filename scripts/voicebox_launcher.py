#!/usr/bin/env python3
"""
Start, stop and restart Voicebox without a console window.

    voicebox_launcher.py start     # (default) start the server and open the UI
    voicebox_launcher.py stop      # shut it down
    voicebox_launcher.py restart
    voicebox_launcher.py status    # shows the local and LAN addresses
    voicebox_launcher.py build     # rebuild the web UI now
    voicebox_launcher.py gui       # launcher window (options, start/stop, tray-less minimize)

How it works: the backend serves the built web UI from the same port when a
``frontend/`` folder exists (the Docker setup uses this), so one hidden
process is all there is. The UI is built from ``web/`` on first start and
rebuilt automatically when its sources change (for example after a git pull).

LAN sharing is on by default: the server listens on all interfaces, so other
devices can open ``http://<this-machine-ip>:17493``. Pass ``--local-only`` (or
set VOICEBOX_LAN=0) to listen on this machine only. The API has no login, so
only use LAN mode on a network you trust. The OS firewall must allow port
17493 for other devices to connect.

Standard library only. Run it with the project's venv python (pythonw.exe on
Windows, so no console appears); ``scripts/install_launcher.py`` sets up the
shortcuts. Server output goes to ``data/launcher/server.log``.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PORT = 17493
HOST_URL = f"http://127.0.0.1:{PORT}"
STATE_DIR = REPO / "data" / "launcher"
PID_FILE = STATE_DIR / "server.pid"
LOG_FILE = STATE_DIR / "server.log"
FRONTEND_DIR = REPO / "frontend"
WEB_DIR = REPO / "web"
IS_WINDOWS = os.name == "nt"
START_TIMEOUT_S = 180


# ── messages ────────────────────────────────────────────────────────────────


def notify(message: str, error: bool = False) -> None:
    """Tell the user something when there is no console to print to."""
    print(message, file=sys.stderr if error else sys.stdout)
    title = "Voicebox"
    try:
        if IS_WINDOWS:
            import ctypes

            # MB_OK | MB_ICONERROR / MB_ICONINFORMATION | MB_SETFOREGROUND
            flags = 0x10 if error else 0x40
            ctypes.windll.user32.MessageBoxW(None, message, title, flags | 0x10000)
        elif shutil.which("notify-send"):
            subprocess.run(["notify-send", title, message], timeout=5, check=False)
    except Exception:  # noqa: BLE001 - never fail because a notification failed
        pass


class LauncherError(Exception):
    pass


# ── settings (shared by the window and the command line) ───────────────────

SETTINGS_FILE = STATE_DIR / "settings.json"
DEFAULT_SETTINGS = {
    "lan": True,  # listen on all interfaces so other devices can connect
    "open_browser": True,  # open the UI in the browser once the server is up
    "auto_start": False,  # window only: start the server when the launcher opens
    "force_cpu": False,  # VOICEBOX_FORCE_CPU=1
    "keep_models_loaded": False,  # VOICEBOX_KEEP_MODELS_LOADED=1 (skip engine-switch unloading)
    "models_dir": "",  # VOICEBOX_MODELS_DIR (blank = default)
    "extra_env": "",  # "KEY=VALUE" pairs, one per line or separated by ;
    "on_close": "ask",  # window only: ask | minimize | exit
    "stop_on_exit": True,  # window only: stop the server when the launcher exits
}


def load_settings() -> dict:
    settings = dict(DEFAULT_SETTINGS)
    try:
        saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        settings.update({k: v for k, v in saved.items() if k in DEFAULT_SETTINGS})
    except (OSError, ValueError):
        pass
    return settings


def save_settings(settings: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def parse_extra_env(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in text.replace(";", "\n").splitlines():
        key, sep, value = part.strip().partition("=")
        key = key.strip()
        if sep and key and key.replace("_", "").isalnum():
            out[key] = value.strip()
    return out


def server_env(settings: dict) -> dict[str, str]:
    env = dict(os.environ)
    if settings.get("force_cpu"):
        env["VOICEBOX_FORCE_CPU"] = "1"
    if settings.get("keep_models_loaded"):
        env["VOICEBOX_KEEP_MODELS_LOADED"] = "1"
    if str(settings.get("models_dir", "")).strip():
        env["VOICEBOX_MODELS_DIR"] = str(settings["models_dir"]).strip()
    env.update(parse_extra_env(str(settings.get("extra_env", ""))))
    return env


# ── server state ────────────────────────────────────────────────────────────


def lan_enabled(settings: dict, local_only: bool = False) -> bool:
    if local_only:
        return False
    if os.environ.get("VOICEBOX_LAN", "").strip().lower() in ("0", "false", "no", "off"):
        return False
    return bool(settings.get("lan", True))


def lan_ip() -> str | None:
    import socket

    try:  # no packets are sent; this just asks the OS which interface routes out
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
        return None if ip.startswith("127.") else ip
    except OSError:
        return None


def is_healthy(timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"{HOST_URL}/health", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:  # noqa: BLE001
        return False


def read_pid() -> int | None:
    try:
        return int(PID_FILE.read_text().strip())
    except (OSError, ValueError):
        return None


def pid_alive(pid: int) -> bool:
    if IS_WINDOWS:
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        ).stdout
        return f'"{pid}"' in out
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def kill_tree(pid: int) -> None:
    if IS_WINDOWS:
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        return
    import signal

    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    for _ in range(50):
        if not pid_alive(pid):
            return
        time.sleep(0.1)
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


# ── python / web UI ─────────────────────────────────────────────────────────


def venv_python() -> Path:
    override = os.environ.get("VOICEBOX_PYTHON")
    if override:
        return Path(override)
    if IS_WINDOWS:
        return REPO / "backend" / "venv" / "Scripts" / "python.exe"
    return REPO / "backend" / "venv" / "bin" / "python"


def newest_mtime(*roots: Path) -> float:
    newest = 0.0
    skip = {"node_modules", "dist", ".git"}
    for root in roots:
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in skip]
            for name in filenames:
                try:
                    newest = max(newest, os.path.getmtime(os.path.join(dirpath, name)))
                except OSError:
                    pass
    return newest


def ui_is_stale() -> bool:
    index = FRONTEND_DIR / "index.html"
    if not index.is_file():
        return True
    sources = newest_mtime(REPO / "app" / "src", WEB_DIR / "src", WEB_DIR / "index.html")
    return sources > index.stat().st_mtime


def build_ui() -> None:
    bun = shutil.which("bun")
    if not bun:
        raise LauncherError(
            "bun was not found on PATH, so the web UI can't be built. "
            "Install bun (https://bun.sh) or run `just setup`."
        )
    if not (REPO / "node_modules").is_dir():
        run_logged([bun, "install"], REPO, "installing web dependencies")
    # vite only: `bun run build` also runs tsc, which has upstream type errors.
    run_logged([bun, "x", "--bun", "vite", "build"], WEB_DIR, "building the web UI")

    dist = WEB_DIR / "dist"
    if not (dist / "index.html").is_file():
        raise LauncherError(f"The web build produced no index.html (see {LOG_FILE}).")
    if FRONTEND_DIR.exists():
        shutil.rmtree(FRONTEND_DIR)
    shutil.copytree(dist, FRONTEND_DIR)


def run_logged(cmd: list[str], cwd: Path, what: str) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "ab") as log:
        log.write(f"\n=== {what}: {' '.join(cmd)}\n".encode())
        kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if IS_WINDOWS else {}
        proc = subprocess.run(cmd, cwd=cwd, stdout=log, stderr=log, stdin=subprocess.DEVNULL, **kwargs)
    if proc.returncode != 0:
        raise LauncherError(f"Failed while {what}. See {LOG_FILE}")


# ── commands ────────────────────────────────────────────────────────────────


def cmd_build(_args) -> None:
    build_ui()
    notify("Web UI built.")


def start_server(settings: dict, local_only: bool = False, status=lambda msg: None) -> None:
    """Make sure the server is running; return once it answers /health.

    ``status`` receives short progress messages (the window shows them).
    """
    if is_healthy():
        return

    python = venv_python()
    if not python.is_file():
        raise LauncherError(f"No Python environment at {python}. Run `just setup` in {REPO} first.")

    pid = read_pid()
    if not (pid and pid_alive(pid)):
        if ui_is_stale():
            status("Building the web UI (first start, or after an update)...")
            build_ui()

        STATE_DIR.mkdir(parents=True, exist_ok=True)
        host = "0.0.0.0" if lan_enabled(settings, local_only) else "127.0.0.1"
        cmd = [str(python), "-m", "uvicorn", "backend.main:app", "--host", host, "--port", str(PORT)]
        log = open(LOG_FILE, "ab")
        log.write(f"\n=== {time.ctime()} starting: {' '.join(cmd)}\n".encode())
        log.flush()
        kwargs: dict = {}
        if IS_WINDOWS:
            kwargs["creationflags"] = (
                subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
            )
        else:
            kwargs["start_new_session"] = True
        status("Starting the server...")
        proc = subprocess.Popen(
            cmd, cwd=REPO, env=server_env(settings), stdin=subprocess.DEVNULL, stdout=log, stderr=log, **kwargs
        )
        PID_FILE.write_text(str(proc.pid))
        pid = proc.pid

    deadline = time.time() + START_TIMEOUT_S
    while time.time() < deadline:
        if is_healthy():
            return
        if pid and not pid_alive(pid):
            raise LauncherError(f"Voicebox stopped right after starting. See {LOG_FILE}")
        time.sleep(1)
    raise LauncherError(f"Voicebox did not respond within {START_TIMEOUT_S}s. See {LOG_FILE}")


def stop_server() -> bool:
    """Shut the server down. Returns whether anything was running."""
    pid = read_pid()
    was_running = is_healthy() or bool(pid and pid_alive(pid))

    if is_healthy():
        try:  # graceful: the backend unloads its models on SIGTERM
            req = urllib.request.Request(f"{HOST_URL}/shutdown", method="POST")
            urllib.request.urlopen(req, timeout=5).read()
        except Exception:  # noqa: BLE001
            pass
        for _ in range(100):
            if not is_healthy(timeout=0.5):
                break
            time.sleep(0.1)

    if pid and pid_alive(pid):
        time.sleep(1)
        if pid_alive(pid):
            kill_tree(pid)

    PID_FILE.unlink(missing_ok=True)

    if is_healthy(timeout=1):
        raise LauncherError(
            "Voicebox is still running, and it wasn't started by this launcher. "
            "Close whatever started it (a terminal running `just dev`, for example)."
        )
    return was_running


def cmd_start(args) -> None:
    settings = load_settings()
    start_server(settings, local_only=args.local_only)
    if settings["open_browser"] and not args.no_browser:
        webbrowser.open(HOST_URL)


def cmd_stop(args) -> None:
    was_running = stop_server()
    if not args.quiet:
        notify("Voicebox stopped." if was_running else "Voicebox was not running.")


def cmd_restart(args) -> None:
    args.quiet = True
    cmd_stop(args)
    cmd_start(args)


def cmd_gui(_args) -> None:
    try:
        from voicebox_launcher_gui import run  # same folder
    except ImportError as exc:
        raise LauncherError(
            f"The launcher window needs Tkinter ({exc}). "
            "Arch/CachyOS: sudo pacman -S tk. Debian/Ubuntu: sudo apt install python3-tk. "
            "You can still use `start` and `stop`."
        ) from exc
    run()


def cmd_status(_args) -> None:
    if is_healthy():
        try:
            with urllib.request.urlopen(f"{HOST_URL}/health", timeout=3) as resp:
                info = json.load(resp)
            detail = f" (device: {info.get('gpu_type') or info.get('backend_type') or 'unknown'})"
        except Exception:  # noqa: BLE001
            detail = ""
        ip = lan_ip()
        lan = f"\nOn your network: http://{ip}:{PORT}" if ip else ""
        notify(f"Voicebox is running at {HOST_URL}{detail}{lan}")
    else:
        notify("Voicebox is not running.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Start/stop Voicebox")
    parser.add_argument("command", nargs="?", default="start", choices=["start", "stop", "restart", "status", "build", "gui"])
    parser.add_argument("--no-browser", action="store_true", help="don't open the browser")
    parser.add_argument(
        "--local-only", action="store_true", help="listen on this machine only (default: LAN sharing on)"
    )
    parser.add_argument("--quiet", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    commands = {
        "start": cmd_start,
        "stop": cmd_stop,
        "restart": cmd_restart,
        "status": cmd_status,
        "build": cmd_build,
        "gui": cmd_gui,
    }
    try:
        commands[args.command](args)
    except LauncherError as exc:
        notify(str(exc), error=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
