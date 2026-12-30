#!/usr/bin/env python3
"""
Add Voicebox "start", "stop" and "restart" entries to the app menu / desktop.

    python scripts/install_launcher.py              # install
    python scripts/install_launcher.py --uninstall  # remove

Windows: shortcuts on the Desktop and in the Start menu (no console window).
Linux:   .desktop entries in the app drawer (right-click "Voicebox" for Stop
         and Restart), plus a separate "Stop Voicebox" entry and, if you have
         a ~/Desktop folder, icons there.

"Voicebox" opens the launcher window (start/stop, launch options, log);
"Stop Voicebox" shuts the server down without opening it.

Usually run through `just install-launcher`, which uses the project's venv.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LAUNCHER = REPO / "scripts" / "voicebox_launcher.py"
IS_WINDOWS = os.name == "nt"

# (display name, launcher command, where: "both" = desktop + menu, "menu" = menu only)
ENTRIES = [
    ("Voicebox", "gui", "both"),  # the launcher window
    ("Stop Voicebox", "stop", "both"),  # quick stop without opening the window
]


def _ps_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


# ── Windows ─────────────────────────────────────────────────────────────────


def windows_dirs() -> tuple[Path, Path]:
    def folder(name: str) -> Path:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", f"[Environment]::GetFolderPath('{name}')"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return Path(out)

    return folder("Desktop"), folder("Programs")


def windows_python() -> Path:
    # pythonw.exe = same interpreter without a console window
    exe = Path(sys.executable)
    pythonw = exe.with_name("pythonw.exe")
    return pythonw if pythonw.is_file() else exe


def windows_install() -> None:
    desktop, programs = windows_dirs()
    icon = REPO / "tauri" / "src-tauri" / "icons" / "icon.ico"
    pythonw = windows_python()

    lines = ["$sh = New-Object -ComObject WScript.Shell"]
    q = '"'  # (no backslashes inside f-string expressions: Python < 3.12)
    for name, command, where in ENTRIES:
        targets = [programs] + ([desktop] if where == "both" else [])
        for folder in targets:
            lnk = folder / f"{name}.lnk"
            lines += [
                f"$s = $sh.CreateShortcut({_ps_quote(str(lnk))})",
                f"$s.TargetPath = {_ps_quote(str(pythonw))}",
                "$s.Arguments = " + _ps_quote(f"{q}{LAUNCHER}{q} {command}"),
                f"$s.WorkingDirectory = {_ps_quote(str(REPO))}",
                f"$s.Description = {_ps_quote(name)}",
                f"$s.IconLocation = {_ps_quote(str(icon))}" if icon.is_file() else "",
                "$s.Save()",
            ]
            print(f"  {lnk}")
    subprocess.run(["powershell", "-NoProfile", "-Command", "\n".join(lines)], check=True)
    print("Done. Search for 'Voicebox' in the Start menu, or use the desktop icons.")


def windows_uninstall() -> None:
    desktop, programs = windows_dirs()
    for name, _command, _where in ENTRIES:
        for folder in (desktop, programs):
            lnk = folder / f"{name}.lnk"
            if lnk.exists():
                lnk.unlink()
                print(f"Removed {lnk}")


# ── Linux ───────────────────────────────────────────────────────────────────


def linux_apps_dir() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "applications"


def _exec(command: str) -> str:
    return f'"{sys.executable}" "{LAUNCHER}" {command}'


def linux_entries() -> dict[str, str]:
    icon = REPO / "tauri" / "src-tauri" / "icons" / "128x128.png"
    icon_line = f"Icon={icon}\n" if icon.is_file() else "Icon=audio-input-microphone\n"
    return {
        "voicebox.desktop": (
            "[Desktop Entry]\nType=Application\nName=Voicebox\n"
            "Comment=Local AI voice studio\n"
            f"Exec={_exec('gui')}\n{icon_line}"
            "Terminal=false\nCategories=AudioVideo;Audio;\nStartupNotify=false\n"
            "Actions=Stop;Restart;\n\n"
            f"[Desktop Action Stop]\nName=Stop Voicebox\nExec={_exec('stop')}\n\n"
            f"[Desktop Action Restart]\nName=Restart Voicebox\nExec={_exec('restart')}\n"
        ),
        "voicebox-stop.desktop": (
            "[Desktop Entry]\nType=Application\nName=Stop Voicebox\n"
            "Comment=Shut down the Voicebox server and free the GPU\n"
            f"Exec={_exec('stop')}\n{icon_line}"
            "Terminal=false\nCategories=AudioVideo;Audio;\nStartupNotify=false\n"
        ),
    }


def linux_install() -> None:
    apps = linux_apps_dir()
    apps.mkdir(parents=True, exist_ok=True)
    desktop_dir = Path.home() / "Desktop"
    for filename, text in linux_entries().items():
        path = apps / filename
        path.write_text(text)
        path.chmod(0o755)
        print(f"  {path}")
        if desktop_dir.is_dir():
            copy = desktop_dir / filename
            shutil.copyfile(path, copy)
            copy.chmod(0o755)
            if shutil.which("gio"):  # GNOME/COSMIC: let the icon launch without a prompt
                subprocess.run(["gio", "set", str(copy), "metadata::trusted", "true"], capture_output=True)
            print(f"  {copy}")
    if shutil.which("update-desktop-database"):
        subprocess.run(["update-desktop-database", str(apps)], capture_output=True)
    print("Done. Search for 'Voicebox' in your app launcher; right-click it for Stop / Restart.")


def linux_uninstall() -> None:
    for filename in linux_entries():
        for folder in (linux_apps_dir(), Path.home() / "Desktop"):
            path = folder / filename
            if path.exists():
                path.unlink()
                print(f"Removed {path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uninstall", action="store_true")
    args = parser.parse_args()

    if not (IS_WINDOWS or sys.platform.startswith("linux")):
        print("Only Windows and Linux are supported.", file=sys.stderr)
        return 1

    action = (windows_uninstall if IS_WINDOWS else linux_uninstall) if args.uninstall else (
        windows_install if IS_WINDOWS else linux_install
    )
    action()
    return 0


if __name__ == "__main__":
    sys.exit(main())
