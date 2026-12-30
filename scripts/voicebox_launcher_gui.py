"""
Voicebox launcher window (Tkinter, standard library only).

Start / stop / restart the server, set launch options, watch the log. Closing
the window asks whether to minimize it to the taskbar or exit (and can
remember the answer). Opened by `voicebox_launcher.py gui`.
"""

import queue
import socket
import sys
import threading
import tkinter as tk
import webbrowser
from tkinter import filedialog, messagebox, ttk

import voicebox_launcher as core

SINGLETON_PORT = 17495  # a second launch asks the first window to come forward
LAUNCH_KEYS = ("lan", "force_cpu", "keep_models_loaded", "models_dir", "extra_env")
LOG_LINES = 300

BG = "#16181d"
PANEL = "#1f2229"
FG = "#e6e8ec"
MUTED = "#9aa1ad"
ACCENT = "#5b8def"
GOOD = "#3ecf8e"
WARN = "#f2b84b"
BAD = "#ef6a6a"


class LauncherWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.settings = core.load_settings()
        self.events: "queue.Queue[tuple]" = queue.Queue()
        self.state = "stopped"  # stopped | starting | running | stopping
        self.busy = False
        self.started_with: dict | None = None  # launch options of the server we started
        self.log_pos = 0

        root.title("Voicebox")
        root.configure(bg=BG)
        root.minsize(580, 660)
        root.geometry("600x780")
        self._set_icon()
        self._style()
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.vars_changed = False
        self.root.after(200, self._pump)
        self.root.after(100, self._poll_health)
        self.root.after(500, self._tail_log)
        if self.settings["auto_start"]:
            self.root.after(300, self.start)

    # ── look ────────────────────────────────────────────────────────────────

    def _set_icon(self) -> None:
        icons = core.REPO / "tauri" / "src-tauri" / "icons"
        try:
            if core.IS_WINDOWS:
                import ctypes

                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Voicebox.Launcher")
                self.root.iconbitmap(str(icons / "icon.ico"))
            else:
                self._icon = tk.PhotoImage(file=str(icons / "128x128.png"))
                self.root.iconphoto(True, self._icon)
        except Exception:  # noqa: BLE001 - a missing icon is cosmetic
            pass

    def _style(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=FG, fieldbackground=PANEL, bordercolor=PANEL)
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=FG)
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("Title.TLabel", font=("TkDefaultFont", 16, "bold"))
        style.configure("Status.TLabel", font=("TkDefaultFont", 11, "bold"))
        line = "#2f3440"
        style.configure(
            "TCheckbutton", background=BG, foreground=FG, indicatorbackground=PANEL,
            indicatorforeground=ACCENT, bordercolor=line, lightcolor=line, darkcolor=line,
        )
        style.map(
            "TCheckbutton", background=[("active", BG)],
            indicatorbackground=[("selected", ACCENT), ("active", "#2a2e37")],
            indicatorforeground=[("selected", "white")],
        )
        style.configure("TLabelframe", background=BG, bordercolor=line, lightcolor=line, darkcolor=line)
        style.configure("TLabelframe.Label", background=BG, foreground=MUTED)
        style.configure("TEntry", insertcolor=FG, bordercolor=line, lightcolor=line, darkcolor=line, padding=4)
        style.configure(
            "TCombobox", fieldbackground=PANEL, background=PANEL, foreground=FG, arrowcolor=FG,
            bordercolor=line, lightcolor=line, darkcolor=line, selectbackground=PANEL, selectforeground=FG,
        )
        style.map("TCombobox", fieldbackground=[("readonly", PANEL)], foreground=[("readonly", FG)])
        self.root.option_add("*TCombobox*Listbox.background", PANEL)
        self.root.option_add("*TCombobox*Listbox.foreground", FG)
        self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
        style.configure(
            "Vertical.TScrollbar", background=PANEL, troughcolor=BG, bordercolor=BG,
            arrowcolor=MUTED, lightcolor=PANEL, darkcolor=PANEL,
        )
        style.configure("TButton", background=PANEL, foreground=FG, padding=(12, 6), borderwidth=0)
        style.map("TButton", background=[("active", "#2a2e37"), ("disabled", BG)], foreground=[("disabled", MUTED)])
        style.configure("Accent.TButton", background=ACCENT, foreground="white")
        style.map("Accent.TButton", background=[("active", "#4a7be0"), ("disabled", "#2c3b5c")])

    def _build(self) -> None:
        pad = {"padx": 16}
        top = ttk.Frame(self.root)
        top.pack(fill="x", pady=(16, 4), **pad)
        ttk.Label(top, text="Voicebox", style="Title.TLabel").pack(side="left")
        self.status_label = ttk.Label(top, text="Stopped", style="Status.TLabel")
        self.status_label.pack(side="right")
        self.dot = tk.Canvas(top, width=12, height=12, bg=BG, highlightthickness=0)
        self.dot.pack(side="right", padx=(0, 6))
        self.dot_id = self.dot.create_oval(1, 1, 11, 11, fill=MUTED, outline="")

        self.url_label = ttk.Label(self.root, text="", style="Muted.TLabel", cursor="hand2")
        self.url_label.pack(anchor="w", **pad)
        self.url_label.bind("<Button-1>", lambda _e: self.open_ui())
        self.lan_label = ttk.Label(self.root, text="", style="Muted.TLabel", cursor="hand2")
        self.lan_label.pack(anchor="w", **pad)
        self.lan_label.bind("<Button-1>", lambda _e: self._copy(self.lan_label.cget("text")))

        buttons = ttk.Frame(self.root)
        buttons.pack(fill="x", pady=12, **pad)
        self.start_btn = ttk.Button(buttons, text="Start", style="Accent.TButton", command=self.start)
        self.stop_btn = ttk.Button(buttons, text="Stop", command=self.stop)
        self.restart_btn = ttk.Button(buttons, text="Restart", command=self.restart)
        self.open_btn = ttk.Button(buttons, text="Open in browser", width=16, command=self.open_ui)
        for b in (self.start_btn, self.stop_btn, self.restart_btn, self.open_btn):
            b.pack(side="left", padx=(0, 8))

        self.notice = ttk.Label(self.root, text="", foreground=WARN, wraplength=560)
        self.notice.pack(anchor="w", **pad)

        options = ttk.LabelFrame(self.root, text="Launch options")
        options.pack(fill="x", pady=(4, 8), **pad)
        self.vars: dict[str, tk.Variable] = {}

        def check(key: str, text: str) -> None:
            var = tk.BooleanVar(value=bool(self.settings[key]))
            self.vars[key] = var
            ttk.Checkbutton(options, text=text, variable=var, command=self._save).pack(anchor="w", padx=10, pady=2)

        check("lan", "Share on the local network (other devices can connect)")
        check("force_cpu", "Force CPU (ignore the GPU)")
        check("keep_models_loaded", "Keep models loaded when switching engines (uses more VRAM)")
        check("open_browser", "Open the browser after starting")

        row = ttk.Frame(options)
        row.pack(fill="x", padx=10, pady=(6, 2))
        ttk.Label(row, text="Models folder").pack(side="left")
        self.vars["models_dir"] = tk.StringVar(value=self.settings["models_dir"])
        entry = ttk.Entry(row, textvariable=self.vars["models_dir"])
        entry.pack(side="left", fill="x", expand=True, padx=8)
        entry.bind("<FocusOut>", lambda _e: self._save())
        ttk.Button(row, text="Browse", command=self._browse_models).pack(side="left")

        row = ttk.Frame(options)
        row.pack(fill="x", padx=10, pady=(2, 8))
        ttk.Label(row, text="Extra environment").pack(side="left")
        self.vars["extra_env"] = tk.StringVar(value=self.settings["extra_env"])
        entry = ttk.Entry(row, textvariable=self.vars["extra_env"])
        entry.pack(side="left", fill="x", expand=True, padx=8)
        entry.bind("<FocusOut>", lambda _e: self._save())
        ttk.Label(
            options,
            text="Extra environment: KEY=VALUE pairs separated by ;\nOptions apply the next time the server starts.",
            style="Muted.TLabel",
        ).pack(anchor="w", padx=10, pady=(0, 8))

        launcher = ttk.LabelFrame(self.root, text="This launcher")
        launcher.pack(fill="x", pady=(0, 8), **pad)
        for key, text in (
            ("auto_start", "Start the server when this launcher opens"),
            ("stop_on_exit", "Stop the server when I exit the launcher"),
        ):
            var = tk.BooleanVar(value=bool(self.settings[key]))
            self.vars[key] = var
            ttk.Checkbutton(launcher, text=text, variable=var, command=self._save).pack(anchor="w", padx=10, pady=2)
        row = ttk.Frame(launcher)
        row.pack(fill="x", padx=10, pady=(2, 8))
        ttk.Label(row, text="When I click X").pack(side="left")
        self.close_var = tk.StringVar(value=self.settings["on_close"])
        combo = ttk.Combobox(row, textvariable=self.close_var, state="readonly", width=12, values=["ask", "minimize", "exit"])
        combo.pack(side="left", padx=8)
        combo.bind("<<ComboboxSelected>>", lambda _e: self._save())

        log_frame = ttk.LabelFrame(self.root, text="Server log")
        log_frame.pack(fill="both", expand=True, pady=(0, 16), **pad)
        self.log = tk.Text(log_frame, height=10, bg=PANEL, fg=MUTED, relief="flat", highlightthickness=0, wrap="none", state="disabled", font=("TkFixedFont", 9))
        scroll = ttk.Scrollbar(log_frame, command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.log.pack(fill="both", expand=True, padx=(8, 0), pady=8)
        self._refresh_buttons()

    # ── settings ────────────────────────────────────────────────────────────

    def _save(self) -> None:
        for key, var in self.vars.items():
            self.settings[key] = var.get()
        self.settings["on_close"] = self.close_var.get()
        core.save_settings(self.settings)
        self._refresh_notice()

    def _browse_models(self) -> None:
        folder = filedialog.askdirectory(title="Models folder")
        if folder:
            self.vars["models_dir"].set(folder)
            self._save()

    def _launch_signature(self) -> dict:
        return {k: self.settings[k] for k in LAUNCH_KEYS}

    def _refresh_notice(self) -> None:
        stale = self.state == "running" and self.started_with is not None and self.started_with != self._launch_signature()
        self.notice.config(text="Launch options changed. Restart the server to apply them." if stale else "")

    # ── actions ─────────────────────────────────────────────────────────────

    def _run(self, work, done=None) -> None:
        if self.busy:
            return
        self.busy = True
        self._refresh_buttons()

        def target():
            try:
                work()
                self.events.put(("done", done, None))
            except core.LauncherError as exc:
                self.events.put(("done", None, str(exc)))
            except Exception as exc:  # noqa: BLE001
                self.events.put(("done", None, f"{type(exc).__name__}: {exc}"))

        threading.Thread(target=target, daemon=True).start()

    def start(self) -> None:
        self._save()
        self.state = "starting"
        self.status_text = "Starting..."
        snapshot = self._launch_signature()

        def work():
            core.start_server(self.settings, status=lambda m: self.events.put(("status", m)))
            self.started_with = snapshot

        self._run(work, done=lambda: self.settings["open_browser"] and self.open_ui())
        self._paint()

    def stop(self) -> None:
        self.state = "stopping"
        self._run(lambda: core.stop_server())
        self._paint()

    def restart(self) -> None:
        self._save()
        self.state = "stopping"
        snapshot = self._launch_signature()

        def work():
            core.stop_server()
            self.events.put(("state", "starting"))
            core.start_server(self.settings, status=lambda m: self.events.put(("status", m)))
            self.started_with = snapshot

        self._run(work)
        self._paint()

    def open_ui(self) -> None:
        webbrowser.open(core.HOST_URL)

    def _copy(self, text: str) -> None:
        url = text.replace("On your network: ", "").strip()
        self.root.clipboard_clear()
        self.root.clipboard_append(url)

    # ── window close ────────────────────────────────────────────────────────

    def on_close(self) -> None:
        choice = self.settings["on_close"]
        if choice == "ask":
            choice = self._ask_close()
        if choice == "minimize":
            self.root.iconify()
        elif choice == "exit":
            self._exit()

    def _ask_close(self) -> str:
        dialog = tk.Toplevel(self.root)
        dialog.title("Close Voicebox launcher")
        dialog.configure(bg=BG)
        dialog.transient(self.root)
        dialog.resizable(False, False)
        result = {"choice": "cancel"}
        remember = tk.BooleanVar(value=False)

        running = self.state in ("running", "starting")
        text = "Minimize to the taskbar and keep it running in the background, or exit?"
        if running and self.settings["stop_on_exit"]:
            text += "\n\nExiting also stops the Voicebox server."
        ttk.Label(dialog, text=text, wraplength=340, justify="left").pack(padx=20, pady=(20, 10))
        ttk.Checkbutton(dialog, text="Remember my choice", variable=remember).pack(anchor="w", padx=20)

        def pick(value: str) -> None:
            result["choice"] = value
            dialog.destroy()

        row = ttk.Frame(dialog)
        row.pack(pady=16, padx=20, anchor="e")
        ttk.Button(row, text="Cancel", command=lambda: pick("cancel")).pack(side="left", padx=4)
        ttk.Button(row, text="Exit", command=lambda: pick("exit")).pack(side="left", padx=4)
        ttk.Button(row, text="Minimize", style="Accent.TButton", command=lambda: pick("minimize")).pack(side="left", padx=4)
        dialog.protocol("WM_DELETE_WINDOW", lambda: pick("cancel"))
        dialog.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - dialog.winfo_width()) // 2
        y = self.root.winfo_rooty() + 80
        dialog.geometry(f"+{max(x, 0)}+{max(y, 0)}")
        dialog.grab_set()
        self.root.wait_window(dialog)

        if remember.get() and result["choice"] in ("minimize", "exit"):
            self.close_var.set(result["choice"])
            self._save()
        return result["choice"]

    def _exit(self) -> None:
        if self.settings["stop_on_exit"] and self.state in ("running", "starting") and not self.busy:
            self.state = "stopping"
            self._paint()

            def work():
                try:
                    core.stop_server()
                finally:
                    self.events.put(("quit",))

            threading.Thread(target=work, daemon=True).start()
        else:
            self.root.destroy()

    # ── background updates ──────────────────────────────────────────────────

    def _pump(self) -> None:
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind == "status":
                    self.status_text = event[1]
                    self._paint()
                elif kind == "state":
                    self.state = event[1]
                    self._paint()
                elif kind == "quit":
                    self.root.destroy()
                    return
                elif kind == "done":
                    self.busy = False
                    _, done, error = event
                    if error:
                        self.state = "stopped" if not core.is_healthy(1) else "running"
                        messagebox.showerror("Voicebox", error, parent=self.root)
                    elif done:
                        done()
                    self._poll_once()
                elif kind == "health":
                    self._apply_health(event[1], event[2])
                elif kind == "show":
                    self.root.deiconify()
                    self.root.lift()
                    self.root.focus_force()
        except queue.Empty:
            pass
        self.root.after(200, self._pump)

    def _poll_once(self) -> None:
        def check():
            self.events.put(("health", core.is_healthy(1.5), core.lan_ip()))

        threading.Thread(target=check, daemon=True).start()

    def _poll_health(self) -> None:
        self._poll_once()
        self.root.after(2500, self._poll_health)

    def _apply_health(self, healthy: bool, ip: str | None) -> None:
        if not self.busy:
            self.state = "running" if healthy else "stopped"
            if not healthy:
                self.started_with = None
        self.lan_ip = ip
        self._paint()

    def _paint(self) -> None:
        colors = {"stopped": MUTED, "starting": WARN, "running": GOOD, "stopping": WARN}
        labels = {"stopped": "Stopped", "starting": getattr(self, "status_text", "Starting..."), "running": "Running", "stopping": "Stopping..."}
        self.dot.itemconfig(self.dot_id, fill=colors[self.state])
        self.status_label.config(text=labels[self.state])
        running = self.state == "running"
        self.url_label.config(text=core.HOST_URL if running else "")
        ip = getattr(self, "lan_ip", None)
        listening_lan = self.started_with["lan"] if self.started_with else self.settings["lan"]
        self.lan_label.config(text=f"On your network: http://{ip}:{core.PORT}" if running and ip and listening_lan else "")
        self._refresh_buttons()
        self._refresh_notice()

    def _refresh_buttons(self) -> None:
        idle = not self.busy
        running = self.state == "running"
        self.start_btn.state(["!disabled"] if idle and self.state == "stopped" else ["disabled"])
        self.stop_btn.state(["!disabled"] if idle and running else ["disabled"])
        self.restart_btn.state(["!disabled"] if idle and running else ["disabled"])
        self.open_btn.state(["!disabled"] if running else ["disabled"])

    def _tail_log(self) -> None:
        try:
            size = core.LOG_FILE.stat().st_size
            if size < self.log_pos:
                self.log_pos = 0
            if size != self.log_pos:
                with open(core.LOG_FILE, "rb") as fh:
                    fh.seek(max(self.log_pos, size - 60_000))
                    chunk = fh.read().decode("utf-8", "replace")
                self.log_pos = size
                self.log.config(state="normal")
                self.log.insert("end", chunk)
                lines = int(self.log.index("end-1c").split(".")[0])
                if lines > LOG_LINES:
                    self.log.delete("1.0", f"{lines - LOG_LINES}.0")
                self.log.see("end")
                self.log.config(state="disabled")
        except OSError:
            pass
        self.root.after(1000, self._tail_log)


def _listen_for_second_launch(window: LauncherWindow, server: socket.socket) -> None:
    while True:
        try:
            conn, _ = server.accept()
        except OSError:
            return
        with conn:
            window.events.put(("show",))


def run() -> None:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        server.bind(("127.0.0.1", SINGLETON_PORT))
    except OSError:
        # Already open: ask that window to come forward, then leave.
        try:
            socket.create_connection(("127.0.0.1", SINGLETON_PORT), timeout=2).close()
        except OSError:
            pass
        return
    server.listen(1)

    root = tk.Tk()
    window = LauncherWindow(root)
    threading.Thread(target=_listen_for_second_launch, args=(window, server), daemon=True).start()
    root.mainloop()
    server.close()


if __name__ == "__main__":
    sys.path.insert(0, str(core.REPO / "scripts"))
    run()
