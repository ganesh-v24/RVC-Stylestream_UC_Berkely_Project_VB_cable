"""
StyleStream Accent Converter — Tkinter Desktop App
Converts your voice to American (neutral) or British accent in real-time,
routes output to VB-Cable for use in any app (Zoom, Discord, Teams, etc.)

Requires: StyleStream repo in same directory, checkpoints downloaded.
Run from the RVC directory:
    python stylestream_app.py
"""

from __future__ import annotations

import queue
import sys
import threading
import time
import traceback
import tkinter as tk
from tkinter import ttk, messagebox
import warnings
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")

# ── Add StyleStream modules to path ──────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# ── Audio constants (must match StyleStream) ──────────────────────────────────
CHANNELS     = 1
RATE         = 16000
IO_CHUNK     = 240
CHUNK_SIZE   = 9600
OVERLAP      = 320 * 2
LOOKAHEAD    = 80
TOTAL_NEEDED = CHUNK_SIZE + OVERLAP + LOOKAHEAD

SPEED_TEST_MIN_STEPS  = 6
SPEED_TEST_MAX_STEPS  = 16
SPEED_TEST_REPEATS    = 3
SPEED_TEST_WARMUP     = 1
SLOW_CHUNK_LIMIT      = 5
DEFAULT_CFG_STRENGTH  = 2.0
DEFAULT_STEPS         = 10

CKPT_PATH  = REPO_ROOT / "assets" / "ckpts" / "stylizer-no-style-enc.ckpt"
TARGET_DIR = REPO_ROOT / "assets" / "target_examples"

# ── Colour palette ────────────────────────────────────────────────────────────
BG         = "#0d0f14"
SURFACE    = "#161b22"
SURFACE2   = "#1c2333"
BORDER     = "#30363d"
ACCENT     = "#3b82f6"
GREEN      = "#22c55e"
RED        = "#ef4444"
ORANGE     = "#f97316"
TEXT       = "#e6edf3"
TEXT_DIM   = "#8b949e"
FONT_MAIN  = ("Segoe UI", 10)
FONT_BOLD  = ("Segoe UI", 10, "bold")
FONT_TITLE = ("Segoe UI", 14, "bold")
FONT_MONO  = ("Consolas", 9)


# ═══════════════════════════════════════════════════════════════════════════════
#  Helper: resolve target style directories  (.wav + .npy required)
# ═══════════════════════════════════════════════════════════════════════════════

def packaged_file(pkg_dir: Path, suffix: str):
    preferred = pkg_dir / f"{pkg_dir.name}{suffix}"
    if preferred.exists():
        return preferred
    matches = sorted(pkg_dir.glob(f"*{suffix}"))
    return matches[0] if len(matches) == 1 else None


def find_styles() -> dict[str, Path]:
    styles: dict[str, Path] = {}
    if not TARGET_DIR.exists():
        return styles
    for d in sorted(TARGET_DIR.iterdir()):
        if d.is_dir() and packaged_file(d, ".wav") and packaged_file(d, ".npy"):
            styles[d.name.title()] = d
    return styles


# ═══════════════════════════════════════════════════════════════════════════════
#  StreamingController – wraps the 3-thread pipeline
# ═══════════════════════════════════════════════════════════════════════════════

class StreamingController:
    def __init__(self, model, device: str):
        self.model  = model
        self.device = device

        self._stop  = threading.Event()
        self._in_q  = queue.Queue(maxsize=200)
        self._out_q = queue.Queue(maxsize=200)

        self._style_lock      = threading.Lock()
        self._style_selection = {"current": None, "pending": None}
        self._style_states: dict[str, dict] = {}

        self.steps      = DEFAULT_STEPS
        self.cfg        = DEFAULT_CFG_STRENGTH
        self.crossfader = None

        # Live metrics
        self.last_chunk_ms    = 0.0
        self.slow_count       = 0
        self.chunks_processed = 0
        self.in_q_size        = 0
        self.out_q_size       = 0

        self._pa         = None
        self._in_stream  = None
        self._out_stream = None
        self._t_in       = None
        self._t_proc     = None
        self._t_out      = None

        self.status_cb = None
        self.error_cb  = None

    # ── Style management ─────────────────────────────────────────────────────

    def load_style(self, label: str, path: Path) -> bool:
        try:
            self.model.clear_cache()
            self.model.prepare_streaming(str(path), CHUNK_SIZE)
            state = {
                "tgt_content":       self.model.tgt_content.clone(),
                "tgt_mel":           self.model.tgt_mel.clone(),
                "ssl_style_emb":     self.model.ssl_style_emb.clone(),
                "destylizer_buffer": deepcopy(self.model.destylizer_buffer),
            }
            self._style_states[label] = state
            return True
        except Exception as e:
            print(f"[StyleLoad] Error loading '{label}': {e}")
            return False

    def _apply_style(self, label: str):
        state = self._style_states.get(label)
        if state is None:
            return
        if hasattr(self.model, "left_content"):
            del self.model.left_content
        self.model.vocoder.clear_cache()
        self.model.tgt_content       = state["tgt_content"]
        self.model.tgt_mel           = state["tgt_mel"]
        self.model.ssl_style_emb     = state["ssl_style_emb"]
        self.model.destylizer_buffer = deepcopy(state["destylizer_buffer"])
        if self.crossfader:
            self.crossfader.reset()

    def switch_style(self, label: str):
        with self._style_lock:
            self._style_selection["pending"] = label

    # ── Thread functions ──────────────────────────────────────────────────────

    def _input_thread(self):
        try:
            while not self._stop.is_set():
                data = self._in_stream.read(IO_CHUNK, exception_on_overflow=False)
                import numpy as np
                x = np.frombuffer(data, dtype="int16").astype("float32") / 32768.0
                self.in_q_size = self._in_q.qsize()
                try:
                    self._in_q.put_nowait(x)
                except queue.Full:
                    try:
                        self._in_q.get_nowait()
                        self._in_q.put_nowait(x)
                    except (queue.Empty, queue.Full):
                        pass
        except Exception as e:
            print(f"[InputThread] {e}")
        finally:
            self._in_q.put(None)

    def _proc_thread(self):
        import numpy as np
        buffer = np.zeros(0, dtype="float32")
        slow_streak = 0
        try:
            while not self._stop.is_set():
                item = self._in_q.get()
                if item is None:
                    break
                buffer = np.concatenate([buffer, item])

                while buffer.shape[0] >= TOTAL_NEEDED:
                    window = buffer[:TOTAL_NEEDED].copy()
                    buffer = buffer[CHUNK_SIZE:]

                    # Apply pending style switch at chunk boundary
                    with self._style_lock:
                        pending = self._style_selection["pending"]
                        current = self._style_selection["current"]
                        if pending is not None and pending != current:
                            self._style_selection["current"] = pending
                            switch_to = pending
                        else:
                            switch_to = None
                    if switch_to:
                        self._apply_style(switch_to)

                    self._sync()
                    t0 = time.perf_counter()
                    
                    import torch
                    rms = np.sqrt(np.mean(window**2))
                    budget = CHUNK_SIZE / RATE
                    
                    if rms < 0.001:
                        # Mute output during silence to prevent hallucinations
                        out_wav = torch.zeros(window.shape[0], dtype=torch.float32, device=self.device)
                        _ = self.model.realtime_sample(window, steps=self.steps, cfg_strength=self.cfg)
                        out_block = self.crossfader.push(out_wav)
                        self._sync()
                        elapsed = time.perf_counter() - t0
                        print(f"[Log] 🔇 Silenced (RMS: {rms:.4f} < 0.001) | Time: {elapsed*1000:.1f}ms", flush=True)
                    else:
                        out_wav = self.model.realtime_sample(
                            window, steps=self.steps, cfg_strength=self.cfg)
                        out_block = self.crossfader.push(out_wav)
                        self._sync()
                        elapsed = time.perf_counter() - t0
                        print(f"[Log] 🎙️ Converted (RMS: {rms:.4f}) | Time: {elapsed*1000:.1f}ms (Budget: {budget*1000:.1f}ms)", flush=True)

                    self.last_chunk_ms    = elapsed * 1000
                    self.chunks_processed += 1

                    if elapsed > budget:
                        slow_streak += 1
                        self.slow_count = slow_streak
                        if slow_streak >= SLOW_CHUNK_LIMIT and self.status_cb:
                            self.status_cb(f"WARNING slow: {elapsed*1000:.0f}ms > {budget*1000:.0f}ms budget")
                    else:
                        slow_streak = 0
                        self.slow_count = 0

                    if out_block.numel() > 0:
                        y = out_block.detach().cpu().numpy().astype("float32")
                        self.out_q_size = self._out_q.qsize()
                        try:
                            self._out_q.put_nowait(y)
                        except queue.Full:
                            pass

        except Exception as e:
            print(f"[ProcThread] {e}")
            traceback.print_exc()
            if self.error_cb:
                self.error_cb(str(e))
        finally:
            try:
                tail = self.crossfader.flush()
                if tail.numel() > 0:
                    self._out_q.put(tail.detach().cpu().numpy().astype("float32"))
            except Exception:
                pass
            self._out_q.put(None)

    def _output_thread(self):
        import numpy as np
        try:
            while not self._stop.is_set():
                item = self._out_q.get()
                if item is None:
                    break
                y = np.clip(np.asarray(item, dtype="float32"), -1.0, 1.0)
                y16 = (y * 32767.0).astype("int16")
                self._out_stream.write(y16.tobytes())
        except Exception as e:
            print(f"[OutputThread] {e}")

    def _sync(self):
        import torch
        device_type = getattr(self.device, "type", str(self.device)).split(":", 1)[0]
        if device_type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()

    # ── Start / Stop ──────────────────────────────────────────────────────────

    def start(self, input_idx: int, output_idx: int,
              initial_style: str, steps: int, cfg: float):
        import pyaudio
        from stylizer.modules import StreamingCrossfader

        self._stop.clear()
        self.steps = steps
        self.cfg   = cfg
        self.chunks_processed = 0
        self.slow_count = 0

        self.crossfader = StreamingCrossfader(overlap=OVERLAP, device=self.device)
        with self._style_lock:
            self._style_selection["current"] = initial_style
            self._style_selection["pending"] = initial_style
        self._apply_style(initial_style)

        # WARMUP: Run one dummy chunk through the AI to trigger CUDA/cuDNN initialization 
        # (This prevents a massive 40-second delay on the very first word)
        import numpy as np
        import torch
        if self.status_cb:
            self.status_cb("Warming up AI engine (CUDA)...")
        dummy = np.zeros(TOTAL_NEEDED, dtype="float32")
        _ = self.model.realtime_sample(dummy, steps=self.steps, cfg_strength=self.cfg)
        if self.status_cb:
            self.status_cb("Running...")

        self._pa = pyaudio.PyAudio()
        self._in_stream = self._pa.open(
            format=pyaudio.paInt16, channels=CHANNELS, rate=RATE,
            input=True, input_device_index=input_idx,
            frames_per_buffer=IO_CHUNK,
        )
        self._out_stream = self._pa.open(
            format=pyaudio.paInt16, channels=CHANNELS, rate=RATE,
            output=True, output_device_index=output_idx,
            frames_per_buffer=IO_CHUNK,
        )

        import numpy as np
        import queue
        # Clear any stale audio from previous runs
        while not self._in_q.empty():
            try: self._in_q.get_nowait()
            except queue.Empty: break
        while not self._out_q.empty():
            try: self._out_q.get_nowait()
            except queue.Empty: break
            
        # (Removed the jitter buffer to prevent extreme latency)

        self._t_in   = threading.Thread(target=self._input_thread,  daemon=True)
        self._t_proc = threading.Thread(target=self._proc_thread,   daemon=True)
        self._t_out  = threading.Thread(target=self._output_thread, daemon=True)
        self._t_in.start()
        self._t_proc.start()
        self._t_out.start()

    def stop(self):
        self._stop.set()
        for q in (self._in_q, self._out_q):
            try:
                q.put_nowait(None)
            except queue.Full:
                pass
        for t in (self._t_in, self._t_proc, self._t_out):
            if t and t.is_alive():
                t.join(timeout=2.0)
        for s in (self._in_stream, self._out_stream):
            try:
                if s:
                    s.stop_stream()
                    s.close()
            except Exception:
                pass
        if self._pa:
            self._pa.terminate()
            self._pa = None

    @property
    def is_running(self) -> bool:
        return not self._stop.is_set() and (
            self._t_proc is not None and self._t_proc.is_alive()
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  Main Application Window
# ═══════════════════════════════════════════════════════════════════════════════

class AccentApp(tk.Tk):

    POLL_MS = 150

    def __init__(self):
        super().__init__()
        self.title("StyleStream Accent Converter")
        self.configure(bg=BG)
        self.resizable(False, False)

        self._model: object | None = None
        self._controller: StreamingController | None = None
        self._styles: dict[str, Path] = {}
        self._active_style = tk.StringVar(value="")
        self._loading      = False
        self._poll_id      = None
        self._mic_level    = 0.0
        self._pa_monitor   = None
        self._pa_mon_str   = None
        self._mic_testing  = False

        self._build_ui()
        self._refresh_devices()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(200, self._check_ckpt)

    # ── UI Build ──────────────────────────────────────────────────────────────

    def _build_ui(self):
        # Header
        hdr = tk.Frame(self, bg=SURFACE, pady=14)
        hdr.pack(fill="x")
        tk.Label(hdr, text="🎙  StyleStream Accent Converter",
                 font=FONT_TITLE, bg=SURFACE, fg=TEXT).pack()
        tk.Label(hdr, text="Real-time voice accent conversion  ·  Routes output to VB-Cable",
                 font=FONT_MAIN, bg=SURFACE, fg=TEXT_DIM).pack(pady=(2, 0))

        # Body
        body = tk.Frame(self, bg=BG, padx=14, pady=10)
        body.pack(fill="both")

        left  = tk.Frame(body, bg=BG)
        right = tk.Frame(body, bg=BG)
        left.pack(side="left", fill="y", padx=(0, 10))
        right.pack(side="left", fill="both", expand=True)

        # Left column
        self._section(left, "🎤  Audio Devices",    self._panel_devices).pack(fill="x", pady=(0, 8))
        self._section(left, "⚙  Settings",          self._panel_settings).pack(fill="x")

        # Right column
        self._section(right, "🌍  Target Accent",   self._panel_styles).pack(fill="x", pady=(0, 8))
        self._section(right, "📊  Live Monitor",    self._panel_monitor).pack(fill="both", expand=True)

        # Footer / controls
        footer = tk.Frame(self, bg=SURFACE, pady=10)
        footer.pack(fill="x", side="bottom")

        self._status_var = tk.StringVar(value="Ready — select devices and press ▶ Start")
        tk.Label(footer, textvariable=self._status_var,
                 font=FONT_MONO, bg=SURFACE, fg=TEXT_DIM,
                 wraplength=600, justify="left").pack(pady=(0, 6))

        btn_row = tk.Frame(footer, bg=SURFACE)
        btn_row.pack()

        self._btn_start = self._make_btn(btn_row, "▶  Start",
                                         self._on_start, GREEN, width=13)
        self._btn_stop  = self._make_btn(btn_row, "■  Stop",
                                         self._on_stop, RED, width=13)
        self._btn_test  = self._make_btn(btn_row, "⚡ Speed Test",
                                         self._on_speed_test, SURFACE2, width=13)
        self._btn_dl    = self._make_btn(btn_row, "⬇  Get Models",
                                         self._on_download, SURFACE2, width=13)

        for b in (self._btn_start, self._btn_stop,
                  self._btn_test, self._btn_dl):
            b.pack(side="left", padx=5)

        self._btn_stop.configure(state="disabled")

    def _section(self, parent, title: str, builder) -> tk.Frame:
        outer = tk.Frame(parent, bg=SURFACE,
                         highlightbackground=BORDER, highlightthickness=1)
        tk.Label(outer, text=title, font=FONT_BOLD,
                 bg=SURFACE, fg=TEXT, anchor="w").pack(fill="x", padx=12, pady=(8, 3))
        tk.Frame(outer, bg=BORDER, height=1).pack(fill="x", padx=12)
        builder(outer)
        return outer

    def _make_btn(self, parent, text, cmd, colour=ACCENT,
                  fg="white", width=12) -> tk.Button:
        return tk.Button(parent, text=text, command=cmd,
                         bg=colour, fg=fg, activebackground=colour,
                         activeforeground=fg, relief="flat", bd=0,
                         font=FONT_BOLD, width=width, cursor="hand2",
                         padx=6, pady=7)

    # ── Panels ────────────────────────────────────────────────────────────────

    def _panel_devices(self, parent):
        f = tk.Frame(parent, bg=SURFACE)
        f.pack(fill="x", padx=12, pady=8)

        tk.Label(f, text="Microphone (Input)", font=FONT_MAIN,
                 bg=SURFACE, fg=TEXT_DIM, anchor="w").pack(fill="x")
        self._cb_input = ttk.Combobox(f, state="readonly", width=36)
        self._cb_input.pack(fill="x", pady=(2, 8))

        tk.Label(f, text="Output → VB-Cable", font=FONT_MAIN,
                 bg=SURFACE, fg=TEXT_DIM, anchor="w").pack(fill="x")
        self._cb_output = ttk.Combobox(f, state="readonly", width=36)
        self._cb_output.pack(fill="x", pady=(2, 8))

        tk.Label(f, text="Mic Input Level", font=FONT_MAIN,
                 bg=SURFACE, fg=TEXT_DIM, anchor="w").pack(fill="x")
        self._mic_bar = ttk.Progressbar(f, length=260, maximum=100,
                                         mode="determinate")
        self._mic_bar.pack(fill="x", pady=(2, 6))

        row = tk.Frame(f, bg=SURFACE)
        row.pack(fill="x")
        self._make_btn(row, "↻ Refresh", self._refresh_devices,
                       SURFACE2, TEXT, 10).pack(side="left", padx=(0, 6))
        self._btn_mic_test = self._make_btn(row, "🎤 Test Mic",
                                            self._toggle_mic_test,
                                            SURFACE2, TEXT, 10)
        self._btn_mic_test.pack(side="left")

    def _panel_settings(self, parent):
        f = tk.Frame(parent, bg=SURFACE)
        f.pack(fill="x", padx=12, pady=8)

        tk.Label(f, text="Inference Steps  (quality vs speed)",
                 font=FONT_MAIN, bg=SURFACE, fg=TEXT_DIM, anchor="w").pack(fill="x")
        row = tk.Frame(f, bg=SURFACE)
        row.pack(fill="x", pady=(2, 8))
        self._steps_var = tk.IntVar(value=DEFAULT_STEPS)
        lbl = tk.Label(row, textvariable=self._steps_var,
                       font=FONT_BOLD, bg=SURFACE, fg=ACCENT, width=3, anchor="e")
        lbl.pack(side="right")
        tk.Scale(row, from_=SPEED_TEST_MIN_STEPS, to=SPEED_TEST_MAX_STEPS,
                 orient="horizontal", variable=self._steps_var,
                 bg=SURFACE, fg=TEXT, troughcolor=SURFACE2,
                 highlightthickness=0, showvalue=False,
                 length=220).pack(side="left")

        tk.Label(f, text="CFG Strength  (style intensity)",
                 font=FONT_MAIN, bg=SURFACE, fg=TEXT_DIM, anchor="w").pack(fill="x")
        row2 = tk.Frame(f, bg=SURFACE)
        row2.pack(fill="x", pady=(2, 4))
        self._cfg_var = tk.DoubleVar(value=DEFAULT_CFG_STRENGTH)
        self._cfg_lbl = tk.Label(row2, text=f"{DEFAULT_CFG_STRENGTH:.1f}",
                                 font=FONT_BOLD, bg=SURFACE, fg=ACCENT,
                                 width=4, anchor="e")
        self._cfg_lbl.pack(side="right")
        tk.Scale(row2, from_=1.0, to=4.0, resolution=0.1,
                 orient="horizontal", variable=self._cfg_var,
                 bg=SURFACE, fg=TEXT, troughcolor=SURFACE2,
                 highlightthickness=0, showvalue=False,
                 command=lambda v: self._cfg_lbl.configure(text=f"{float(v):.1f}"),
                 length=220).pack(side="left")

    def _panel_styles(self, parent):
        f = tk.Frame(parent, bg=SURFACE)
        f.pack(fill="x", padx=12, pady=8)

        self._style_hint_var = tk.StringVar(
            value="Load models first (click ▶ Start)")
        tk.Label(f, textvariable=self._style_hint_var,
                 font=FONT_MONO, bg=SURFACE, fg=ORANGE,
                 anchor="w").pack(fill="x", pady=(0, 8))

        # Style metadata: label → (emoji, highlight colour)
        self._STYLE_META = {
            "British":  ("🇬🇧", "#3b82f6"),
            "American": ("🇺🇸", "#10b981"),
            "Hindi":    ("🇮🇳", "#8b5cf6"),
            "Arabic":   ("🇸🇦", "#ec4899"),
            "Happy":    ("😄", "#f59e0b"),
            "Sad":      ("😢", "#6366f1"),
            "Whisper":  ("🤫", TEXT_DIM),
            "Fear":     ("😨", "#dc2626"),
        }
        self._style_btns: dict[str, tk.Button] = {}

        grid = tk.Frame(f, bg=SURFACE)
        grid.pack(fill="x")
        col, row = 0, 0
        for label, (emoji, colour) in self._STYLE_META.items():
            btn = tk.Button(
                grid,
                text=f"{emoji}  {label}",
                font=FONT_BOLD,
                bg=SURFACE2, fg=TEXT_DIM,
                activebackground=colour, activeforeground="white",
                relief="flat", bd=0, width=14, pady=9,
                cursor="hand2", state="disabled",
                command=lambda l=label: self._on_style_click(l)
            )
            btn.grid(row=row, column=col, padx=4, pady=3, sticky="ew")
            self._style_btns[label] = btn
            col += 1
            if col >= 2:
                col = 0
                row += 1

        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)

    def _panel_monitor(self, parent):
        f = tk.Frame(parent, bg=SURFACE)
        f.pack(fill="both", padx=12, pady=8, expand=True)

        def row(lbl):
            r = tk.Frame(f, bg=SURFACE)
            r.pack(fill="x", pady=2)
            tk.Label(r, text=lbl, font=FONT_MAIN,
                     bg=SURFACE, fg=TEXT_DIM, width=22, anchor="w").pack(side="left")
            v = tk.StringVar(value="—")
            tk.Label(r, textvariable=v, font=FONT_MONO,
                     bg=SURFACE, fg=TEXT, anchor="w").pack(side="left")
            return v

        self._m_chunks  = row("Chunks processed")
        self._m_latency = row("Last chunk time")
        self._m_budget  = row("Budget (600 ms)")
        self._m_iq      = row("Input queue")
        self._m_oq      = row("Output queue")
        self._m_style   = row("Active style")
        self._m_device  = row("Compute device")
        self._m_steps   = row("Steps")

        tk.Frame(f, bg=BORDER, height=1).pack(fill="x", pady=6)

        self._budget_bar = ttk.Progressbar(
            f, length=300, maximum=100, mode="determinate")
        self._budget_bar.pack(fill="x", pady=(0, 3))
        tk.Label(f, text="Processing load  (green = under budget)",
                 font=("Segoe UI", 8), bg=SURFACE, fg=TEXT_DIM).pack()

    # ── Device helpers ────────────────────────────────────────────────────────

    def _refresh_devices(self):
        try:
            import pyaudio
            pa = pyaudio.PyAudio()
            
            # Find the default host API to prefer it for deduplication
            default_host_api = pa.get_default_host_api_info()['index']

            def get_clean_devices(is_input=True):
                devices = []
                seen_names = set()
                
                # First pass: Prefer default host API (usually MME)
                for i in range(pa.get_device_count()):
                    dev = pa.get_device_info_by_index(i)
                    if is_input and dev.get('maxInputChannels', 0) == 0:
                        continue
                    if not is_input and dev.get('maxOutputChannels', 0) == 0:
                        continue
                        
                    name = dev.get('name', '?')
                    if dev.get('hostApi') == default_host_api:
                        if name not in seen_names:
                            devices.append(f"{i}: {name}")
                            seen_names.add(name)
                            
                # Second pass: Fallback for any other devices
                for i in range(pa.get_device_count()):
                    dev = pa.get_device_info_by_index(i)
                    if is_input and dev.get('maxInputChannels', 0) == 0:
                        continue
                    if not is_input and dev.get('maxOutputChannels', 0) == 0:
                        continue
                        
                    # COMPLETELY ignore WDM-KS as it crashes PortAudio
                    try:
                        hostapi_name = pa.get_host_api_info_by_index(dev.get('hostApi')).get('name', '')
                        if "WDM-KS" in hostapi_name:
                            continue
                    except Exception:
                        pass
                        
                    name = dev.get('name', '?')
                    if name not in seen_names:
                        devices.append(f"{i}: {name}")
                        seen_names.add(name)
                        
                return devices

            ins = get_clean_devices(is_input=True)
            outs = get_clean_devices(is_input=False)
            pa.terminate()

            self._cb_input["values"]  = ins
            self._cb_output["values"] = outs

            if ins:
                self._cb_input.current(0)

            # Auto-select VB-Cable
            cable_found = False
            for i, n in enumerate(outs):
                if "CABLE Input" in n:
                    self._cb_output.current(i)
                    cable_found = True
                    break
            if not cable_found and outs:
                self._cb_output.current(0)

        except Exception as e:
            self._status(f"Device refresh error: {e}", error=True)

    def _in_idx(self) -> int:
        v = self._cb_input.get()
        return int(v.split(":")[0]) if v else 0

    def _out_idx(self) -> int:
        v = self._cb_output.get()
        return int(v.split(":")[0]) if v else 0

    # ── Mic test ──────────────────────────────────────────────────────────────

    def _toggle_mic_test(self):
        if self._mic_testing:
            self._stop_mic_test()
        else:
            self._start_mic_test()

    def _start_mic_test(self):
        if self._controller and self._controller.is_running:
            self._status("Stop converter before testing mic.", error=True)
            return
        try:
            import pyaudio, numpy as np
            pa = pyaudio.PyAudio()
            self._pa_monitor = pa

            def _cb(in_data, frames, ti, status):
                x = np.frombuffer(in_data, dtype="int16").astype("float32") / 32768.0
                self._mic_level = min(100.0, float(np.sqrt(np.mean(x**2))) * 800)
                return (None, pyaudio.paContinue)

            self._pa_mon_str = pa.open(
                format=pyaudio.paInt16, channels=1, rate=16000,
                input=True, input_device_index=self._in_idx(),
                frames_per_buffer=1024, stream_callback=_cb)
            self._pa_mon_str.start_stream()
            self._mic_testing = True
            self._btn_mic_test.configure(text="■ Stop Test", bg=RED)
        except Exception as e:
            self._status(f"Mic test error: {e}", error=True)

    def _stop_mic_test(self):
        try:
            if self._pa_mon_str:
                self._pa_mon_str.stop_stream()
                self._pa_mon_str.close()
            if self._pa_monitor:
                self._pa_monitor.terminate()
        except Exception:
            pass
        self._pa_monitor = None
        self._pa_mon_str = None
        self._mic_testing = False
        self._mic_level = 0.0
        self._mic_bar["value"] = 0
        self._btn_mic_test.configure(text="🎤 Test Mic", bg=SURFACE2)

    # ── Checkpoint check ──────────────────────────────────────────────────────

    def _check_ckpt(self):
        if not CKPT_PATH.exists():
            self._status(
                "⚠  Checkpoint not found. Click '⬇ Get Models' to download.",
                error=True)

    # ── Download ──────────────────────────────────────────────────────────────

    def _on_download(self):
        self._status("Downloading checkpoints from HuggingFace… (see console)")
        self._btn_dl.configure(state="disabled")
        threading.Thread(target=self._do_download, daemon=True).start()

    def _do_download(self):
        import subprocess
        ckpt_dir = str(REPO_ROOT / "assets" / "ckpts")
        cmd = [
            sys.executable, "-m", "huggingface_hub", "download",
            "Louis0324/StyleStream",
            "stylizer-no-style-enc.ckpt",
            "destylizer.ckpt",
            "vocos_causal_best.ckpt",
            "--repo-type", "model",
            "--local-dir", ckpt_dir,
        ]
        # Also download target examples
        cmd2 = [
            sys.executable, "-m", "huggingface_hub", "snapshot_download",
            "Louis0324/StyleStream",
            "--repo-type", "model",
            "--allow-patterns", "assets/target_examples/*",
            "--local-dir", str(REPO_ROOT),
        ]
        try:
            print("[Download] Fetching checkpoints…")
            subprocess.run(cmd, check=True)
            print("[Download] Fetching target examples…")
            subprocess.run(cmd2, check=True)
            self.after(0, lambda: self._status("✓ Models and styles downloaded!"))
        except Exception as e:
            self.after(0, lambda: self._status(f"Download error: {e}", error=True))
        finally:
            self.after(0, lambda: self._btn_dl.configure(state="normal"))

    # ── Start / Stop ──────────────────────────────────────────────────────────

    def _on_start(self):
        if self._loading:
            return
        if self._mic_testing:
            self._stop_mic_test()

        self._btn_start.configure(state="disabled", text="Loading…")
        self._btn_stop.configure(state="disabled")
        self._btn_test.configure(state="disabled")
        self._status("Loading StyleStream model… (first launch takes ~30 s)")
        self._loading = True
        
        # Read all UI variables safely from the main thread
        in_idx = self._in_idx()
        out_idx = self._out_idx()
        steps = self._steps_var.get()
        cfg = self._cfg_var.get()
        
        threading.Thread(
            target=self._do_load_and_start,
            args=(in_idx, out_idx, steps, cfg),
            daemon=True
        ).start()

    def _do_load_and_start(self, in_idx, out_idx, steps, cfg):
        try:
            import torch
            from stylizer.cfm_lightning_module import CFMLightningModule

            if not CKPT_PATH.exists():
                raise FileNotFoundError(
                    f"Checkpoint missing:\n{CKPT_PATH}\n\n"
                    "Click '⬇ Get Models' first.")

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.after(0, lambda: self._status(f"Loading model on {device.upper()}…"))

            if self._model is None:
                self._model = CFMLightningModule.load_for_inference(
                    str(CKPT_PATH), device=device)
                self._model.eval()

            self._controller = StreamingController(self._model, device)
            self._controller.status_cb = lambda s: self.after(0, lambda: self._status(s))
            self._controller.error_cb  = lambda s: self.after(0, lambda: self._show_err(s))

            # Load styles
            self.after(0, lambda: self._status("Pre-extracting style embeddings…"))
            self._styles = find_styles()

            if not self._styles:
                raise FileNotFoundError(
                    f"No styles found in:\n{TARGET_DIR}\n\n"
                    "Click '⬇ Get Models' to download style packages.")

            for label, path in self._styles.items():
                self.after(0, lambda l=label: self._status(f"Loading style: {l}…"))
                self._controller.load_style(label, path)

            # Prefer British as initial style, fall back to first available
            initial = "British" if "British" in self._styles else next(iter(self._styles))
            self.after(0, lambda: self._active_style.set(initial))
            
            # Warm up PyTorch CUDA context to prevent 130s freeze on first audio chunk
            self.after(0, lambda: self._status("Warming up AI model..."))
            with torch.no_grad():
                dummy = np.zeros(TOTAL_NEEDED, dtype="float32")
                self._controller._apply_style(initial)
                _ = self._model.realtime_sample(dummy, steps=steps, cfg_strength=cfg)

            self._controller.start(
                input_idx=in_idx,
                output_idx=out_idx,
                initial_style=initial,
                steps=steps,
                cfg=cfg,
            )
            self.after(0, self._on_started)

        except Exception as e:
            err = str(e)
            self.after(0, lambda: self._on_start_failed(err))

    def _on_started(self):
        self._loading = False
        self._btn_start.configure(state="disabled", text="▶  Start", bg=GREEN)
        self._btn_stop.configure(state="normal")
        self._btn_test.configure(state="normal")
        self._enable_styles()
        self._highlight(self._active_style.get())
        self._style_hint_var.set("Click a style to switch accent in real-time →")
        self._status("✓ Running — speak into mic; VB-Cable carries converted voice")
        self._poll_id = self.after(self.POLL_MS, self._poll)

    def _on_start_failed(self, err: str):
        self._loading = False
        self._btn_start.configure(state="normal", text="▶  Start", bg=GREEN)
        self._btn_stop.configure(state="disabled")
        self._btn_test.configure(state="normal")
        self._status(f"Error: {err}", error=True)
        messagebox.showerror("Start Failed", err)

    def _on_stop(self):
        if self._controller:
            self._controller.stop()
        if self._poll_id:
            self.after_cancel(self._poll_id)
            self._poll_id = None
        self._btn_start.configure(state="normal", text="▶  Start", bg=GREEN)
        self._btn_stop.configure(state="disabled")
        self._disable_styles()
        self._style_hint_var.set("Press ▶ Start to re-enable styles")
        self._status("Stopped")
        self._reset_metrics()

    # ── Style helpers ─────────────────────────────────────────────────────────

    def _on_style_click(self, label: str):
        if self._controller and self._controller.is_running and label in self._styles:
            self._controller.switch_style(label)
            self._active_style.set(label)
            self._highlight(label)

    def _enable_styles(self):
        for label, btn in self._style_btns.items():
            if label in self._styles:
                btn.configure(state="normal", fg=TEXT)
            else:
                btn.configure(state="disabled", fg=TEXT_DIM)

    def _disable_styles(self):
        for btn in self._style_btns.values():
            btn.configure(state="disabled", bg=SURFACE2, fg=TEXT_DIM)

    def _highlight(self, active: str):
        for label, btn in self._style_btns.items():
            if label not in self._styles:
                continue
            if label == active:
                _, colour = self._STYLE_META.get(label, ("", ACCENT))
                btn.configure(bg=colour, fg="white")
            else:
                btn.configure(bg=SURFACE2, fg=TEXT)

    # ── Speed test ────────────────────────────────────────────────────────────

    def _on_speed_test(self):
        if self._model is None:
            messagebox.showinfo("Speed Test",
                                "Load the model first — click ▶ Start.")
            return
        if not self._styles:
            messagebox.showinfo("Speed Test", "No styles loaded yet.")
            return
        self._btn_test.configure(state="disabled", text="Testing…")
        self._status("Running speed test…")
        threading.Thread(target=self._do_speed_test, daemon=True).start()

    def _do_speed_test(self):
        import numpy as np
        from stylizer.modules import StreamingCrossfader
        try:
            device = str(self._controller.device if self._controller else "cpu")
            style_label = next(iter(self._styles))
            style_path  = self._styles[style_label]

            # Prepare model in test state
            self._model.clear_cache()
            self._model.prepare_streaming(str(style_path), CHUNK_SIZE)
            cf = StreamingCrossfader(overlap=OVERLAP, device=device)

            test_chunk = (np.random.default_rng(0)
                          .normal(0.0, 0.02, TOTAL_NEEDED)
                          .clip(-1.0, 1.0)
                          .astype("float32"))
            budget_ms = (CHUNK_SIZE / RATE) * 1000
            results   = []

            for steps in range(SPEED_TEST_MAX_STEPS, SPEED_TEST_MIN_STEPS - 1, -1):
                self.after(0, lambda s=steps: self._status(
                    f"Speed test: {s} steps…"))
                cf.reset()
                durations = []
                for r in range(SPEED_TEST_WARMUP + SPEED_TEST_REPEATS):
                    t0 = time.perf_counter()
                    out = self._model.realtime_sample(
                        test_chunk, steps=steps, cfg_strength=DEFAULT_CFG_STRENGTH)
                    cf.push(out)
                    elapsed = time.perf_counter() - t0
                    if r >= SPEED_TEST_WARMUP:
                        durations.append(elapsed)
                mean_ms = float(np.mean(durations)) * 1000
                ok = mean_ms < budget_ms
                results.append((steps, mean_ms, ok))

            valid = [s for s, ms, ok in results if ok]
            if not valid:
                raise RuntimeError(
                    "Machine too slow for real-time. "
                    "Use GPU or reduce steps to minimum.")
            rec = max(valid)
            self.after(0, lambda r=rec: self._steps_var.set(r))
            if self._controller:
                self._controller.steps = rec

            report = "\n".join(
                f"  {s:2d} steps: {ms:6.1f} ms  {'✓' if ok else '✗'}"
                for s, ms, ok in results)
            self.after(0, lambda rep=report, r=rec: (
                self._status(f"Speed test done. Optimal: {r} steps (applied)"),
                messagebox.showinfo("Speed Test Results",
                    f"Budget: {budget_ms:.0f} ms/chunk\n\n{rep}"
                    f"\n\n→ Recommended: {r} steps (auto-applied)"),
            ))

        except Exception as e:
            self.after(0, lambda: (
                self._status(f"Speed test error: {e}", error=True),
                messagebox.showerror("Speed Test", str(e)),
            ))
        finally:
            self.after(0, lambda: self._btn_test.configure(
                state="normal", text="⚡ Speed Test"))

    # ── Metrics poll ──────────────────────────────────────────────────────────

    def _poll(self):
        if not (self._controller and self._controller.is_running):
            self._poll_id = None
            return

        c = self._controller
        budget_ms = (CHUNK_SIZE / RATE) * 1000

        self._m_chunks.set(str(c.chunks_processed))
        self._m_latency.set(f"{c.last_chunk_ms:.1f} ms")
        self._m_iq.set(str(c.in_q_size))
        self._m_oq.set(str(c.out_q_size))
        self._m_style.set(self._active_style.get() or "—")
        self._m_device.set(str(c.device).upper())
        self._m_steps.set(str(c.steps))

        pct = min(100.0, (c.last_chunk_ms / budget_ms) * 100)
        self._budget_bar["value"] = pct
        flag = "✓ OK" if pct < 80 else ("⚠ Near limit" if pct < 100 else "✗ Too slow!")
        self._m_budget.set(f"{c.last_chunk_ms:.0f}/{budget_ms:.0f} ms  {flag}")

        if self._mic_testing:
            self._mic_bar["value"] = self._mic_level

        self._poll_id = self.after(self.POLL_MS, self._poll)

    def _reset_metrics(self):
        for v in (self._m_chunks, self._m_latency, self._m_budget,
                  self._m_iq, self._m_oq, self._m_style,
                  self._m_device, self._m_steps):
            v.set("—")
        self._budget_bar["value"] = 0

    # ── Utility ───────────────────────────────────────────────────────────────

    def _status(self, text: str, error: bool = False):
        self._status_var.set(text)

    def _show_err(self, text: str):
        messagebox.showerror("Runtime Error", text)

    def _on_close(self):
        self._stop_mic_test()
        if self._controller:
            self._controller.stop()
        self.destroy()


# ═══════════════════════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = AccentApp()

    s = ttk.Style()
    try:
        s.theme_use("clam")
    except Exception:
        pass
    s.configure("TCombobox",
                fieldbackground=SURFACE2, background=SURFACE2,
                foreground=TEXT, selectbackground=ACCENT,
                arrowcolor=TEXT_DIM)
    s.configure("Horizontal.TProgressbar",
                background=GREEN, troughcolor=SURFACE2,
                bordercolor=BORDER, lightcolor=GREEN, darkcolor=GREEN)

    app.mainloop()
