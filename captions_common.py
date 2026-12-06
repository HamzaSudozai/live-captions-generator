"""
Shared building blocks for the live-caption tools:

* AudioCapture  - records whatever the PC is playing (WASAPI loopback via soundcard)
* CaptionWindow - the draggable, always-on-top overlay
* Heartbeat     - optional status line that shows where a stall is
"""
import queue
import sys
import threading
import time
import traceback
import warnings

import numpy as np

SAMPLE_RATE = 16000     # what the recognizers expect
BLOCK_SECONDS = 0.1     # capture granularity
EMPTY = np.zeros(0, dtype=np.float32)

# soundcard re-enables its own warning filter when imported, so filters do not stick.
# Replacing the display hook always works; the gaps are counted for the heartbeat.
GAPS = [0]
_orig_showwarning = warnings.showwarning


def _showwarning(message, category, filename, lineno, file=None, line=None):
    if "data discontinuity" in str(message):
        GAPS[0] += 1
        return
    _orig_showwarning(message, category, filename, lineno, file, line)


warnings.showwarning = _showwarning

# Counters shared with the heartbeat.
STATS = {"blocks": 0, "lines": 0, "adding_since": None, "last_line": time.monotonic()}


def log(*parts):
    print(*parts, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# Audio capture
# --------------------------------------------------------------------------- #
def to_16k_mono(data, sr):
    """Downmix to mono float32 and resample to 16 kHz."""
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = data.astype(np.float32, copy=False)
    if sr == SAMPLE_RATE:
        return data
    if sr % SAMPLE_RATE == 0:
        k = sr // SAMPLE_RATE
        n = (len(data) // k) * k
        return data[:n].reshape(-1, k).mean(axis=1).astype(np.float32)
    n_new = int(len(data) * SAMPLE_RATE / sr)
    if n_new <= 0:
        return EMPTY
    x_new = np.linspace(0, len(data) - 1, n_new)
    return np.interp(x_new, np.arange(len(data)), data).astype(np.float32)


def list_speakers():
    import soundcard as sc
    default = sc.default_speaker().name
    for s in sc.all_speakers():
        print(("* " if s.name == default else "  ") + s.name)


class AudioCapture(threading.Thread):
    """Reads the speakers' loopback in small blocks on its own thread, so nothing is
    missed however slow recognition is.

    keepalive=True also plays inaudible silence: Windows loopback delivers nothing
    while the PC is silent, and a silent playback stream keeps frames flowing.
    Experimental."""

    def __init__(self, out_q, ui_q, stop, speaker_filter="", keepalive=False):
        super().__init__(daemon=True, name="audio-capture")
        self.out_q, self.ui_q, self.stop = out_q, ui_q, stop
        self.speaker_filter = speaker_filter.lower()
        self.keepalive = keepalive

    def _pick_speaker(self, sc):
        speakers = sc.all_speakers()
        if self.speaker_filter:
            for s in speakers:
                if self.speaker_filter in s.name.lower():
                    return s
            raise RuntimeError(f"No speaker matching '{self.speaker_filter}'")
        return sc.default_speaker()

    def _pick_mic(self, sc):
        speaker = self._pick_speaker(sc)
        log(f"[audio] capturing from: {speaker.name}")
        return sc.get_microphone(id=str(speaker.name), include_loopback=True)

    def _loop(self, mic, sr):
        frames = int(sr * BLOCK_SECONDS)
        with mic.recorder(samplerate=sr) as rec:
            while not self.stop.is_set():
                data = rec.record(numframes=frames)
                STATS["blocks"] += 1
                self.out_q.put(to_16k_mono(data, sr))

    def _keepalive_loop(self):
        try:
            import soundcard as sc
            speaker = self._pick_speaker(sc)
            with speaker.player(samplerate=48000, channels=2) as player:
                silence = np.zeros((4800, 2), dtype=np.float32)
                log("[audio] keep-alive silent stream running")
                while not self.stop.is_set():
                    player.play(silence)
        except Exception as e:
            log(f"[audio] keep-alive stream failed: {e}")

    @staticmethod
    def _raise_priority():
        """Keep this thread responsive while recognition saturates the CPU (Windows)."""
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            k32.SetThreadPriority(k32.GetCurrentThread(), 2)  # THREAD_PRIORITY_HIGHEST
        except Exception:
            pass

    def run(self):
        import soundcard as sc
        self._raise_priority()
        if self.keepalive:
            threading.Thread(target=self._keepalive_loop, daemon=True, name="keepalive").start()
        while not self.stop.is_set():
            for sr in (SAMPLE_RATE, 48000):
                try:
                    self._loop(self._pick_mic(sc), sr)
                    return  # only returns normally once stop is set
                except Exception as e:  # device unplugged, unsupported rate...
                    if self.stop.is_set():
                        return
                    log(f"[audio] capture at {sr} Hz failed: {e}")
            self.ui_q.put(("status", "Audio device problem - retrying..."))
            time.sleep(1.0)


# --------------------------------------------------------------------------- #
# Overlay window
# --------------------------------------------------------------------------- #
PAD_X, PAD_Y = 24, 10


class CaptionWindow:
    """Borderless, always-on-top caption bar. Reads ("final" | "partial" | "status",
    text) events from ui_q: finished text in white, the live draft in grey."""

    def __init__(self, ui_q, args, stop):
        import tkinter as tk
        import tkinter.font as tkfont
        try:  # crisp text on high-DPI Windows displays
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

        self.ui_q, self.args, self.stop = ui_q, args, stop
        self.final_text, self.partial, self.status = "", "", "Starting..."
        self.last_event = self.last_final = time.monotonic()
        self.last_lift = 0.0
        self.opacity = args.opacity
        self._drag = (0, 0)

        root = self.root = tk.Tk()
        root.title("live-captions")
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-alpha", self.opacity)
        root.configure(bg="black")

        self.font = tkfont.Font(family=args.font, size=args.font_size, weight="bold")
        self.text = tk.Text(root, wrap="word", bg="black", fg="white", bd=0,
                            highlightthickness=0, padx=PAD_X, pady=PAD_Y,
                            cursor="fleur", state="disabled", font=self.font,
                            spacing1=0, spacing2=2)
        self.text.pack(fill="both", expand=True)
        self.text.tag_configure("final", foreground="#ffffff", justify="center")
        self.text.tag_configure("partial", foreground="#a8b0b8", justify="center")

        self.text.bind("<ButtonPress-1>", self._drag_start)
        self.text.bind("<B1-Motion>", self._drag_move)
        self.text.bind("<Button-3>", self._popup)

        self.menu = tk.Menu(root, tearoff=0)
        self.menu.add_command(label="Bigger text", command=lambda: self._resize_font(+2))
        self.menu.add_command(label="Smaller text", command=lambda: self._resize_font(-2))
        self.menu.add_command(label="More opaque", command=lambda: self._opacity(+0.1))
        self.menu.add_command(label="More transparent", command=lambda: self._opacity(-0.1))
        self.menu.add_command(label="Clear", command=self._clear)
        self.menu.add_separator()
        self.menu.add_command(label="Quit", command=self.quit)

        self._layout(first=True)
        self.render()

    # -- layout / rendering ------------------------------------------------ #
    def _layout(self, first=False):
        r = self.root
        h = self.font.metrics("linespace") * self.args.lines + 2 * PAD_Y + 6
        w = int(r.winfo_screenwidth() * self.args.width_frac)
        if first:
            x = (r.winfo_screenwidth() - w) // 2
            y = r.winfo_screenheight() - h - self.args.bottom_margin
        else:
            x, y = r.winfo_x(), r.winfo_y()
        r.geometry(f"{w}x{h}+{x}+{y}")
        self.width = w

    def _max_chars(self):
        avg = self.font.measure("The quick brown fox jumps over the lazy dog") / 43.0
        per_line = max(10, (self.width - 2 * PAD_X) / max(avg, 1))
        return int(per_line * self.args.lines * 0.92)

    def render(self):
        fin, par = self.final_text, self.partial
        if not fin and not par:
            shown_fin, shown_par = "", self.status
        else:
            combined = fin + ((" " + par) if (par and fin) else par)
            fin_len = len(fin)
            limit = self._max_chars()
            if len(combined) > limit:
                drop = len(combined) - limit
                sp = combined.find(" ", drop)
                drop = sp + 1 if sp != -1 else drop
                combined = combined[drop:]
                fin_len = max(0, fin_len - drop)
            shown_fin, shown_par = combined[:fin_len], combined[fin_len:]
        t = self.text
        t.configure(state="normal")
        t.delete("1.0", "end")
        t.insert("end", shown_fin, "final")
        t.insert("end", shown_par, "partial")
        t.see("end")
        t.configure(state="disabled")

    # -- interaction ------------------------------------------------------- #
    def _drag_start(self, e):
        self._drag = (e.x_root - self.root.winfo_x(), e.y_root - self.root.winfo_y())
        return "break"

    def _drag_move(self, e):
        self.root.geometry(f"+{e.x_root - self._drag[0]}+{e.y_root - self._drag[1]}")
        return "break"

    def _popup(self, e):
        try:
            self.menu.tk_popup(e.x_root, e.y_root)
        finally:
            self.menu.grab_release()

    def _resize_font(self, delta):
        size = max(10, min(96, int(self.font.cget("size")) + delta))
        self.font.configure(size=size)
        self._layout()
        self.render()

    def _opacity(self, delta):
        self.opacity = max(0.3, min(1.0, self.opacity + delta))
        self.root.attributes("-alpha", self.opacity)

    def _clear(self):
        self.final_text = self.partial = ""
        self.render()

    def quit(self):
        self.stop.set()
        self.root.destroy()

    # -- event pump -------------------------------------------------------- #
    def _poll_once(self):
        changed = False
        try:
            while True:
                kind, payload = self.ui_q.get_nowait()
                now = time.monotonic()
                if kind == "final":
                    if now - self.last_final > self.args.clear_after + 2:
                        self.final_text = ""  # new scene: start a fresh line
                    self.final_text = (self.final_text + " " + payload).strip()[-700:]
                    self.last_final = self.last_event = now
                    self.status = ""
                elif kind == "partial":
                    self.partial = payload
                    if payload:
                        self.last_event = now
                        self.status = ""
                elif kind == "status":
                    self.status = payload
                changed = True
        except queue.Empty:
            pass

        now = time.monotonic()
        if (self.final_text and not self.partial
                and now - self.last_event > self.args.clear_after):
            self.final_text = ""
            changed = True
        if changed:
            self.render()
        if now - self.last_lift > 2.0:  # stay above video players
            self.root.lift()
            self.root.attributes("-topmost", True)
            self.last_lift = now
        if self.stop.is_set():
            self.root.destroy()
            return
        self.root.after(80, self.poll)

    def poll(self):
        """The pump re-arms itself at the very end of _poll_once, so one unexpected
        error would freeze the captions for good. Always re-arm."""
        try:
            self._poll_once()
        except Exception:
            log("[overlay] error (continuing):\n" + traceback.format_exc())
            try:
                self.root.after(80, self.poll)
            except Exception:
                pass

    def run(self):
        self.root.after(80, self.poll)
        self.root.mainloop()


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
class Heartbeat(threading.Thread):
    """One status line every few seconds that shows where a stall is."""

    def __init__(self, audio_q, stop, period=10.0):
        super().__init__(daemon=True, name="heartbeat")
        self.audio_q, self.stop, self.period = audio_q, stop, period

    @staticmethod
    def describe(blocks_delta, period, qsize, busy_s, since_line):
        msg = (f"[hb] audio {blocks_delta / period:4.1f} blk/s, queue {qsize}, "
               f"last line {since_line:.0f}s ago")
        if blocks_delta == 0:
            msg += "   <-- NO AUDIO RECEIVED (PC silent, or capture stalled)"
        if busy_s > 8:
            msg += f"   <-- recognizer busy for {busy_s:.0f}s (stuck?)"
        if qsize > 50:
            msg += "   <-- audio is piling up (recognizer too slow or stuck)"
        return msg

    def run(self):
        last = 0
        while not self.stop.wait(self.period):
            now = time.monotonic()
            delta, last = STATS["blocks"] - last, STATS["blocks"]
            since = STATS["adding_since"]
            log(self.describe(delta, self.period, self.audio_q.qsize(),
                              (now - since) if since else 0.0, now - STATS["last_line"]))
