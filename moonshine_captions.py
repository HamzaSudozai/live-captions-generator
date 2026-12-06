#!/usr/bin/env python3
"""
MoonshineCaptions - live, offline captions for whatever your PC is playing,
using Moonshine (open source, truly streaming speech recognition).

Unlike Whisper, Moonshine does not pad every pass to a fixed 30-second window and
does not re-encode audio it has already heard. On a 4-core, CPU-only laptop that
kept captions far closer to the speech than Whisper did (see the README).

Audio capture and the overlay window live in captions_common.py.

    python moonshine_captions.py                          # 'small' model
    python moonshine_captions.py --model medium           # most accurate
    python moonshine_captions.py --model tiny             # lightest
    python moonshine_captions.py --terms "Alex Rivera, Dr. Okafor"
    python moonshine_captions.py --download-only          # fetch model, exit
"""
import argparse
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from captions_common import (SAMPLE_RATE, STATS, AudioCapture, CaptionWindow, Heartbeat,
                             list_speakers, log)

HERE = Path(__file__).resolve().parent
ARCH_NAMES = {"tiny": "TINY_STREAMING", "small": "SMALL_STREAMING", "medium": "MEDIUM_STREAMING"}
SILENCE = [0.0] * 1600  # 0.1 s of silence at 16 kHz


# --------------------------------------------------------------------------- #
# Model download
# --------------------------------------------------------------------------- #
def make_progress(ui_q=None):
    """Progress callback: prints every ~10% per file and mirrors it to the overlay."""
    last = {}

    def callback(fraction, name):
        pct = int(fraction * 100)
        if pct - last.get(name, -100) >= 10 or pct >= 100:
            last[name] = pct
            log(f"[download] {name}: {pct}%")
            if ui_q is not None:
                ui_q.put(("status", f"Downloading model... {name} {pct}%"))

    return callback


def fetch_model(args, progress=None):
    """Download (once) and return (model_path, model_arch). Resumes interrupted downloads."""
    from moonshine_voice import ModelArch, get_model_for_language
    arch = getattr(ModelArch, ARCH_NAMES[args.model])
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    return get_model_for_language("en", arch, cache_root=cache, on_progress=progress)


# --------------------------------------------------------------------------- #
# Recognition
# --------------------------------------------------------------------------- #
def make_listener(base, ui_q, args, logf):
    """Build a listener turning Moonshine line events into overlay events.
    Draft text arrives as the line grows; the finished line replaces it."""

    class CaptionListener(base):
        def on_line_started(self, event):
            text = event.line.text.strip()
            if text:
                ui_q.put(("partial", text))

        def on_line_text_changed(self, event):
            ui_q.put(("partial", event.line.text.strip()))

        def on_line_completed(self, event):
            text = event.line.text.strip()
            STATS["lines"] += 1
            STATS["last_line"] = time.monotonic()
            ui_q.put(("partial", ""))
            if text:
                ui_q.put(("final", text))
                if logf:
                    logf.write(f"[{time.strftime('%H:%M:%S')}] {text}\n")
                    logf.flush()
            if args.verbose:
                log(f"[moonshine] {event.line.last_transcription_latency_ms:4d} ms  {text}")

        def on_error(self, event):
            log(f"[moonshine] error: {event}")

    return CaptionListener()


class MoonshineWorker(threading.Thread):
    """Feeds captured audio to Moonshine on its own thread. add_audio() does the
    recognition work inline, so it must never run on the audio-capture thread."""

    def __init__(self, audio_q, ui_q, args, stop):
        super().__init__(daemon=True, name="moonshine")
        self.audio_q, self.ui_q, self.args, self.stop = audio_q, ui_q, args, stop
        self.logf = open(args.log, "a", encoding="utf-8") if args.log else None
        self.errors = 0

    def _add(self, tr, data):
        """add_audio does the recognition inline; never let one failure end the session."""
        STATS["adding_since"] = time.monotonic()
        try:
            tr.add_audio(data, SAMPLE_RATE)
            self.errors = 0
        except Exception:
            self.errors += 1
            log("[moonshine] add_audio failed:\n" + traceback.format_exc())
            if self.errors == 1:
                self.ui_q.put(("status", "Recognizer error - recovering (see terminal)"))
            try:
                tr.stop()
                tr.start()
            except Exception:
                log("[moonshine] could not restart the session:\n" + traceback.format_exc())
            if self.errors >= 3:
                time.sleep(1.0)
        finally:
            STATS["adding_since"] = None

    def _drain(self):
        while True:
            try:
                self.audio_q.get_nowait()
            except queue.Empty:
                return

    def run(self):
        a = self.args
        try:
            from moonshine_voice import Transcriber, TranscriptEventListener
            self.ui_q.put(("status", f"Loading Moonshine '{a.model}' (first run downloads it)..."))
            model_path, model_arch = fetch_model(a, make_progress(self.ui_q))
            options = {}
            if a.boost is not None:
                options["keyterm_boost"] = a.boost
            if a.vad_threshold is not None:
                options["vad_threshold"] = a.vad_threshold
            options = options or None
            transcriber = Transcriber(model_path=model_path, model_arch=model_arch,
                                      update_interval=a.update_interval, options=options)
        except Exception as e:
            log(f"[model] failed to load: {e}")
            self.ui_q.put(("status", f"Model failed to load: {e}"))
            return

        # set_keyterms() and set_context() each REPLACE the previous list, so when
        # both are given, fold --terms into the context passage and call set_context once.
        terms = [t.strip() for t in a.terms.split(",") if t.strip()]
        context = ""
        if a.context_file:
            try:
                context = Path(a.context_file).read_text(encoding="utf-8", errors="replace")
            except OSError as e:
                log(f"[warn] could not read --context-file: {e}")
        try:
            if context.strip():
                text = (", ".join(terms) + "\n" + context) if terms else context
                transcriber.set_context(text, a.context_terms)
                log(f"[moonshine] biasing from {a.context_file} ({len(context)} chars, "
                    f"up to {a.context_terms} terms{', plus --terms' if terms else ''})")
            elif terms:
                transcriber.set_keyterms(terms)
                log(f"[moonshine] biasing towards: {', '.join(terms)}")
        except Exception as e:
            log(f"[warn] could not set vocabulary bias: {e}")

        transcriber.add_listener(make_listener(TranscriptEventListener, self.ui_q, a, self.logf))
        self._drain()  # audio captured while the model loaded is stale
        transcriber.start()
        self.ui_q.put(("status", "Listening - play something"))
        try:
            self._pump(transcriber)
        finally:
            try:
                transcriber.stop()
                transcriber.close()
            except Exception:
                pass

    def _pump(self, tr):
        silence_fed = 0.0
        while not self.stop.is_set():
            try:
                blocks = [self.audio_q.get(timeout=0.1)]
            except queue.Empty:
                # Loopback capture delivers nothing while the PC is silent, so the
                # recognizer would never see a pause and the last line would hang.
                # Feed a little real silence so it can close the line.
                if silence_fed < self.args.flush_silence:
                    self._add(tr, SILENCE)
                    silence_fed += 0.1
                continue
            while True:
                try:
                    blocks.append(self.audio_q.get_nowait())
                except queue.Empty:
                    break
            data = np.concatenate(blocks)
            if data.size > 15 * SAMPLE_RATE:  # CPU badly behind: drop the oldest audio
                log("[moonshine] falling behind - try --model tiny")
                data = data[-10 * SAMPLE_RATE:]
            silence_fed = 0.0
            self._add(tr, data.tolist())


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Live offline captions for system audio (Moonshine).")
    g = p.add_argument_group("recognition")
    g.add_argument("--model", choices=sorted(ARCH_NAMES), default="small",
                   help="tiny (lightest), small (default), medium (most accurate)")
    g.add_argument("--terms", default="",
                   help="comma-separated names/jargon to favour, e.g. \"Alex Rivera, Dr. Okafor\"")
    g.add_argument("--context-file", default="",
                   help="text file (episode summary, character list...) whose unusual words "
                        "are favoured; capitalization is what appears in the captions")
    g.add_argument("--context-terms", type=int, default=60,
                   help="most words to take from --context-file (keep it modest)")
    g.add_argument("--boost", type=float, default=None,
                   help="strength of the name/term bias (library default 2.0; try 3-4)")
    g.add_argument("--vad-threshold", type=float, default=None,
                   help="speech detector sensitivity (library default 0.5; lower = longer "
                        "lines with more context, higher = shorter chunks)")
    g.add_argument("--update-interval", type=float, default=0.3,
                   help="seconds between draft updates (the library batches if the CPU is slow)")
    g.add_argument("--flush-silence", type=float, default=2.5,
                   help="seconds of silence fed to close a line when the PC goes quiet")
    g.add_argument("--cache", default=str(HERE / "models" / "moonshine"),
                   help="where model files are stored")

    g = p.add_argument_group("overlay")
    g.add_argument("--font", default="Segoe UI")
    g.add_argument("--font-size", type=int, default=30)
    g.add_argument("--lines", type=int, default=2)
    g.add_argument("--width-frac", type=float, default=0.7)
    g.add_argument("--opacity", type=float, default=0.85)
    g.add_argument("--clear-after", type=float, default=5.0)
    g.add_argument("--bottom-margin", type=int, default=90)

    g = p.add_argument_group("misc")
    g.add_argument("--speaker", default="", help="part of the output device's name to capture")
    g.add_argument("--list-devices", action="store_true")
    g.add_argument("--download-only", action="store_true", help="download the model and exit")
    g.add_argument("--log", default="", help="append finished lines to this text file")
    g.add_argument("--verbose", action="store_true",
                   help="print per-line latency and a status line every 10 s")
    g.add_argument("--keepalive", action="store_true",
                   help="EXPERIMENTAL: play inaudible silence so Windows loopback never goes "
                        "idle (try if captions stop after pauses or quiet scenes)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if args.list_devices:
        list_speakers()
        return 0

    try:
        import moonshine_voice  # noqa: F401
    except ImportError:
        print("Moonshine is not installed. Run:  pip install moonshine-voice", file=sys.stderr)
        return 1

    if args.download_only:
        try:
            path, _ = fetch_model(args, make_progress())
            print(f"Model '{args.model}' is ready: {path}")
            return 0
        except Exception as e:
            print(f"Download/load failed: {e}", file=sys.stderr)
            return 1

    stop = threading.Event()
    audio_q, ui_q = queue.Queue(), queue.Queue()
    AudioCapture(audio_q, ui_q, stop, args.speaker, keepalive=args.keepalive).start()
    MoonshineWorker(audio_q, ui_q, args, stop).start()
    if args.verbose:
        Heartbeat(audio_q, stop).start()
    try:
        CaptionWindow(ui_q, args, stop).run()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
    return 0


if __name__ == "__main__":
    sys.exit(main())
