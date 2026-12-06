#!/usr/bin/env python3
"""
Whisper engine for live-captions: live, offline captions for whatever your PC is
playing, using faster-whisper.

Whisper re-encodes a padded 30-second window on every pass, so on a weak CPU it
lags: expect several seconds per pass for small.en and ~1.5-2 s for base.en on a
4-core laptop. Moonshine (moonshine_captions.py) is the better choice there.

    python whisper_captions.py                     # defaults: small.en, CPU, int8
    python whisper_captions.py --model base.en     # faster, a bit less accurate
    python whisper_captions.py --model models/base.en   # a local model folder
    python whisper_captions.py --list-devices
    python whisper_captions.py --download-only     # fetch the model and exit

Overlay controls: drag with the left mouse button, right-click for the menu.
"""
import argparse
import os
import queue
import re
import sys
import threading
import time

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np

from captions_common import (EMPTY, GAPS, SAMPLE_RATE, AudioCapture, CaptionWindow,
                             list_speakers, log)

MIN_SECONDS = 0.4            # don't bother transcribing less than this
SILENCE_RMS = 0.0015         # below this, a buffer counts as silence

# Phrases Whisper tends to invent over silence, music or noise. They are only
# dropped when the segment is also low-confidence, so real lines survive.
HALLUCINATIONS = {
    "thank you", "thanks", "thanks for watching", "thank you for watching",
    "please subscribe", "you", "bye", "bye bye", "the end", "so",
    "subtitles by the amaraorg community", "transcribed by",
}
ANNOTATION = re.compile(r"\s*[\[\(\*\u266a].*[\]\)\*\u266a]\s*$", re.S)


# --------------------------------------------------------------------------- #
# Transcription
# --------------------------------------------------------------------------- #
def load_model(args):
    from faster_whisper import WhisperModel
    return WhisperModel(args.model, device=args.device,
                        compute_type=args.compute_type, cpu_threads=args.threads)


def keep_segment(seg, keep_annotations=False):
    text = seg.text.strip()
    if not text:
        return False
    if seg.compression_ratio > 2.4:                      # repetition loops
        return False
    if seg.avg_logprob < -1.3:                           # very unsure
        return False
    if seg.no_speech_prob > 0.6 and seg.avg_logprob < -0.7:
        return False
    norm = re.sub(r"[^\w\s]", "", text.lower()).strip()
    if norm in HALLUCINATIONS and (seg.no_speech_prob > 0.4 or seg.avg_logprob < -0.6):
        return False
    if not keep_annotations and ANNOTATION.match(text):  # "[Music]", "(sighs)"
        return False
    return True


class Transcriber(threading.Thread):
    """Sliding-window streaming: re-transcribe the growing buffer every `step`
    seconds. Segments that ended safely before the buffer's tail are committed
    (shown in white, audio trimmed); the rest is shown as a grey draft."""

    def __init__(self, audio_q, ui_q, args, stop, model=None):
        super().__init__(daemon=True, name="transcriber")
        self.audio_q, self.ui_q, self.args, self.stop = audio_q, ui_q, args, stop
        self.model = model
        self.recent = ""
        self.last_commit = ""
        self.language = None if args.language == "auto" else args.language
        self.logf = open(args.log, "a", encoding="utf-8") if args.log else None

    # -- helpers ----------------------------------------------------------- #
    def _drain(self):
        while True:
            try:
                self.audio_q.get_nowait()
            except queue.Empty:
                return

    def _emit_final(self, text):
        if not text:
            return
        if len(text) > 15 and text == self.last_commit:  # stuck-loop guard
            return
        self.last_commit = text
        self.recent = (self.recent + " " + text).strip()[-400:]
        self.ui_q.put(("final", text))
        if self.logf:
            self.logf.write(f"[{time.strftime('%H:%M:%S')}] {text}\n")
            self.logf.flush()

    def _emit_partial(self, text):
        self.ui_q.put(("partial", text))

    def _transcribe(self, audio):
        a = self.args
        prompt = " ".join(p for p in (a.prompt, self.recent[-a.prompt_chars:]) if p) or None
        segments, _ = self.model.transcribe(
            audio,
            language=self.language,
            task=a.task,
            beam_size=a.beam,
            temperature=0.0,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 350, "speech_pad_ms": 120},
            condition_on_previous_text=False,
            initial_prompt=prompt,
            no_speech_threshold=0.6,
            word_timestamps=False,
        )
        return [s for s in segments if keep_segment(s, a.keep_annotations)]

    # -- one transcription pass ------------------------------------------- #
    def _step(self, buf, final):
        dur = buf.size / SAMPLE_RATE
        if dur < MIN_SECONDS:
            return EMPTY if final else buf
        if float(np.sqrt(np.mean(np.square(buf)))) < SILENCE_RMS:
            self._emit_partial("")
            return EMPTY

        t0 = time.monotonic()
        segs = self._transcribe(buf)
        if self.args.verbose:
            gaps, GAPS[0] = GAPS[0], 0
            log(f"[asr] {dur:4.1f}s audio -> {time.monotonic() - t0:4.1f}s, "
                f"{len(segs)} segment(s), {gaps} audio gap(s)"
                f"{' (flush)' if final else ''}")

        if not segs:
            self._emit_partial("")
            if final:
                return EMPTY
            return buf[-SAMPLE_RATE:] if dur > 2.5 else buf  # keep a lead-in

        commit, draft, consumed = [], [], 0
        if final or dur > self.args.max_window:
            commit, consumed = segs, buf.size
        else:
            for i, s in enumerate(segs):
                if s.end <= dur - self.args.hold:
                    commit.append(s)
                    consumed = min(buf.size, int(s.end * SAMPLE_RATE))
                else:
                    draft = segs[i:]
                    break

        self._emit_final(" ".join(s.text.strip() for s in commit))
        self._emit_partial(" ".join(s.text.strip() for s in draft))
        return buf[consumed:]

    # -- main loop --------------------------------------------------------- #
    def run(self):
        try:
            if self.model is None:
                self.ui_q.put(("status", f"Loading model '{self.args.model}' "
                                         "(first run downloads it, be patient)..."))
                self.model = load_model(self.args)
        except Exception as e:
            log(f"[model] failed to load: {e}")
            self.ui_q.put(("status", f"Model failed to load: {e}"))
            return

        self._drain()  # audio captured while the model was loading is stale
        self.ui_q.put(("status", "Listening - play something"))
        a = self.args
        buf, last_run, dirty = EMPTY, 0.0, False
        last_audio = time.monotonic()

        while not self.stop.is_set():
            try:
                blocks = [self.audio_q.get(timeout=0.1)]
                while True:
                    try:
                        blocks.append(self.audio_q.get_nowait())
                    except queue.Empty:
                        break
                buf = np.concatenate([buf, *blocks])
                last_audio, dirty = time.monotonic(), True
            except queue.Empty:
                pass

            if buf.size > 30 * SAMPLE_RATE:  # CPU can't keep up: drop the oldest
                log("[asr] falling behind - try a smaller model (--model base.en)")
                buf = buf[-15 * SAMPLE_RATE:]

            now = time.monotonic()
            if buf.size == 0:
                continue
            if now - last_audio >= a.flush_after:      # audio stopped: finish up
                buf = self._step(buf, final=True)
                dirty, last_run = False, time.monotonic()
            elif dirty and buf.size >= MIN_SECONDS * SAMPLE_RATE and now - last_run >= a.step:
                buf = self._step(buf, final=False)
                dirty, last_run = False, time.monotonic()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Live offline captions for system audio.")
    g = p.add_argument_group("recognition")
    g.add_argument("--model", default="small.en",
                   help="tiny.en, base.en, small.en (default), medium.en, or a multilingual "
                        "name like small / medium")
    g.add_argument("--language", default="en", help="language code, or 'auto' (multilingual models)")
    g.add_argument("--task", choices=["transcribe", "translate"], default="transcribe",
                   help="'translate' outputs English from foreign speech (multilingual models only)")
    g.add_argument("--device", default="cpu", help="cpu, cuda or auto")
    g.add_argument("--compute-type", default="int8", help="int8 (CPU), float16 (GPU), ...")
    g.add_argument("--threads", type=int, default=max(2, (os.cpu_count() or 4) // 2),
                   help="CPU threads for the model (default: about the physical core count)")
    g.add_argument("--beam", type=int, default=1, help="1 = fastest; 2-5 = a bit more accurate")
    g.add_argument("--prompt", default="",
                   help="hint text: character names, places, jargon from the show")
    g.add_argument("--prompt-chars", type=int, default=200,
                   help="how much recent text to feed back as context")
    g.add_argument("--keep-annotations", action="store_true",
                   help="keep sound cues like [Music]")

    g = p.add_argument_group("streaming")
    g.add_argument("--step", type=float, default=1.0, help="min seconds between passes")
    g.add_argument("--hold", type=float, default=1.0,
                   help="seconds at the buffer's end treated as unfinished speech")
    g.add_argument("--max-window", type=float, default=12.0, help="force-commit after this many seconds")
    g.add_argument("--flush-after", type=float, default=0.9, help="finalize after this much silence")

    g = p.add_argument_group("overlay")
    g.add_argument("--font", default="Segoe UI")
    g.add_argument("--font-size", type=int, default=30)
    g.add_argument("--lines", type=int, default=2)
    g.add_argument("--width-frac", type=float, default=0.7, help="bar width as a fraction of the screen")
    g.add_argument("--opacity", type=float, default=0.85)
    g.add_argument("--clear-after", type=float, default=5.0, help="hide old text after N silent seconds")
    g.add_argument("--bottom-margin", type=int, default=90)

    g = p.add_argument_group("misc")
    g.add_argument("--speaker", default="", help="part of the output device's name to capture")
    g.add_argument("--list-devices", action="store_true")
    g.add_argument("--download-only", action="store_true", help="download the model and exit")
    g.add_argument("--log", default="", help="append finished lines to this text file")
    g.add_argument("--verbose", action="store_true", help="print timing for each pass")
    args = p.parse_args(argv)

    if args.model.endswith(".en") and args.language not in ("en", "auto"):
        log(f"[warn] {args.model} is English-only; forcing --language en")
    if args.model.endswith(".en"):
        args.language = "en"
        if args.task == "translate":
            log("[warn] --task translate needs a multilingual model; using transcribe")
            args.task = "transcribe"
    return args


def main(argv=None):
    args = parse_args(argv)

    if args.list_devices:
        list_speakers()
        return 0

    if args.download_only:
        try:
            load_model(args)
            print(f"Model '{args.model}' is ready.")
            return 0
        except Exception as e:
            print(f"Download/load failed: {e}", file=sys.stderr)
            return 1

    stop = threading.Event()
    audio_q, ui_q = queue.Queue(), queue.Queue()
    AudioCapture(audio_q, ui_q, stop, args.speaker).start()
    Transcriber(audio_q, ui_q, args, stop).start()
    try:
        CaptionWindow(ui_q, args, stop).run()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
    return 0


if __name__ == "__main__":
    sys.exit(main())
