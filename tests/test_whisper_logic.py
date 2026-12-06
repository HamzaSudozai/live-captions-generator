import collections
import queue
import threading
import time

import numpy as np

import whisper_captions as wc
from captions_common import SAMPLE_RATE

Seg = collections.namedtuple("Seg", "start end text avg_logprob no_speech_prob compression_ratio")


def seg(text, logprob, no_speech, ratio=1.0):
    return Seg(0, 1, text, logprob, no_speech, ratio)


# ---- hallucination filter ----------------------------------------------------------------
def test_confident_real_line_survives():
    assert wc.keep_segment(seg(" Thank you.", -0.2, 0.05))


def test_hallucinated_phrase_over_noise_is_dropped():
    assert not wc.keep_segment(seg(" Thank you.", -0.9, 0.5))


def test_sound_annotations_dropped_unless_requested():
    assert not wc.keep_segment(seg(" [Music]", -0.2, 0.05))
    assert wc.keep_segment(seg(" [Music]", -0.2, 0.05), keep_annotations=True)


def test_repetition_loops_are_dropped():
    assert not wc.keep_segment(seg(" la la la la", -0.3, 0.05, ratio=3.0))


def test_empty_and_very_unsure_segments_are_dropped():
    assert not wc.keep_segment(seg("   ", -0.1, 0.0))
    assert not wc.keep_segment(seg(" maybe words", -1.6, 0.1))


# ---- streaming commit logic ----------------------------------------------------------------
class FakeModel:
    """Finds loud regions in the buffer; amplitude 0.1*k encodes 'region k'."""

    def transcribe(self, audio, **kw):
        win = int(0.1 * SAMPLE_RATE)
        env = [np.abs(audio[i * win:(i + 1) * win]).mean() for i in range(len(audio) // win)]
        segs, i = [], 0
        while i < len(env):
            if env[i] > 0.02:
                j = i
                while j + 1 < len(env) and env[j + 1] > 0.02:
                    j += 1
                k = round(float(np.mean(env[i:j + 1])) / 0.1)
                segs.append(Seg(i * 0.1, (j + 1) * 0.1, f" region{k}", -0.3, 0.05, 1.2))
                i = j + 1
            else:
                i += 1
        return iter(segs), None


def block(amplitude):
    n = int(SAMPLE_RATE * 0.1)
    return (amplitude * np.sign(np.random.randn(n))).astype(np.float32)


def test_each_phrase_is_committed_once_in_order_and_draft_clears():
    args = wc.parse_args(["--step", "0.2", "--hold", "0.3", "--flush-after", "0.5"])
    audio_q, ui_q, stop = queue.Queue(), queue.Queue(), threading.Event()
    wc.Transcriber(audio_q, ui_q, args, stop, model=FakeModel()).start()

    # (amplitude, number of 0.1 s blocks): silence, three bursts of "speech" with gaps
    for amp, n in [(0.0, 3), (0.1, 10), (0.0, 6), (0.2, 10), (0.0, 6), (0.3, 8)]:
        for _ in range(n):
            audio_q.put(block(amp))
            time.sleep(0.1)
    time.sleep(1.5)          # audio stops -> the transcriber flushes what is left
    stop.set()

    events = []
    while not ui_q.empty():
        events.append(ui_q.get())
    finals = [text for kind, text in events if kind == "final"]
    partials = [text for kind, text in events if kind == "partial"]
    assert finals == ["region1", "region2", "region3"]
    assert partials[-1] == ""
