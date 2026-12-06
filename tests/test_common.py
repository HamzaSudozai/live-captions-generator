import queue
import sys
import threading
import time
import types

import numpy as np
import pytest

import captions_common as cc
from captions_common import AudioCapture, CaptionWindow, Heartbeat, to_16k_mono


# ---- resampling -------------------------------------------------------------------
@pytest.mark.parametrize("sr, frames, expected", [
    (16000, 1600, 1600),
    (48000, 4800, 1600),
    (44100, 4410, 1600),
])
def test_to_16k_mono_shapes(sr, frames, expected):
    stereo = np.random.randn(frames, 2).astype(np.float32)
    out = to_16k_mono(stereo, sr)
    assert out.dtype == np.float32 and out.ndim == 1
    assert abs(out.shape[0] - expected) <= 1


def test_to_16k_mono_accepts_mono_input():
    assert to_16k_mono(np.random.randn(1600).astype(np.float32), 16000).shape == (1600,)


# ---- audio capture ------------------------------------------------------------------
class FakeRecorder:
    def __init__(self, stop, n_blocks):
        self.stop, self.n, self.calls = stop, n_blocks, 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def record(self, numframes):
        self.calls += 1
        if self.calls >= self.n:
            self.stop.set()
        return np.random.randn(numframes, 2).astype(np.float32) * 0.1


class FakeMic:
    def __init__(self, stop, n_blocks):
        self.stop, self.n = stop, n_blocks

    def recorder(self, samplerate):
        return FakeRecorder(self.stop, self.n)


@pytest.mark.parametrize("sr", [16000, 48000])
def test_capture_loop_counts_blocks_and_resamples(sr):
    cc.STATS["blocks"] = 0
    stop, out_q = threading.Event(), queue.Queue()
    AudioCapture(out_q, queue.Queue(), stop)._loop(FakeMic(stop, 5), sr)
    blocks = [out_q.get_nowait() for _ in range(out_q.qsize())]
    assert cc.STATS["blocks"] == 5
    assert all(b.shape == (1600,) for b in blocks)


class FakeSpeaker:
    def __init__(self, name, stop=None):
        self.name, self.stop, self.played = name, stop, []

    def player(self, samplerate, channels):
        assert samplerate == 48000 and channels == 2
        speaker = self

        class Player:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def play(self, block):
                speaker.played.append(block.shape)
                if len(speaker.played) >= 3:
                    speaker.stop.set()

        return Player()


def fake_soundcard(speakers, default):
    return types.SimpleNamespace(all_speakers=lambda: speakers, default_speaker=lambda: default)


def test_speaker_filter_picks_matching_device(monkeypatch):
    a, b = FakeSpeaker("Speakers (Realtek)"), FakeSpeaker("Headphones (USB)")
    sc = fake_soundcard([a, b], a)
    assert AudioCapture(None, None, None, "usb")._pick_speaker(sc) is b
    assert AudioCapture(None, None, None, "")._pick_speaker(sc) is a
    with pytest.raises(RuntimeError):
        AudioCapture(None, None, None, "nonexistent")._pick_speaker(sc)


def test_keepalive_plays_silence(monkeypatch):
    stop = threading.Event()
    speaker = FakeSpeaker("Speakers", stop)
    monkeypatch.setitem(sys.modules, "soundcard", fake_soundcard([speaker], speaker))
    AudioCapture(queue.Queue(), queue.Queue(), stop, keepalive=True)._keepalive_loop()
    assert speaker.played == [(4800, 2)] * 3


def test_keepalive_failure_is_not_fatal(monkeypatch):
    broken = types.SimpleNamespace(all_speakers=lambda: 1 / 0, default_speaker=lambda: None)
    monkeypatch.setitem(sys.modules, "soundcard", broken)
    AudioCapture(queue.Queue(), queue.Queue(), threading.Event(), keepalive=True)._keepalive_loop()


# ---- heartbeat ------------------------------------------------------------------------
def test_heartbeat_flags_problems():
    d = Heartbeat.describe
    assert "<--" not in d(100, 10, 0, 0.0, 3)
    assert "NO AUDIO RECEIVED" in d(0, 10, 0, 0.0, 40)
    assert "stuck" in d(100, 10, 0, 15.0, 40)
    assert "piling up" in d(100, 10, 80, 0.0, 5)


# ---- overlay ----------------------------------------------------------------------------
def make_args(**over):
    base = dict(font="Segoe UI", font_size=30, lines=2, width_frac=0.7, opacity=0.85,
                clear_after=5.0, bottom_margin=90)
    base.update(over)
    return types.SimpleNamespace(**base)


def shown(win):
    """(finished text, draft text) from the most recent render."""
    calls = win.text.insert.call_args_list
    return calls[-2].args[1], calls[-1].args[1]


def test_overlay_shows_status_then_text(fake_tk):
    q, stop = queue.Queue(), threading.Event()
    win = CaptionWindow(q, make_args(), stop)
    assert shown(win) == ("", "Starting...")
    q.put(("partial", "and as for dir"))
    win.poll()
    assert shown(win) == ("", "and as for dir")
    q.put(("final", "and as for directions"))
    q.put(("partial", "turn left"))
    win.poll()
    assert shown(win) == ("and as for directions", " turn left")


def test_overlay_trims_long_text_to_visible_budget(fake_tk):
    q = queue.Queue()
    win = CaptionWindow(q, make_args(), threading.Event())
    q.put(("final", "word " * 200))
    win.poll()
    fin, par = shown(win)
    assert len(fin) + len(par) <= win._max_chars()


def test_overlay_clears_old_text_when_idle(fake_tk):
    q = queue.Queue()
    win = CaptionWindow(q, make_args(clear_after=0.05), threading.Event())
    q.put(("final", "hello there"))
    win.poll()
    assert shown(win)[0] == "hello there"
    time.sleep(0.15)
    win.poll()
    assert shown(win)[0] == ""


def test_overlay_menu_actions(fake_tk):
    stop = threading.Event()
    win = CaptionWindow(queue.Queue(), make_args(), stop)
    win._resize_font(+2)
    assert win.font.size == 32
    win._opacity(-0.1)
    assert abs(win.opacity - 0.75) < 1e-9
    win._clear()
    win.quit()
    assert stop.is_set()


def test_overlay_keeps_polling_after_an_internal_error(fake_tk):
    win = CaptionWindow(queue.Queue(), make_args(), threading.Event())

    def boom():
        raise ValueError("render bug")

    win._poll_once = boom
    fake_tk.after.reset_mock()
    win.poll()
    assert fake_tk.after.called and fake_tk.after.call_args.args[0] == 80
