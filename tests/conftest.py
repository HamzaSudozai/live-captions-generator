"""Hermetic test fixtures: no model downloads, no audio hardware, no display."""
import enum
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class FakeFont:
    def __init__(self, **kw):
        self.size = kw.get("size", 30)

    def metrics(self, what):
        return 40

    def measure(self, text):
        return 43 * 17  # ~17 px per character

    def cget(self, key):
        return self.size

    def configure(self, **kw):
        self.size = kw.get("size", self.size)


@pytest.fixture
def fake_tk(monkeypatch):
    """A mocked tkinter so CaptionWindow can be built headless. Returns the root mock."""
    tk, tkfont = MagicMock(), MagicMock()
    tkfont.Font = FakeFont
    tk.font = tkfont
    root = tk.Tk.return_value
    root.winfo_screenwidth.return_value = 1920
    root.winfo_screenheight.return_value = 1080
    root.winfo_x.return_value = 100
    root.winfo_y.return_value = 900
    monkeypatch.setitem(sys.modules, "tkinter", tk)
    monkeypatch.setitem(sys.modules, "tkinter.font", tkfont)
    return root


class FakeTranscriber:
    """Stands in for moonshine_voice.Transcriber and records how it was driven."""
    instances = []

    def __init__(self, model_path, model_arch, update_interval=0.5, options=None, **kw):
        self.options = options
        self.listener = None
        self.calls = []            # ("keyterms"|"context", ...)
        self.real_calls = 0
        self.zero_calls = 0
        self.starts = self.stops = 0
        self.closed = False
        self.on_add = None         # optional hook: on_add(self, data) for custom behaviour
        FakeTranscriber.instances.append(self)

    def set_keyterms(self, terms):
        self.calls.append(("keyterms", list(terms)))

    def set_context(self, text, max_terms=0):
        self.calls.append(("context", text, max_terms))

    def add_listener(self, listener):
        self.listener = listener

    def start(self):
        self.starts += 1

    def stop(self):
        self.stops += 1

    def close(self):
        self.closed = True

    def add_audio(self, data, sample_rate=16000):
        assert isinstance(data, list) and sample_rate == 16000
        if any(data):
            self.real_calls += 1
        else:
            self.zero_calls += 1
        if self.on_add:
            self.on_add(self, data)


@pytest.fixture
def fake_moonshine(monkeypatch):
    """Installs a fake `moonshine_voice` module; returns it with `.downloads` recording calls."""
    class ModelArch(enum.IntEnum):
        TINY = 0
        BASE = 1
        TINY_STREAMING = 2
        BASE_STREAMING = 3
        SMALL_STREAMING = 4
        MEDIUM_STREAMING = 5

    class TranscriptEventListener:
        def on_line_started(self, event): pass
        def on_line_text_changed(self, event): pass
        def on_line_completed(self, event): pass
        def on_error(self, event): pass

    mod = types.ModuleType("moonshine_voice")
    mod.ModelArch = ModelArch
    mod.TranscriptEventListener = TranscriptEventListener
    mod.Transcriber = FakeTranscriber
    mod.downloads = []

    def get_model_for_language(lang="en", arch=None, cache_root=None, on_progress=None, **kw):
        mod.downloads.append((lang, arch, str(cache_root)))
        if on_progress:
            for fraction in (0.0, 0.5, 1.0):
                on_progress(fraction, "encoder.ort")
        return "/fake/model", arch

    mod.get_model_for_language = get_model_for_language
    FakeTranscriber.instances = []
    monkeypatch.setitem(sys.modules, "moonshine_voice", mod)
    return mod


def line_event(text, latency=180):
    return types.SimpleNamespace(
        line=types.SimpleNamespace(text=text, last_transcription_latency_ms=latency))
