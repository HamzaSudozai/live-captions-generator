import queue
import tempfile
import threading
import time

import pytest

import moonshine_captions as mc
from conftest import FakeTranscriber, line_event


def wait_for(predicate, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def wait_for_event(ui_q, events, wanted, timeout=5.0):
    """Drain ui_q into events until `wanted` is among them."""
    def check():
        while not ui_q.empty():
            events.append(ui_q.get())
        return wanted in events
    return wait_for(check, timeout)


def start_worker(argv):
    """Starts a worker on a fake model; returns (audio_q, ui_q, stop, events, transcriber)."""
    args = mc.parse_args(["--cache", tempfile.mkdtemp()] + argv)   # never write into the repo
    audio_q, ui_q, stop = queue.Queue(), queue.Queue(), threading.Event()
    mc.MoonshineWorker(audio_q, ui_q, args, stop).start()
    events = []

    def pump():
        while not ui_q.empty():
            events.append(ui_q.get())
        return any(k == "status" and p.startswith("Listening") for k, p in events)

    assert wait_for(pump), events
    return audio_q, ui_q, stop, events, FakeTranscriber.instances[-1]


def stop_worker(stop):
    stop.set()
    time.sleep(0.25)


# ---- model download -----------------------------------------------------------------------
@pytest.mark.parametrize("name, member", [("tiny", "TINY_STREAMING"), ("small", "SMALL_STREAMING"),
                                          ("medium", "MEDIUM_STREAMING")])
def test_model_names_map_to_streaming_architectures(fake_moonshine, tmp_path, name, member):
    args = mc.parse_args(["--model", name, "--cache", str(tmp_path / "m")])
    path, arch = mc.fetch_model(args)
    assert arch == getattr(fake_moonshine.ModelArch, member)
    assert fake_moonshine.downloads[-1][0] == "en"
    assert (tmp_path / "m").is_dir()


def test_download_only_exit_codes(fake_moonshine, tmp_path):
    assert mc.main(["--download-only", "--model", "tiny", "--cache", str(tmp_path)]) == 0

    def fail(*a, **k):
        raise OSError("network down")

    fake_moonshine.get_model_for_language = fail
    assert mc.main(["--download-only", "--model", "tiny", "--cache", str(tmp_path)]) == 1


# ---- listener -----------------------------------------------------------------------------
def test_listener_turns_line_events_into_overlay_events(fake_moonshine):
    q = queue.Queue()
    listener = mc.make_listener(fake_moonshine.TranscriptEventListener, q, mc.parse_args([]), None)
    listener.on_line_started(line_event(""))
    listener.on_line_text_changed(line_event(" hello "))
    listener.on_line_completed(line_event(" Hello. "))
    events = []
    while not q.empty():
        events.append(q.get())
    assert events == [("partial", "hello"), ("partial", ""), ("final", "Hello.")]


# ---- worker -----------------------------------------------------------------------------------
def drive_one_line(t, data):
    """Fake recognizer: opens a line after 0.5 s of sound, closes it after 0.3 s of silence."""
    if any(data):
        t.real, t.quiet = getattr(t, "real", 0.0) + len(data) / 16000, 0.0
    else:
        t.quiet = getattr(t, "quiet", 0.0) + len(data) / 16000
    if not getattr(t, "open", False) and getattr(t, "real", 0.0) >= 0.5:
        t.open = True
        t.listener.on_line_started(line_event(""))
        t.listener.on_line_text_changed(line_event("come on"))
    if getattr(t, "open", False) and t.quiet >= 0.3:
        t.open = False
        t.listener.on_line_completed(line_event("  Come on, let's go.  "))


def test_worker_streams_audio_and_closes_the_line_on_silence(fake_moonshine):
    import numpy as np
    FakeTranscriber.on_add = None
    original_init = FakeTranscriber.__init__

    def init(self, *a, **k):
        original_init(self, *a, **k)
        self.on_add = drive_one_line

    FakeTranscriber.__init__ = init
    try:
        audio_q, ui_q, stop, events, t = start_worker(["--flush-silence", "1.0"])
        for _ in range(8):
            audio_q.put((0.1 * np.sign(np.random.randn(1600))).astype(np.float32))
            time.sleep(0.05)
        assert wait_for_event(ui_q, events, ("final", "Come on, let's go."))
        time.sleep(1.4)                      # --flush-silence is 1.0 s: feeding must stop by now
        settled = t.zero_calls
        time.sleep(0.5)
        assert t.zero_calls == settled, "silence feeding must stop after --flush-silence"
        stop_worker(stop)
        while not ui_q.empty():
            events.append(ui_q.get())
        assert ("partial", "come on") in events
        assert t.starts == 1 and t.stops >= 1 and t.closed
    finally:
        FakeTranscriber.__init__ = original_init


def test_worker_survives_an_exception_inside_add_audio(fake_moonshine):
    import numpy as np
    state = {"raised": False}

    def flaky(t, data):
        if any(data) and not state["raised"]:
            state["raised"] = True
            raise RuntimeError("simulated native error")
        if any(data):
            t.listener.on_line_completed(line_event("Still alive."))

    original_init = FakeTranscriber.__init__

    def init(self, *a, **k):
        original_init(self, *a, **k)
        self.on_add = flaky

    FakeTranscriber.__init__ = init
    try:
        audio_q, ui_q, stop, events, t = start_worker([])
        for _ in range(4):
            audio_q.put((0.1 * np.sign(np.random.randn(1600))).astype(np.float32))
            time.sleep(0.1)
        assert wait_for_event(ui_q, events, ("final", "Still alive."))
        stop_worker(stop)
        while not ui_q.empty():
            events.append(ui_q.get())
        assert any(k == "status" and "recovering" in p for k, p in events)
        assert t.starts >= 2 and t.stops >= 2          # session restarted after the error
    finally:
        FakeTranscriber.__init__ = original_init


# ---- vocabulary bias and options ------------------------------------------------------------------
def test_terms_use_set_keyterms_and_default_options_are_untouched(fake_moonshine):
    _, _, stop, _, t = start_worker(["--terms", "Alex Rivera, Dr. Okafor"])
    stop_worker(stop)
    assert t.calls == [("keyterms", ["Alex Rivera", "Dr. Okafor"])]
    assert t.options is None


def test_boost_and_vad_threshold_are_passed_as_options(fake_moonshine):
    _, _, stop, _, t = start_worker(["--boost", "3", "--vad-threshold", "0.35"])
    stop_worker(stop)
    assert t.options == {"keyterm_boost": 3.0, "vad_threshold": 0.35}


def test_context_file_and_terms_are_merged_into_one_call(fake_moonshine, tmp_path):
    ctx = tmp_path / "ctx.txt"
    ctx.write_text("Harbour Lights. The Meridian Club. Dr. Okafor.", encoding="utf-8")
    _, _, stop, _, t = start_worker(["--terms", "Alex Rivera", "--context-file", str(ctx),
                                     "--context-terms", "40"])
    stop_worker(stop)
    # set_keyterms() and set_context() each replace the other, so only one may be called
    assert len(t.calls) == 1 and t.calls[0][0] == "context"
    assert t.calls[0][1].startswith("Alex Rivera\n") and "Harbour Lights" in t.calls[0][1]
    assert t.calls[0][2] == 40


def test_missing_context_file_falls_back_to_terms(fake_moonshine, tmp_path):
    _, _, stop, _, t = start_worker(["--terms", "Alex Rivera",
                                     "--context-file", str(tmp_path / "missing.txt")])
    stop_worker(stop)
    assert t.calls == [("keyterms", ["Alex Rivera"])]
