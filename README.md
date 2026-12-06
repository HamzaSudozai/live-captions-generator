# live-captions-generator

Offline, real-time captions for whatever your PC is playing, shown in a small
draggable overlay. Once the models are downloaded, nothing leaves your machine.

> **Status: early and experimental.** Built and tested on one Windows 11 laptop
> (4-core Intel i5-8250U, no GPU). See [Limitations](#limitations) before relying on it.
> <img width="1456" height="816" alt="image" src="https://github.com/user-attachments/assets/e95f4363-fb2b-4f5f-b4f5-2e20d03afab8" />


## How it works

```
system audio (WASAPI loopback) --> speech recognizer --> caption overlay
        soundcard                  Moonshine or Whisper     tkinter
```

Finished text is shown in white, the live draft in grey. Two recognizers are included:

| | `moonshine_captions.py` (recommended) | `whisper_captions.py` |
|---|---|---|
| Engine | [Moonshine](https://moonshine-voice.readthedocs.io), streaming | [faster-whisper](https://pypi.org/project/faster-whisper/) |
| Behaviour | Draft text grows as speech arrives | Re-transcribes a sliding window |
| On my laptop (CPU only) | finished lines in roughly 0.15-1.3 s | 5-7 s per pass with `small.en`, 1.5-2 s with `base.en` |
| Best for | Weak or CPU-only machines | Machines where Whisper is fast enough (e.g. with a GPU) |

The timings are my own measurements on that one machine; yours will differ. Whisper
pads every pass to a fixed 30-second window, which is why it lags on a weak CPU.
Moonshine publishes its own accuracy and latency comparison in
[its docs](https://moonshine-voice.readthedocs.io/en/latest/moonshine-vs-whisper/).

## Requirements

- Windows 11 (tested). Other platforms are untested.
- Python 3.12 (tested); 3.10+ is probably fine.
- No GPU needed.

## Install

```powershell
git clone https://github.com/HamzaSudozai/live-captions-generator.git
cd live-captions-generator
python -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

If typing `python` opens the Microsoft Store, install Python from python.org (tick
"Add python.exe to PATH") or call the interpreter by its full path.

Download the model once. The downloader resumes interrupted transfers, and this loop
retries it if your connection drops:

```powershell
do { .\venv\Scripts\python.exe moonshine_captions.py --download-only } while ($LASTEXITCODE -ne 0)
```

Run it, then play something:

```powershell
.\venv\Scripts\python.exe moonshine_captions.py
```

Drag the bar with the left mouse button; right-click it for text size, opacity and quit.

## Moonshine options

| Option | What it does |
|---|---|
| `--model tiny\|small\|medium` | `small` is the default; `medium` is the most accurate and the heaviest |
| `--terms "Alex Rivera, Dr. Okafor"` | Names and jargon to favour |
| `--context-file notes.txt` | Favour the unusual words in a text file, e.g. a plot summary or cast list (see `examples/`) |
| `--context-terms N` | Most words to take from the context file (default 60; keep it modest) |
| `--boost X` | Strength of the name bias (library default 2.0) |
| `--vad-threshold X` | Speech-detector sensitivity (library default 0.5). Experimental: lower gives longer lines, higher gives shorter chunks |
| `--font-size`, `--lines`, `--opacity`, `--width-frac`, `--bottom-margin` | Overlay appearance |
| `--speaker "name"`, `--list-devices` | Capture a specific output device |
| `--log file.txt` | Append finished lines to a text file |
| `--verbose` | Per-line latency, plus a status line every 10 s (see Troubleshooting) |
| `--keepalive` | **Experimental.** Play inaudible silence so Windows loopback never goes idle |

Run `moonshine_captions.py --help` for the full list.

The name bias helps with proper nouns, not with accents or mumbling. Start with the
defaults: a long list or a high boost can pull listed words into places they don't belong.

## Whisper backend

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-whisper.txt
.\venv\Scripts\python.exe whisper_captions.py --model base.en
```

Models come from the Hugging Face Hub. If the downloader stalls, fetch `config.json`,
`tokenizer.json`, `vocabulary.txt` and `model.bin` from the model's repository (for
example `Systran/faster-whisper-base.en`) into a folder and pass it with
`--model path/to/folder`. Whisper has the same overlay options and adds `--prompt`
(hint text), `--beam`, `--language` and `--task translate`.

## Troubleshooting

**Captions stop, or never start.** Run with `--verbose`. A status line appears every
10 seconds:

| Status line says | Meaning |
|---|---|
| `NO AUDIO RECEIVED` while sound is playing | Capture stalled. Try `--keepalive`, or `--list-devices` / `--speaker` |
| `recognizer busy for Ns (stuck?)` | The recognizer hung. Try `--model tiny` |
| `audio is piling up` | The recognizer can't keep up. Use a smaller model |
| Traceback in the terminal | Please open an issue and paste it |

**The bar is hidden behind a full-screen video.** Use windowed or borderless full-screen;
exclusive full-screen can't be overlaid.

**Wrong output device.** `--list-devices` shows what's available; `--speaker "usb"`
picks one by part of its name.

## Limitations

- Heavy accents, mumbling and dialogue under loud music produce wrong guesses, and the
  guesses can read like plausible dialogue. There is no built-in way to flag them:
  Moonshine's optional per-word confidence reported 1.00 on every line in my testing,
  so I removed that feature.
- The grey draft can change as more audio arrives.
- English only in these scripts, and tested on one machine.
- Known issue: an early version occasionally stopped producing captions after a while,
  and the cause wasn't pinned down. If it happens, run with `--verbose` and please open
  an issue with the status lines.
- `--keepalive` and the automatic recovery paths are lightly tested.

## Development

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\venv\Scripts\python.exe -m pytest
```

The tests use fakes, so they need no model downloads, audio hardware or display.

## Credits

Built on [Moonshine](https://pypi.org/project/moonshine-voice/),
[faster-whisper](https://pypi.org/project/faster-whisper/) and
[SoundCard](https://pypi.org/project/soundcard/). Model files are downloaded from their
publishers and carry their own licenses; check them before redistributing or using
them commercially. Moonshine's terms are at <https://www.moonshine.ai/license>.
This project is not affiliated with any of them.

Intended for accessibility and personal use with audio you are already playing.

## License

MIT. See [LICENSE](LICENSE). It covers this repository's code only.
