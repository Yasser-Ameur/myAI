<div align="center">

<img src="docs/assets/mark.svg" width="112" alt="The myAI mark: a white speech bubble with a green bookmark on a plum tile">

<h1 align="center">myAI</h1>

**A local companion that remembers what you tell it.**<br>
Facts go into a SQLite file on your machine, and a changed fact keeps its old value.

[![Release](https://img.shields.io/github/v/release/Yasser-Ameur/myAI?label=release&style=flat-square&color=6b3a72)](https://github.com/Yasser-Ameur/myAI/releases)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-6b3a72?style=flat-square)](pyproject.toml)
[![License MIT](https://img.shields.io/github/license/Yasser-Ameur/myAI?style=flat-square&color=555555)](LICENSE)

[Features](#features) · [Try it](#try-it) · [How it works](#how-it-works) · [Models](#models) · [Status](#status)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.webp 1x, docs/assets/hero-dark@2x.webp 2x">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-light.webp 1x, docs/assets/hero-light@2x.webp 2x">
  <img alt="Two terminal sessions: the first tells the companion its name, a favorite color and a goal, and the second, a new process, recalls all three and the color it replaced" src="docs/assets/hero-dark.webp" width="960">
</picture>

<sub>A real run with no model installed. The "mock mode" line is the stand in for a language model; the other answers come from the stored facts.</sub>

</div>

## Features

| You get | What it does |
|---|---|
| **Memory across restarts** | Clear statements such as your preferences and goals are written to SQLite on the turn you say them, before any model runs. |
| **History, not overwrite** | Say a fact changed and the old value is closed, not erased. Ask what it used to be. |
| **Reasons for what it knows** | Ask "how do you know my favorite color?" for the newest facts and their dates. `companion why <fact-id>` shows the sentence a fact came from. |
| **A name you give it** | Say "You are Juno" once. A later "I think your name might be Bob" does not replace it. |
| **Exact answers without a model** | Sums, the date, your goals, your favorites, name and projects, and its own abilities are answered by built in skills. |
| **Your data in your hands** | Memory is kept unencrypted in `data/cognitive.db`, and `data/companion.log` records facts too. JSON export covers facts and memories, not chat turns or personality. |
| **Swappable models** | The language model and the other model slots are chosen in [`config/companion.yaml`](config/companion.yaml). |

## Try it

You need git and Python 3.11 or newer. No model download is needed.

**1. Install it**

```bash
git clone https://github.com/Yasser-Ameur/myAI
cd myAI
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

On Linux the command may be `python3`. On Windows use `py`, and activate with `.venv\Scripts\activate` (PowerShell) or `source .venv/Scripts/activate` (Git Bash). If PowerShell refuses the script, first run `Set-ExecutionPolicy -Scope Process RemoteSigned`.

**2. Tell it something**

```bash
companion run 2>/dev/null
```

Type `You are Juno.` and `My favorite color is green.`, then `quit`. Logs go to stderr, which `2>/dev/null` hides; in PowerShell write `2>$null`.

**3. Start it again and ask**

```bash
companion run 2>/dev/null
```

Type `What's your name?` and `What's my favorite color?`. Run these from the repository folder, where the config is.

<details>
<summary><b>Commands</b></summary>

<br>

| Command | What it does |
|---|---|
| `companion doctor` | Reports the config, hardware, model slots (marked `FALLBACK` when not real), storage and skills. |
| `companion api` | Serves `/health`, `/metrics`, `/runtime` and `POST /chat` on `127.0.0.1:8377`. There is no login. |
| `companion graph facts` | Lists current facts with ids and dates. Replaced ones are hidden. |
| `companion why <id>` | Shows a fact and the sentence it came from. |
| `companion memory list` | Lists memories. `lock` and `correct` change one. `forget` only marks it: the text stays. |
| `companion identity history` | Lists every name it has had. |
| `companion skills list` | Lists the skills, and why any is unavailable. |
| `companion data export ./backup` | Writes facts, memories and more as JSON. Chat turns and personality are left out. |
| `companion benchmark` | Times the language model slots and labels stand ins `SIMULATED`. |

`companion --help` lists the rest.

</details>

## How it works

```mermaid
flowchart TB
    you["You<br/>terminal or HTTP"] --> save["Save clear statements"]
    save --> graph[("SQLite<br/>facts with dates and evidence")]
    save --> skill{"Can a skill<br/>answer it?"}
    skill -->|yes| reply["Reply"]
    skill -->|no| model["Retrieve memories,<br/>ask the model"]
    graph --> skill
    model --> reply
```

Skill routing matches patterns, so an unusual phrasing goes to the model instead. A skill gets only the permissions that the config grants it ([writing a skill](docs/skills.md)).

Model extraction uses a second, smaller model (`companion models install qwen3-0.6b`, 429 MB). It keeps only what it can trace to your own words ([memory](docs/memory.md)).

## Models

Without extras, every model slot runs a deterministic stand in: replies are fixed text and memory search is not semantic. The adapters below are real code, each with its own install.

| Slot | Adapter | Needs |
|---|---|---|
| Language | llama.cpp | `pip install -e ".[llm]"`, which builds from source and needs a C++ compiler, and `companion models install qwen3-1.7b` (1.28 GB) |
| Language | OpenAI compatible server | A server you run, set in the config. Remote hosts are refused unless you allow them. |
| Embeddings | ONNX, bge small | `.[embeddings]`, `pip install tokenizers` and the `bge-small-en` model |
| Speech to text | faster-whisper | `.[stt]` and a Whisper model |
| Text to speech | Kokoro or Piper | `.[tts]` and a voice model. The installer has no Piper voice. |
| Voice detection | Silero | `.[vad]` and the `silero-vad` model |
| Face | MediaPipe | `.[vision]`, the `face-landmarker` model and a camera |

Spoken input also needs a microphone and the `sounddevice` package, which the voice extras do not list. There is no drawn avatar, only a console driver for the expression state.

With real weights on an Intel i7-1185G7, CPU only, a model turn took 4.2 to 5.3 s ([measurements](docs/final-report.md#performance)). Offline setup and swapping are in [models](docs/models.md) and [replacing models](docs/replacing-models.md).

## Status

| Tested | Not tested yet |
|---|---|
| Unit, integration and simulation tests: 145 pass, 1 fails, 2 are skipped (Windows 11, Python 3.14, CUDA GPU) | Voice, camera and avatar on real hardware |
| Text chat with real weights across restarts, per the [status report](docs/final-report.md) | French or mixed language extraction, which is English only today |
| The fallback run shown above | Personality behaviour over many conversations |

Run the tests with `pip install -e ".[dev]"` then `python -m pytest`. The skipped tests restart with a real model and need `COMPANION_E2E=1`. The failing one is a hardware profile test that does not expect a CUDA GPU. There is no CI.

Known rough edges: `companion memory forget` only marks a memory. Its text stays in the database and in exports, the matching fact still answers, and semantic search can still return it. `companion personality inspect` fails on every run.

More: [architecture](docs/architecture.md), [system map](docs/system-map.md), [identity](docs/identity.md), [personality](docs/personality.md), [tools](docs/tools.md), [hardware profiles](docs/hardware.md).

## License

[MIT](LICENSE)
