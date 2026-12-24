"""Records the two terminal sessions in the hero: first.txt, then restart.txt after a new process.

  python docs/assets/session.py      (from the repository root, with `pip install -e .`)

It uses a throwaway data folder, so it never reads or writes data/. Input is piped, so each typed
line is put back after its `you> ` prompt, as a terminal would echo it. The two start up lines of
the session are cut and marked with `...`.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

FIRST = ["You are Juno.", "My favorite color is green.", "I want to learn to sail.", "quit"]
RESTART = [
    "What's your name?",
    "What's my favorite color?",
    "What are my goals?",
    "I don't like green anymore. It's blue now.",
    "What used to be my favorite color?",
    "quit",
]


def session(lines: list[str], env: dict, remark: str) -> str:
    done = subprocess.run(
        [sys.executable, "-m", "companion.interfaces.cli", "run"],
        input="\n".join(lines) + "\n",
        env=env,
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    replies = done.stdout.split("you> ")[1:]
    out = [f"# {remark}", "$ companion run 2>/dev/null", "..."]
    for line, reply in zip(lines, replies):
        out.append(f"you> {line}")
        out += reply.rstrip().splitlines()
    return "\n".join(out) + "\n"


def main() -> None:
    with tempfile.TemporaryDirectory() as data:
        env = {
            **os.environ,
            "PYTHONIOENCODING": "utf-8",
            "COMPANION_MEMORY_DATABASE": str(Path(data) / "cognitive.db"),
            "COMPANION_LOGGING_FILE": str(Path(data) / "companion.log"),
        }
        for name, lines, remark in (
            ("first.txt", FIRST, "first run, no model installed"),
            ("restart.txt", RESTART, "a new process, same memory"),
        ):
            text = session(lines, env, remark)
            (HERE / name).write_text(text, encoding="utf-8")
            print(text)


if __name__ == "__main__":
    main()
