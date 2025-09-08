#!/usr/bin/env python3
"""
KittenTTS CLI: speak text or synthesize to a WAV file.

Usage examples:
  # Speak text passed as arguments
  ./kitten_tts_cli.py "Hello from KittenTTS!"

  # Pipe text from another command
  echo "This is piped text" | ./kitten_tts_cli.py

  # Read multiline text from stdin (end with Ctrl+D)
  ./kitten_tts_cli.py
  [type text, then Ctrl+D]

  # Save to a WAV file instead of speaking
  ./kitten_tts_cli.py -o output.wav "Save this to a file"

Requires:
  - Python 3.12 with kittentts installed
  - espeak-ng (macOS: brew install espeak-ng)
"""
import argparse
import sys
import shutil
import subprocess
import tempfile
from typing import Tuple
import numpy as np  # type: ignore

try:
    import kittentts  # type: ignore
    import soundfile as sf  # type: ignore
except Exception as e:  # pragma: no cover
    sys.stderr.write(
        "Error: Could not import required modules. Ensure Python 3.12 has kittentts installed,\n"
        "and that soundfile is available. On macOS, also install native deps (e.g., 'brew install espeak-ng').\n"
        f"Original import error: {e}\n"
    )
    sys.exit(1)


def read_text_from_args_or_stdin(args: argparse.Namespace) -> str:
    # Priority: positional args -> stdin
    if args.text:
        return " ".join(args.text)

    # No args; read from stdin
    if sys.stdin.isatty():
        # Interactive prompt when no piped input
        sys.stderr.write(
            "No text provided as arguments. Type your text, then press Ctrl+D to submit.\n"
        )
    data = sys.stdin.read()
    return data.strip()


def synthesize(text: str) -> Tuple["np.ndarray", int]:
    """Generate audio samples and sample rate using current KittenTTS API.

    Current kittentts.KittenTTS.generate returns a mono waveform at 22050 Hz.
    """
    tts = kittentts.KittenTTS()
    wav = tts.generate(text)
    sr = 22050  # default sample rate for KittenTTS outputs
    return wav, sr


def play_wav_macOS(wav_path: str) -> None:
    """Play WAV using afplay on macOS if available."""
    player = shutil.which("afplay")
    if player is None:
        sys.stderr.write(
            f"afplay not found. The audio was saved to {wav_path}. Please play it manually.\n"
        )
        return
    subprocess.run([player, wav_path], check=False)


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="kitten_tts_cli",
        description="KittenTTS CLI: speak text or synthesize to a WAV file.",
    )
    parser.add_argument(
        "text",
        nargs="*",
        help="Text to speak. If omitted, reads from stdin.",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="PATH",
        help="If provided, synthesize to this WAV file instead of speaking.",
    )

    args = parser.parse_args()
    text = read_text_from_args_or_stdin(args)

    if not text:
        sys.stderr.write("Error: No text provided.\n")
        return 2

    try:
        wav, sr = synthesize(text)
        if args.output:
            sf.write(args.output, wav, sr)
            print(f"Wrote speech to {args.output}")
        else:
            # Write to a temporary file and play
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                sf.write(tmp.name, wav, sr)
                temp_path = tmp.name
            play_wav_macOS(temp_path)
    except Exception as e:
        sys.stderr.write(
            "An error occurred while using KittenTTS.\n"
            "Ensure native dependencies are installed (e.g., 'brew install espeak-ng' on macOS).\n"
            f"Details: {e}\n"
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

