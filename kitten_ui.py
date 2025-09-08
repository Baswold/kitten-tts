#!/opt/homebrew/bin/python3.12
# -*- coding: utf-8 -*-
"""
KittenTTS interactive terminal UI (kitten)

Features:
- Select installed KittenTTS voice
- Choose action: Speak now (play via afplay) or Save to WAV
- Multiline text input; finish with Ctrl+D
- Remembers last-used voice/action/save path in ~/.kitten_config.json

Usage:
- Run: kitten
- When saving, default path is ~/Downloads/kitten.wav (customizable)
"""

import sys
import os
import json
import tempfile
import subprocess
import shutil
from pathlib import Path

SAMPLE_RATE = 22050
CONFIG_PATH = Path(os.path.expanduser("~/.kitten_config.json"))
DEFAULTS = {
    "voice": "expr-voice-2-m",
    "action": "speak",
    "save_path": str(Path(os.path.expanduser("~/Downloads/kitten.wav")))
}

def load_config():
    try:
        if CONFIG_PATH.exists():
            data = json.loads(CONFIG_PATH.read_text())
            if isinstance(data, dict):
                merged = DEFAULTS.copy()
                merged.update({k: v for k, v in data.items() if k in DEFAULTS})
                # Normalize path
                merged["save_path"] = os.path.expanduser(merged["save_path"])
                return merged
    except Exception:
        pass
    return DEFAULTS.copy()

def save_config(cfg):
    try:
        to_save = {
            "voice": cfg.get("voice", DEFAULTS["voice"]),
            "action": cfg.get("action", DEFAULTS["action"]),
            "save_path": cfg.get("save_path", DEFAULTS["save_path"]),
        }
        CONFIG_PATH.write_text(json.dumps(to_save, indent=2))
    except Exception as e:
        print(f"Warning: could not save config: {e}", file=sys.stderr)

def prompt_menu(heading, options, default_index=None):
    print(heading)
    for i, opt in enumerate(options, 1):
        print(f"  {i}) {opt}")
    if default_index is not None:
        print(f"Press Enter to accept default [{default_index + 1}]")
    while True:
        try:
            resp = input("> ").strip()
        except EOFError:
            resp = ""
        if resp == "":
            if default_index is not None:
                return default_index
            print("Please enter a number.")
            continue
        if not resp.isdigit():
            print("Please enter a number.")
            continue
        idx = int(resp) - 1
        if 0 <= idx < len(options):
            return idx
        print("Invalid selection; try again.")

def prompt_input(prompt, default=None):
    if default:
        print(f"{prompt} [default: {default}]")
    else:
        print(prompt)
    try:
        resp = input("> ").strip()
    except EOFError:
        resp = ""
    if resp == "" and default is not None:
        return default
    return resp

def read_multiline_text():
    print()
    print("Enter or paste text to synthesize. Finish with Ctrl+D (EOF).")
    print()
    try:
        data = sys.stdin.read()
    except KeyboardInterrupt:
        return ""
    return (data or "").strip()

def ensure_parent_dir(path_str):
    p = Path(os.path.expanduser(path_str)).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)

def play_with_afplay(wav_path):
    af = shutil.which("afplay")
    if not af:
        print("Playback unavailable: 'afplay' not found. Try 'Save to WAV' instead.", file=sys.stderr)
        return 127
    try:
        res = subprocess.run([af, str(wav_path)], check=True)
        return res.returncode or 0
    except subprocess.CalledProcessError as e:
        print(f"afplay failed with exit code {e.returncode}", file=sys.stderr)
        return e.returncode

def main():
    try:
        import numpy as np
        import soundfile as sf
    except Exception as e:
        print(f"Missing dependencies: {e}. Install with: /opt/homebrew/bin/python3.12 -m pip install soundfile numpy", file=sys.stderr)
        sys.exit(1)

    try:
        import kittentts
    except Exception as e:
        print("Failed to import kittentts. Ensure Python 3.12 and install with:", file=sys.stderr)
        print("/opt/homebrew/bin/python3.12 -m pip install kittentts", file=sys.stderr)
        sys.exit(1)

    cfg = load_config()

    # Initialize TTS
    try:
        model = kittentts.KittenTTS()
    except Exception as e:
        print(f"Error initializing KittenTTS: {e}", file=sys.stderr)
        sys.exit(2)

    # Voices
    try:
        voices = list(getattr(model, "available_voices", [])) or []
    except Exception:
        voices = []
    if not voices:
        voices = [DEFAULTS["voice"]]
    try:
        default_voice_idx = voices.index(cfg.get("voice", DEFAULTS["voice"]))
    except ValueError:
        default_voice_idx = 0

    print("Select a voice:")
    v_idx = prompt_menu("Available voices:", voices, default_index=default_voice_idx)
    voice = voices[v_idx]

    # Action
    actions = ["Speak now", "Save to WAV"]
    default_action_idx = 0 if cfg.get("action", "speak") == "speak" else 1
    print()
    print("Choose an action:")
    a_idx = prompt_menu("Actions:", actions, default_index=default_action_idx)
    action = "speak" if a_idx == 0 else "save"

    # Text
    text = read_multiline_text()
    if not text:
        print("No text provided. Exiting.")
        sys.exit(3)

    # Synthesize
    try:
        audio = model.generate(text, voice=voice, speed=1.0)
        # Ensure 1D float32
        if hasattr(audio, "ndim") and audio.ndim == 2:
            audio = audio.mean(axis=1)
        audio = np.asarray(audio, dtype="float32").reshape(-1)
    except Exception as e:
        print(f"Synthesis failed: {e}", file=sys.stderr)
        sys.exit(4)

    if action == "speak":
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            sf.write(tmp_path, audio, SAMPLE_RATE)
        except Exception as e:
            print(f"Failed to write temporary WAV: {e}", file=sys.stderr)
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
            sys.exit(5)
        try:
            rc = play_with_afplay(tmp_path)
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
        if rc != 0:
            sys.exit(rc)
        print("Playback complete.")
        cfg["action"] = "speak"
    else:
        default_path = cfg.get("save_path", DEFAULTS["save_path"])
        path = prompt_input("Enter path to save WAV", default=default_path)
        try:
            ensure_parent_dir(path)
            import soundfile as sf
            sf.write(os.path.expanduser(path), audio, SAMPLE_RATE)
        except Exception as e:
            print(f"Failed to save WAV: {e}", file=sys.stderr)
            sys.exit(6)
        print(f"Saved: {os.path.expanduser(path)}")
        cfg["action"] = "save"
        cfg["save_path"] = path

    # Persist config
    cfg["voice"] = voice
    save_config(cfg)
    sys.exit(0)

if __name__ == "__main__":
    main()

