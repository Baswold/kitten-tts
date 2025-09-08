#!/opt/homebrew/bin/python3.12
"""
Local-only Flask backend for KittenTTS web UI.

Endpoints:
- GET /health -> "OK"
- GET /api/voices -> JSON list of available voices from KittenTTS
- GET /api/config -> JSON of {voice, action, save_path}
- POST /api/config -> Update same keys and persist to ~/.kitten_config.json
- POST /api/synthesize -> JSON {text, voice, action, save_path}
    - action == "speak" -> return audio/wav bytes for browser playback
    - action == "save"  -> write WAV to save_path and return JSON {saved: true, path}

Notes:
- Binds to 127.0.0.1:8765 by default (local-only)
- Instantiates KittenTTS() once and reuses
- Uses soundfile to encode WAV in-memory
"""

from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Tuple

from flask import Flask, jsonify, request, Response

# Third-party deps
import numpy as np  # type: ignore
import soundfile as sf  # type: ignore

try:
    from kittentts import KittenTTS  # type: ignore
except Exception as e:  # pragma: no cover
    # Defer import error to runtime endpoints for clearer JSON error reporting
    KittenTTS = None  # type: ignore


CONFIG_PATH = os.path.expanduser("~/.kitten_config.json")
DEFAULT_CONFIG = {
    "voice": "default",
    "action": "speak",  # one of ["speak", "save"]
    "save_path": os.path.expanduser("~/Desktop/kitten_output.wav"),
}

_TTS_INSTANCE = None  # lazy singleton


def get_tts():
    global _TTS_INSTANCE
    if _TTS_INSTANCE is None:
        if KittenTTS is None:
            raise RuntimeError(
                "kittentts is not installed or failed to import. Please install kittentts."
            )
        _TTS_INSTANCE = KittenTTS()
    return _TTS_INSTANCE


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)


def load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if not isinstance(data, dict):
                    return DEFAULT_CONFIG.copy()
                # merge with defaults
                merged = DEFAULT_CONFIG.copy()
                merged.update({k: v for k, v in data.items() if k in DEFAULT_CONFIG})
                return merged
        return DEFAULT_CONFIG.copy()
    except Exception:
        # On any error, return defaults (robust behavior)
        return DEFAULT_CONFIG.copy()


def save_config(updates: Dict[str, Any]) -> Dict[str, Any]:
    cfg = load_config()
    for key in ("voice", "action", "save_path"):
        if key in updates and updates[key] is not None:
            cfg[key] = updates[key]
    ensure_parent_dir(CONFIG_PATH)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return cfg


def list_voices_safe(tts) -> Any:
    try:
        if hasattr(tts, "list_voices") and callable(tts.list_voices):
            return tts.list_voices()
        if hasattr(tts, "voices"):
            return getattr(tts, "voices")
        return []
    except Exception:
        return []


def synthesize_to_array(tts, text: str, voice: str | None = None) -> Tuple[np.ndarray, int]:
    """
    Attempt to synthesize speech and return (audio_float32_mono, sample_rate).
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")

    # Attempt a few common method signatures conservatively
    # Preferred: returns (audio, sr)
    if hasattr(tts, "synthesize"):
        try:
            out = tts.synthesize(text=text, voice=voice)
            if isinstance(out, tuple) and len(out) == 2:
                audio, sr = out
            else:
                # If single value, assume audio only and try to infer sr
                audio = out
                sr = getattr(tts, "sample_rate", 22050)
        except TypeError:
            # Maybe positional
            out = tts.synthesize(text, voice)
            if isinstance(out, tuple) and len(out) == 2:
                audio, sr = out
            else:
                audio = out
                sr = getattr(tts, "sample_rate", 22050)
    elif hasattr(tts, "tts"):
        out = tts.tts(text=text, voice=voice)
        if isinstance(out, tuple) and len(out) == 2:
            audio, sr = out
        else:
            audio = out
            sr = getattr(tts, "sample_rate", 22050)
    else:
        raise AttributeError("KittenTTS instance has no synthesize/tts method")

    # Convert to numpy float32 mono array
    audio_np = np.asarray(audio)
    if audio_np.ndim == 2 and audio_np.shape[1] > 1:
        # downmix to mono
        audio_np = audio_np.mean(axis=1)
    audio_np = audio_np.astype(np.float32, copy=False)

    if not isinstance(sr, int):
        try:
            sr = int(sr)
        except Exception:
            sr = 22050

    return audio_np, sr


def create_app() -> Flask:
    app = Flask(__name__)

    @app.errorhandler(Exception)
    def handle_exception(e):  # type: ignore
        code = 500
        if hasattr(e, "code"):
            try:
                code = int(getattr(e, "code"))
            except Exception:
                code = 500
        return jsonify({"error": str(e)}), code

    @app.get("/health")
    def health():
        return Response("OK", mimetype="text/plain")

    @app.get("/api/voices")
    def api_voices():
        tts = get_tts()
        voices = list_voices_safe(tts)
        return jsonify({"voices": voices})

    @app.get("/api/config")
    def api_config_get():
        cfg = load_config()
        return jsonify(cfg)

    @app.post("/api/config")
    def api_config_post():
        payload = request.get_json(silent=True) or {}
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON body"}), 400
        cfg = save_config(payload)
        return jsonify(cfg)

    @app.post("/api/synthesize")
    def api_synthesize():
        payload = request.get_json(silent=True) or {}
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON body"}), 400

        text = payload.get("text")
        voice = payload.get("voice")
        action = payload.get("action") or load_config().get("action")
        save_path = payload.get("save_path") or load_config().get("save_path")

        if not text or not isinstance(text, str) or not text.strip():
            return jsonify({"error": "Field 'text' is required and must be non-empty"}), 400

        if action not in ("speak", "save"):
            return jsonify({"error": "Field 'action' must be either 'speak' or 'save'"}), 400

        tts = get_tts()
        audio_np, sr = synthesize_to_array(tts, text=text, voice=voice)

        if action == "speak":
            buf = io.BytesIO()
            sf.write(buf, audio_np, sr, format="WAV")
            buf.seek(0)
            headers = {
                "Content-Type": "audio/wav",
                "Content-Disposition": "inline; filename=output.wav",
                "Cache-Control": "no-store",
            }
            return Response(buf.getvalue(), headers=headers)

        # action == "save"
        path = os.path.expanduser(str(save_path))
        ensure_parent_dir(path)
        sf.write(path, audio_np, sr, format="WAV")
        return jsonify({"saved": True, "path": path})

    return app


if __name__ == "__main__":
    app = create_app()
    # Bind explicitly to localhost only
    app.run(host="127.0.0.1", port=8765, debug=False)

