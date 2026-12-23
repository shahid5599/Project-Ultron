"""Low-latency local voice assistant loop with instant Linux desktop commands."""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import sounddevice as sd

from ultron.server import linux_desktop as ld

VOICE_MODEL = Path(__file__).resolve().parents[2] / "data" / "voices" / "en_US-ryan-medium.onnx"
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/") + "/api/chat"
MODEL_NAME = os.environ.get("OMNIROUTE_LOCAL_FALLBACK", "qwen2.5:1.5b")
NUM_CTX = int(os.environ.get("ULTRON_VOICE_CTX", "1024"))

SAMPLE_RATE = 16000
BLOCK_SIZE = 1600          # 0.1s per chunk
SILENCE_THRESHOLD = 0.015  # Raise to 0.025 if your room is noisy
SILENCE_CHUNKS = 5         # 0.5s of silence ends your turn
MAX_CHUNKS = 80            # 8s safety cap per utterance

SYSTEM_PROMPT = (
    "You are Ultron, a calm, sharp AI assistant on Linux Mint. "
    "Reply in one short sentence under 15 words. No markdown or emojis."
)

_whisper_model = None


def _get_whisper():
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel

        _whisper_model = WhisperModel(
            "tiny.en",
            device="cpu",
            compute_type="int8",
            num_workers=1,
            cpu_threads=os.cpu_count() or 4,
        )
    return _whisper_model


def speak(text: str) -> None:
    clean = text.strip()
    if not clean:
        return
    print(f"[Ultron]: {clean}")
    if not shutil.which("piper") or not VOICE_MODEL.exists():
        return
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        subprocess.run(
            [
                "piper",
                "--model", str(VOICE_MODEL),
                "--length_scale", "1.05",
                "--output_file", tmp.name,
            ],
            input=clean,
            text=True,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["aplay", "-q", tmp.name],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def try_instant_command(text: str) -> str | None:
    """Handle desktop actions directly without waiting for Ollama."""
    low = text.lower().strip(" .,!?")

    if any(p in low for p in ("list windows", "what windows", "open windows")):
        wins = [w["title"] for w in ld.list_windows() if w["title"] not in ("N/A", "Desktop")]
        if not wins:
            return "No active windows found."
        return "Open windows: " + ", ".join(wins[:4]) + "."

    match = re.search(r"(?:switch to|focus|open|go to)\s+([a-z0-9 ._-]+)$", low)
    if match:
        target = match.group(1).strip()
        if target in ("terminal", "bash"):
            wid = ld.app_window("shahid") or ld.app_window("terminal")
            if wid and ld.focus(wid):
                return "Terminal focused."
        wid = ld.app_window(target)
        if wid and ld.focus(wid):
            return f"Switched to {target}."
        return f"I could not find a window for {target}."

    if "screenshot" in low or "capture screen" in low:
        path = ld.capture_screen()
        return f"Screenshot saved to {path.name}."

    if "close window" in low or "close tab" in low:
        combo = "ctrl+w" if "tab" in low else "alt+F4"
        ld.press(combo)
        return "Done."

    return None


def ask_ollama(prompt: str, history: list[dict[str, str]]) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history[-4:], {"role": "user", "content": prompt}]
    payload = json.dumps({
        "model": MODEL_NAME,
        "messages": messages,
        "options": {
            "num_ctx": NUM_CTX,
            "num_predict": 28,
            "temperature": 0.3,
        },
        "keep_alive": "5m",
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["message"]["content"].strip()


def record_utterance() -> np.ndarray | None:
    audio_q: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, frames, time_info, status):
        audio_q.put(indata.copy())

    chunks: list[np.ndarray] = []
    speaking = False
    silence_count = 0

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=BLOCK_SIZE, callback=callback):
        while True:
            chunk = audio_q.get()
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            if not speaking:
                if rms > SILENCE_THRESHOLD:
                    speaking = True
                    chunks.append(chunk)
                    silence_count = 0
            else:
                chunks.append(chunk)
                if rms < SILENCE_THRESHOLD:
                    silence_count += 1
                else:
                    silence_count = 0
                if silence_count >= SILENCE_CHUNKS or len(chunks) >= MAX_CHUNKS:
                    break

    if len(chunks) < 4:
        return None
    return np.concatenate(chunks, axis=0).squeeze()


def transcribe(audio: np.ndarray) -> str:
    model = _get_whisper()
    segments, _ = model.transcribe(
        audio,
        beam_size=1,
        vad_filter=False,
        condition_on_previous_text=False,
        initial_prompt="Ultron.",
    )
    return " ".join(s.text.strip() for s in segments).strip()


def warmup() -> None:
    print("[Info] Warming up Whisper and Ollama...")
    _get_whisper()
    try:
        ask_ollama("Say ready.", [])
    except Exception as exc:
        print(f"[Warn] Ollama warmup skipped: {exc}")


def main() -> None:
    history: list[dict[str, str]] = []
    warmup()
    speak("Ultron is online and listening.")
    print(f"[Info] model={MODEL_NAME} ctx={NUM_CTX}. Press Ctrl+C to exit.")

    try:
        while True:
            audio = record_utterance()
            if audio is None:
                continue

            t0 = time.perf_counter()
            text = transcribe(audio)
            t1 = time.perf_counter()
            if not text:
                continue
            print(f"[You] ({t1 - t0:.2f}s STT): {text}")

            low = text.lower()
            if any(w in low for w in ("stop listening", "shut down", "goodbye")):
                speak("Shutting down.")
                break

            instant = try_instant_command(text)
            if instant is not None:
                print(f"[Timing] Instant action | Total: {time.perf_counter() - t0:.2f}s")
                speak(instant)
                continue

            t2 = time.perf_counter()
            reply = ask_ollama(text, history)
            t3 = time.perf_counter()
            print(f"[Timing] LLM: {t3 - t2:.2f}s | STT+LLM: {t3 - t0:.2f}s")

            history.append({"role": "user", "content": text})
            history.append({"role": "assistant", "content": reply})
            speak(reply)
    except KeyboardInterrupt:
        print("\n[Ultron] Stopped.")


if __name__ == "__main__":
    main()
