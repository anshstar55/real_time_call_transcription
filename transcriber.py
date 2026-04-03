import asyncio
import logging
import os
import subprocess
from contextlib import asynccontextmanager
from difflib import SequenceMatcher
from typing import Optional
from faster_whisper import WhisperModel
from openai import AsyncOpenAI
import numpy as np

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI

load_dotenv()
log = logging.getLogger("live_transcript")

# Configuration
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "medium")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

WHATSAPP_PHONE_NUMBER_ID = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "")
WHATSAPP_ACCESS_TOKEN = os.getenv("WHATSAPP_ACCESS_TOKEN", "")
WHATSAPP_RECIPIENT = os.getenv("WHATSAPP_RECIPIENT", "")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
USE_OLLAMA = os.getenv("USE_OLLAMA", "false").lower() == "true"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

ENABLE_LIVE_TRANSCRIPT = os.getenv("ENABLE_LIVE_TRANSCRIPT", "true").lower() == "true"

SAMPLE_RATE_PCM = 16000
BYTES_PER_SAMPLE = 2
BYTES_PER_SECOND = SAMPLE_RATE_PCM * BYTES_PER_SAMPLE
BUFFER_SECONDS = 3
OVERLAP_SECONDS = 1
BUFFER_SIZE = BUFFER_SECONDS * BYTES_PER_SECOND
OVERLAP_SIZE = OVERLAP_SECONDS * BYTES_PER_SECOND

whisper_model = None
_ollama_process: Optional[subprocess.Popen] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load Whisper model and optionally start Ollama at startup."""
    global whisper_model, _ollama_process

    # 1. Load Whisper model
    log.info("Loading faster-whisper model '%s' (compute_type=%s)...",
             WHISPER_MODEL, WHISPER_COMPUTE_TYPE)
    
    whisper_model = WhisperModel(
        WHISPER_MODEL,
        device="auto",
        compute_type=WHISPER_COMPUTE_TYPE,
        cpu_threads=8,
    )
    log.info("Whisper model loaded and ready")

    # 2. Start Ollama (if enabled)
    if USE_OLLAMA:
        await _start_ollama()

    yield

    # Shutdown
    log.info("Shutting down...")
    if _ollama_process:
        log.info("Stopping Ollama server (PID %d)...", _ollama_process.pid)
        _ollama_process.terminate()
        try:
            _ollama_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _ollama_process.kill()
        _ollama_process = None
        log.info("Ollama server stopped")


async def _start_ollama():
    """Start Ollama server, pull model, and warm it up."""
    global _ollama_process

    already_running = False
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            resp = await client.get(f"{OLLAMA_URL}/api/tags")
            if resp.status_code == 200:
                already_running = True
                log.info("Ollama server already running at %s", OLLAMA_URL)
    except Exception:
        pass

    if not already_running:
        log.info("Starting Ollama server...")
        try:
            _ollama_process = subprocess.Popen(
                ["ollama", "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            log.info("   Ollama PID: %d", _ollama_process.pid)

            for i in range(30):
                await asyncio.sleep(0.5)
                try:
                    async with httpx.AsyncClient(timeout=2) as client:
                        resp = await client.get(f"{OLLAMA_URL}/api/tags")
                        if resp.status_code == 200:
                            log.info("Ollama server is ready")
                            break
                except Exception:
                    pass
            else:
                log.warning("Ollama server did not become ready in 15s")
                return
        except FileNotFoundError:
            log.error("'ollama' command not found - install from https://ollama.ai")
            return

    log.info("Ensuring Ollama model '%s' is available...", OLLAMA_MODEL)
    try:
        async with httpx.AsyncClient(timeout=300) as client:
            resp = await client.post(
                f"{OLLAMA_URL}/api/pull",
                json={"model": OLLAMA_MODEL, "stream": False},
            )
            if resp.status_code == 200:
                log.info("Model '%s' is ready", OLLAMA_MODEL)
            else:
                log.warning("Model pull returned status %d", resp.status_code)
    except Exception as e:
        log.error("Failed to pull Ollama model: %s", e)
        return

    log.info("Warming up Ollama model...")
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": "Say OK.",
                    "stream": False,
                },
            )
            if resp.status_code == 200:
                log.info("Ollama model warmed up and ready")
            else:
                log.warning("Warm-up returned status %d", resp.status_code)
    except Exception as e:
        log.warning("Ollama warm-up failed: %s", e)


class TranscriptDeduplicator:
    def __init__(self):
        self.last_text = ""

    def deduplicate(self, new_text: str) -> str:
        if not self.last_text or not new_text:
            self.last_text = new_text
            return new_text

        best = 0
        last_words = self.last_text.split()
        new_words = new_text.split()
        max_check = min(len(last_words), len(new_words))
        
        for length in range(1, max_check + 1):
            suffix = " ".join(last_words[-length:]).lower().strip()
            prefix = " ".join(new_words[:length]).lower().strip()
            if SequenceMatcher(None, suffix, prefix).ratio() > 0.8:
                best = length

        if best > 0:
            deduplicated = " ".join(new_words[best:])
        else:
            deduplicated = new_text

        self.last_text = new_text
        return deduplicated.strip()


SUMMARY_PROMPT = (
    "Summarize this phone call in 1-2 short sentences "
    "(max 150 characters). Focus on key outcome or decision.\n\n"
    "Transcript:\n{transcript}"
)

async def summarize_transcript(transcript: str) -> str:
    if not transcript.strip():
        return "No transcript available."

    prompt = SUMMARY_PROMPT.format(transcript=transcript)

    if USE_OLLAMA:
        return await _summarize_ollama(prompt)
    else:
        return await _summarize_openai(prompt)

async def _summarize_openai(prompt: str) -> str:
    try:
        
        client = AsyncOpenAI(api_key=OPENAI_API_KEY)
        response = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=60,
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        log.error("OpenAI summarization failed: %s", e)
        return f"Summary unavailable (error: {e})"

async def _summarize_ollama(prompt: str) -> str:
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": prompt,
                    "stream": False,
                },
            )
            resp.raise_for_status()
            return resp.json().get("response", "").strip()
    except Exception as e:
        log.error("Ollama summarization failed: %s", e)
        return f"Summary unavailable (error: {e})"


async def send_whatsapp_message(message: str):
    if not all([WHATSAPP_PHONE_NUMBER_ID, WHATSAPP_ACCESS_TOKEN, WHATSAPP_RECIPIENT]):
        log.warning("WhatsApp credentials not configured - skipping send")
        log.info("Message that would be sent:\n%s", message)
        return

    url = (
        f"https://graph.facebook.com/v22.0/"
        f"{WHATSAPP_PHONE_NUMBER_ID}/messages"
    )
    headers = {
        "Authorization": f"Bearer {WHATSAPP_ACCESS_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {
        "messaging_product": "whatsapp",
        "to": WHATSAPP_RECIPIENT,
        "type": "text",
        "text": {"body": message},
    }

    try:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            log.info("WhatsApp message sent successfully")
    except Exception as e:
        log.error("WhatsApp send failed: %s", e)


def _transcribe_sync(pcm_data: bytes) -> str:
    

    if whisper_model is None:
        log.error("Whisper model is not loaded yet.")
        return ""

    audio = np.frombuffer(pcm_data, dtype=np.int16).astype(np.float32) / 32768.0

    segments, info = whisper_model.transcribe(
        audio,
        beam_size=1,
        language=None,
        task="translate",
        vad_filter=True,
        vad_parameters=dict(
            min_silence_duration_ms=500,
        ),
    )

    text_parts = []
    for seg in segments:
        text_parts.append(seg.text.strip())

    return " ".join(text_parts)
