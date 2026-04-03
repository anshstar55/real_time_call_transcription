import asyncio
import base64
import json
import logging
import time
from typing import Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from audio_processor import FFmpegConverter
from transcriber import (
    BUFFER_SIZE,
    BYTES_PER_SECOND,
    ENABLE_LIVE_TRANSCRIPT,
    OVERLAP_SIZE,
    TranscriptDeduplicator,
    _transcribe_sync,
    send_whatsapp_message,
    summarize_transcript,
)

log = logging.getLogger("live_transcript")

router = APIRouter()

class CallSession:
    """Holds all state for a single active call."""

    def __init__(self):
        self.ffmpeg = FFmpegConverter()
        self.dedup = TranscriptDeduplicator()
        self.pcm_buffer = bytearray()
        self.full_pcm_buffer = bytearray()  # NEW: For high-quality final transcript
        self.transcript_parts: list[str] = []
        self.stream_sid: str = ""
        self.call_sid: str = ""
        self.started_at: float = 0
        self.total_audio_bytes: int = 0  # NEW: Track total bytes for accurate duration
        self.chunk_id_counter: int = 0   # NEW: Sequence ID for reordering
        self.next_chunk_to_emit: int = 0 # NEW: Next expected ID to send
        self.results_buffer: dict[int, tuple[str, float]] = {} # NEW: Buffer for out-of-order results
        self._reorder_lock = asyncio.Lock() # NEW: Protect reordering logic
        self._transcription_tasks = set()   # NEW: Track all background transcription tasks
        self._whatsapp_queue = asyncio.Queue() # NEW: Sequential WhatsApp sending
        self._dispatcher_task: Optional[asyncio.Task] = None
        self._reader_task: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()
        self._pending_tasks = set()

    @property
    def full_transcript(self) -> str:
        return " ".join(self.transcript_parts)

    async def start(self):
        """Start FFmpeg, the background PCM reader, and the WhatsApp dispatcher."""
        self.started_at = time.time()
        self.ffmpeg.start()
        self._reader_task = asyncio.create_task(self._read_pcm_loop())
        # Launch sequential WhatsApp dispatcher
        if not self._dispatcher_task:
            self._dispatcher_task = asyncio.create_task(self._whatsapp_dispatcher())

    async def feed_audio(self, mulaw_bytes: bytes):
        """Feed raw μ-law bytes into FFmpeg."""
        await asyncio.get_event_loop().run_in_executor(
            None, self.ffmpeg.write, mulaw_bytes
        )

    async def _read_pcm_loop(self):
        """
        Continuously read PCM output from FFmpeg in a background thread,
        accumulate into buffer, and trigger transcription.
        """
        loop = asyncio.get_event_loop()
        CHUNK = 4000  # ~125 ms of 16 kHz s16le

        while self.ffmpeg.process and self.ffmpeg.process.poll() is None:
            pcm = await loop.run_in_executor(
                None, self.ffmpeg.read, CHUNK
            )
            if not pcm:
                await asyncio.sleep(0.01)
                continue

            async with self._lock:
                self.pcm_buffer.extend(pcm)
                self.full_pcm_buffer.extend(pcm)  # Accumulate for final pass
                self.total_audio_bytes += len(pcm)

                # When we have enough audio, transcribe
                if len(self.pcm_buffer) >= BUFFER_SIZE:
                    chunk = bytes(self.pcm_buffer[:BUFFER_SIZE])
                    # Calculate audio timestamp at the end of this chunk
                    audio_time = (self.total_audio_bytes - (len(self.pcm_buffer) - BUFFER_SIZE)) / BYTES_PER_SECOND

                    # Sliding window: keep last OVERLAP_SIZE bytes
                    self.pcm_buffer = self.pcm_buffer[BUFFER_SIZE - OVERLAP_SIZE:]
                    
                    if ENABLE_LIVE_TRANSCRIPT:
                        # Fire-and-forget transcription in executor
                        # Assign sequence ID and launch parallel task
                        chunk_id = self.chunk_id_counter
                        self.chunk_id_counter += 1
                        task = asyncio.create_task(self._transcribe_chunk(chunk, audio_time, chunk_id))
                        self._transcription_tasks.add(task)
                        task.add_done_callback(self._transcription_tasks.discard)

    async def _transcribe_chunk(self, pcm_data: bytes, audio_time: float, chunk_id: int):
        """Transcribe a PCM audio chunk using faster-whisper."""
        text = ""
        try:
            text = await asyncio.get_event_loop().run_in_executor(
                None, _transcribe_sync, pcm_data
            )
        except Exception as e:
            log.error("Transcription error for chunk %d: %s", chunk_id, e)

        # Store result and emit in order (even on failure, to unblock the sequence)
        async with self._reorder_lock:
            self.results_buffer[chunk_id] = (text or "", audio_time)
            await self._emit_buffered_results()

    async def _emit_buffered_results(self):
        """Process and send all ready chunks from the buffer in strictly increasing ID order."""
        while self.next_chunk_to_emit in self.results_buffer:
            text, audio_time = self.results_buffer.pop(self.next_chunk_to_emit)
            self.next_chunk_to_emit += 1

            if text.strip():
                cleaned = self.dedup.deduplicate(text)
                if cleaned:
                    self.transcript_parts.append(cleaned)
                    log.info("[%5.1fs] %s", audio_time, cleaned)
                    print(f"[LIVE TRANSCRIPT {audio_time:.1f}s]: {cleaned}")
                    # Queue message for sequential sending
                    self._whatsapp_queue.put_nowait(f"📝 [{audio_time:5.1f}s] {cleaned}")

    async def _whatsapp_dispatcher(self):
        """Background worker that sends WhatsApp messages sequentially to guarantee order."""
        log.info("WhatsApp dispatcher started")
        try:
            while True:
                msg = await self._whatsapp_queue.get()
                if msg is None:
                    log.info("WhatsApp dispatcher stopping...")
                    break
                try:
                    await send_whatsapp_message(msg)
                except Exception as e:
                    log.error("Failed to send WhatsApp message: %s", e)
                finally:
                    self._whatsapp_queue.task_done()
        except asyncio.CancelledError:
            log.info("WhatsApp dispatcher cancelled")

    async def stop(self):
        """Stop the session, process remaining buffer, summarize, send."""
        # Cancel the reader task
        if self._reader_task:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass

        # Transcribe any remaining buffer
        async with self._lock:
            if len(self.pcm_buffer) > BYTES_PER_SECOND // 2:  # at least 0.5s
                remaining = bytes(self.pcm_buffer)
                remaining_time = self.total_audio_bytes / BYTES_PER_SECOND
                self.pcm_buffer.clear()
                
                if ENABLE_LIVE_TRANSCRIPT:
                    chunk_id = self.chunk_id_counter
                    self.chunk_id_counter += 1
                    await self._transcribe_chunk(remaining, remaining_time, chunk_id)

        # Stop FFmpeg
        await asyncio.get_event_loop().run_in_executor(
            None, self.ffmpeg.stop
        )

        # Start final transcription immediately in parallel
        final_transcript_task = None
        async with self._lock:
            if self.full_pcm_buffer:
                full_audio = bytes(self.full_pcm_buffer)
                self.full_pcm_buffer.clear()
                log.info("Performing final high-quality transcription pass in parallel...")
                final_transcript_task = asyncio.get_event_loop().run_in_executor(
                    None, _transcribe_sync, full_audio
                )

        # Wait for all background transcription tasks to complete
        pending_tasks = list(self._transcription_tasks)
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)

        # Signal WhatsApp dispatcher to stop and wait for it to drain
        if self._dispatcher_task:
            await self._whatsapp_queue.put(None)
            await self._dispatcher_task
            self._dispatcher_task = None

        duration = self.total_audio_bytes / BYTES_PER_SECOND
        
        # Real-time transcript from chunks (deduplicated)
        chunk_transcript = self.full_transcript

        log.info("-" * 60)
        log.info("Call ended (duration: %.1fs)", duration)
        log.info("Real-time transcript (chunks):\n%s", chunk_transcript or "(empty)")

        # Await the final high-quality transcript task
        final_transcript = ""
        if final_transcript_task:
            try:
                final_transcript = await final_transcript_task
            except Exception as e:
                log.error("Final transcription error: %s", e)

        log.info("Final high-quality transcript:\n%s", final_transcript or "(empty)")
        log.info("-" * 60)

        # Generate summary from the final transcript
        # Fallback to chunk transcript if final transcription failed/produced empty result
        transcript_for_summary = final_transcript or chunk_transcript

        if transcript_for_summary.strip():
            log.info("Generating summary from final transcript...")
            summary = await summarize_transcript(transcript_for_summary)
            log.info("Summary: %s", summary)
            print(f"\n" + "="*50)
            print(f"[FINAL WHATSAPP SUMMARY]:\n{summary}")
            print("="*50 + "\n")

            # Send via WhatsApp with the high-quality final transcript
            whatsapp_msg = (
                f"📞 *Call Summary*\n"
                f"Duration: {duration:.0f}s\n\n"
                f"{summary}\n\n"
                f"─── Final Transcript ───\n"
                f"{transcript_for_summary[:1000]}"
            )
            await send_whatsapp_message(whatsapp_msg)
        else:
            log.info("No transcript captured — skipping summary")


@router.websocket("/stream")
async def websocket_endpoint(ws: WebSocket):
    """
    Handles the Twilio Media Stream WebSocket connection.
    
    Twilio sends JSON messages with these event types:
      - "connected":  WebSocket connected
      - "start":      Stream metadata (codec, track, etc.)
      - "media":      Base64-encoded audio chunks (~20ms each)
      - "stop":       Stream ended (call ended / disconnected)
    """
    await ws.accept()
    session = CallSession()
    log.info("WebSocket connected - waiting for Twilio stream...")

    try:
        while True:
            # Receive message from Twilio
            raw = await ws.receive_text()
            msg = json.loads(raw)
            event = msg.get("event", "")

            # ── CONNECTED ──
            if event == "connected":
                log.info("Twilio connected (protocol: %s)",
                         msg.get("protocol", "unknown"))

            # ── START ──
            elif event == "start":
                start_data = msg.get("start", {})
                session.stream_sid = msg.get("streamSid", "")
                session.call_sid = start_data.get("callSid", "")
                media_format = start_data.get("mediaFormat", {})

                log.info("Stream started")
                log.info("   Stream SID : %s", session.stream_sid)
                log.info("   Call SID   : %s", session.call_sid)
                log.info("   Codec      : %s", media_format.get("encoding", "?"))
                log.info("   Sample Rate: %s", media_format.get("sampleRate", "?"))
                log.info("   Channels   : %s", media_format.get("channels", "?"))

                await session.start()

            # ── MEDIA ──
            elif event == "media":
                payload = msg.get("media", {}).get("payload", "")
                if payload:
                    # Decode base64 μ-law audio
                    mulaw_bytes = base64.b64decode(payload)
                    await session.feed_audio(mulaw_bytes)

            # ── STOP ──
            elif event == "stop":
                log.info("Stream stop event received")
                await session.stop()
                break

    except WebSocketDisconnect:
        log.info("WebSocket disconnected")
        await session.stop()
    except Exception as e:
        log.error("WebSocket error: %s", e, exc_info=True)
        await session.stop()
    finally:
        log.info("Session cleanup complete")
