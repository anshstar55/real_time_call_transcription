import logging
import subprocess
from typing import Optional

log = logging.getLogger("live_transcript")

class FFmpegConverter:
    """
    Runs FFmpeg as a persistent subprocess that converts
    μ-law 8 kHz mono → s16le 16 kHz mono in real-time.
    """
    def __init__(self):
        self.process: Optional[subprocess.Popen] = None

    def start(self):
        self.process = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel", "error",
                "-f", "mulaw",        # input: μ-law
                "-ar", "8000",        # input sample rate
                "-ac", "1",           # mono
                "-i", "pipe:0",       # read from stdin
                "-ar", "16000",       # output sample rate
                "-ac", "1",           # mono output
                "-f", "s16le",        # output: raw signed 16-bit LE PCM
                "pipe:1",             # write to stdout
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        log.info("FFmpeg converter started (PID %d)", self.process.pid)

    def write(self, mulaw_bytes: bytes):
        """Write μ-law audio bytes to FFmpeg stdin."""
        if self.process and self.process.stdin:
            try:
                self.process.stdin.write(mulaw_bytes)
                self.process.stdin.flush()
            except BrokenPipeError:
                log.warning("FFmpeg stdin pipe broken")

    def read(self, num_bytes: int) -> bytes:
        """Read PCM audio bytes from FFmpeg stdout."""
        if self.process and self.process.stdout:
            return self.process.stdout.read(num_bytes)
        return b""

    def stop(self):
        if self.process:
            pid = self.process.pid
            try:
                if self.process.stdin:
                    self.process.stdin.close()
                self.process.terminate()
                self.process.wait(timeout=5)
            except Exception as e:
                log.warning("FFmpeg cleanup error: %s", e)
                self.process.kill()
            finally:
                self.process = None
                log.info("FFmpeg converter stopped (PID %d)", pid)
