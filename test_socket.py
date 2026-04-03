import asyncio
import base64
import json
import subprocess
import time

import websockets

AUDIO_FILE = "sample.wav"
WS_URL = "ws://localhost:8000/stream"


def get_mulaw_from_mp3(file_path: str) -> bytes:
    """Convert MP3 to raw 8kHz mono mu-law using FFmpeg."""
    print(f"Converting {file_path} to 8kHz mu-law...")
    process = subprocess.Popen(
        [
            "ffmpeg",
            "-i", file_path,
            "-f", "mulaw",
            "-ar", "8000",
            "-ac", "1",
            "pipe:1"
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL
    )
    mulaw_data, _ = process.communicate()
    print(f"Extracted {len(mulaw_data)} bytes of mu-law audio.")
    return mulaw_data

async def test_websocket():
    try:
        mulaw_data = get_mulaw_from_mp3(AUDIO_FILE)
    except FileNotFoundError:
        print("FFmpeg not found. Please make sure ffmpeg is installed.")
        return
    except Exception as e:
        print(f"Error getting audio: {e}")
        return

    if not mulaw_data:
        print("No audio data extracted. Does the file exist?")
        return

    print(f"Connecting to {WS_URL}...")
    try:
        async with websockets.connect(WS_URL) as ws:
            print("Connected!")
            
            # Send connected event
            await ws.send(json.dumps({
                "event": "connected",
                "protocol": "Call"
            }))
            
            # Send start event
            await ws.send(json.dumps({
                "event": "start",
                "streamSid": "test_stream_id_123",
                "start": {
                    "callSid": "test_call_sid_456",
                    "mediaFormat": {
                        "encoding": "mulaw",
                        "sampleRate": 8000,
                        "channels": 1
                    }
                }
            }))
            print("Sent 'start' event.")

            # Chunk size: 20ms of 8kHz 8-bit audio = 160 bytes
            chunk_size = 160
            delay = 0.02 # 20 ms
            
            total_chunks = len(mulaw_data) // chunk_size + (1 if len(mulaw_data) % chunk_size else 0)
            
            print(f"Streaming audio in {total_chunks} chunks (approx {total_chunks * delay:.2f} seconds)...")
            start_time = time.time()
            
            for i in range(0, len(mulaw_data), chunk_size):
                chunk = mulaw_data[i:i+chunk_size]
                b64_chunk = base64.b64encode(chunk).decode('ascii')
                
                await ws.send(json.dumps({
                    "event": "media",
                    "media": {
                        "payload": b64_chunk
                    }
                }))
                
                # To see progress 
                if i % (chunk_size * 50) == 0:  # every 1s
                    print(f"   Streaming... {i}/{len(mulaw_data)} bytes sent")
                    
                await asyncio.sleep(delay)
                
            elapsed = time.time() - start_time
            print(f"Finished streaming in {elapsed:.2f}s.")
            
            # Send stop event
            await ws.send(json.dumps({
                "event": "stop"
            }))
            print("Sent 'stop' event.")
            
            # Allow server briefly to process before closing
            await asyncio.sleep(1)
            print("Closing connection.")

    except ConnectionRefusedError:
        print(f"Connection refused. Is the server running on {WS_URL}?")
    except websockets.exceptions.ConnectionClosed as e:
        print(f"Connection closed abruptly: {e}")
    except Exception as e:
        print(f"Error during WebSocket communication: {e}")

if __name__ == "__main__":
    asyncio.run(test_websocket())
