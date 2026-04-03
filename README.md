# Live Call Transcriber

Real-time phone call transcription and summarization using Twilio Media Streams, faster-whisper, and WhatsApp Cloud API. Made to process audio locally and protect the sensitive data

## Architecture

```
iPhone call -> Add Twilio number -> Merge call
    -> Twilio Media Stream (WebSocket)
    -> FastAPI /stream (via ngrok)
    -> FFmpeg (mu-law -> 16kHz PCM)
    -> Parallel chunk processing (3s sliding window)
    -> Sequence ID-based reordering buffer
    -> faster-whisper transcription
    -> Deduplication and sequential emission
    -> High-quality final transcription pass
    -> Summary generation (OpenAI / Ollama)
    -> WhatsApp message delivery
```

## Prerequisites

- Python 3.10+
- FFmpeg installed and in PATH (e.g., brew install ffmpeg)
- ngrok installed (e.g., brew install ngrok)
- Twilio account with a phone number
- WhatsApp Cloud API access (Meta Business)
- OpenAI API key OR Ollama running locally

## Quick Start

### 1. Install dependencies

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
configure the environment variables mention in configuration section
```

Key environment variables:
- `PUBLIC_URL`: Your ngrok HTTPS URL (e.g., `https://abc123.ngrok-free.app`). 
- `OPENAI_API_KEY`: Required if not using Ollama.
- `WHATSAPP_*`: Required for sending summaries to WhatsApp.

### 3. Start the server

```bash
python3 main.py
```

### 4. Start ngrok

```bash
ngrok http 8000
```

Ensure the ngrok URL matches your `PUBLIC_URL` in the `.env` file.

### 5. Configure Twilio Webhook

1. Go to Twilio Console -> Phone Numbers -> Manage -> Active numbers.
2. Select your number.
3. Under Voice & Fax -> A Call Comes In:
   - Select Webhook.
   - Set URL to: `https://YOUR_NGROK_URL/voice`
   - Set method to HTTP POST.

### 6. Usage Flow

1. Receive or make a phone call on your mobile device.
2. Press Add Call and dial your Twilio number.
3. Once the Twilio number answers, press Merge Calls.
4. The system will process audio in real-time.
5. When the call ends (hang up), a final high-quality transcription pass is performed.
6. A summary is generated and sent to your configured WhatsApp number.

## Configuration (.env)

| Variable | Description | Required |
|---|---|---|
| `PUBLIC_URL` | Your public server URL (ngrok) | Optional |
| `OPENAI_API_KEY` | OpenAI API key for summarization | Yes* |
| `WHATSAPP_PHONE_NUMBER_ID` | Meta WhatsApp Business phone number ID | For WhatsApp |
| `WHATSAPP_ACCESS_TOKEN` | Meta API access token | For WhatsApp |
| `WHATSAPP_RECIPIENT` | WhatsApp recipient number | For WhatsApp |
| `WHISPER_MODEL` | faster-whisper model size (default: medium) | No |
| `ENABLE_LIVE_TRANSCRIPT` | Set to false to disable intermediate messages | No |
| `USE_OLLAMA` | Set true to use Ollama instead of OpenAI | No |

*Not required if using Ollama for summarization.

## Troubleshooting

- No audio processed: Verify FFmpeg is installed and accessible in the system PATH.
- Slow transcription: If using a CPU, try a smaller whisper model (e.g., `tiny` or `base`) via the `WHISPER_MODEL` variable.
- Connection issues: Ensure `PUBLIC_URL` in `.env` exactly matches your active ngrok URL and includes the protocol (https://).
- WhatsApp errors: Check that your Meta App is live and the recipient number is verified in your Meta developer portal.
