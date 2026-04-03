import logging
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
import uvicorn

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
)

# Import routers and lifecycle manager from the new modules
from transcriber import lifespan
import twilio_handler
import stream_handler

app = FastAPI(
    title="Live Call Transcriber",
    lifespan=lifespan,
)

# Include the refactored routers
app.include_router(twilio_handler.router)
app.include_router(stream_handler.router)

@app.get("/", response_class=HTMLResponse)
async def root():
    """Health check / landing page."""
    return """
    <!DOCTYPE html>
    <html>
    <head><title>Live Transcriber</title></head>
    <body style="font-family: system-ui; padding: 2rem; background: #0a0a0a; color: #e0e0e0;">
        <h1>📞 Live Call Transcriber</h1>
        <p style="color: #888;">Server is running. Waiting for Twilio Media Stream on <code>/stream</code></p>
        <hr style="border-color: #333;">
        <h3>Setup:</h3>
        <ol>
            <li>Run <code>ngrok http 8000</code></li>
            <li>In Twilio console → Phone Number → Configure → set Webhook URL to <code>https://YOUR_NGROK_URL/voice</code></li>
            <li>Call your iPhone, add the Twilio number, and merge</li>
        </ol>
    </body>
    </html>
    """

if __name__ == "__main__":
    
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
