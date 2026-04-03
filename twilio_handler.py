import os
from fastapi import APIRouter, Request
from fastapi.responses import Response

router = APIRouter()

@router.api_route("/voice", methods=["GET", "POST"])
async def twiml(request: Request):
    """
    TwiML endpoint that tells Twilio to open a Media Stream.
    Configure your Twilio number's webhook to point here.
    """
    # Use PUBLIC_URL from the environment, otherwise default to the request host
    public_url = os.getenv("PUBLIC_URL")
    
    if public_url:
        # Strip protocol (http:// or https://) if present
        host = public_url.replace("https://", "").replace("http://", "").rstrip("/")
    else:
        # Fallback to the host in the request header
        host = request.headers.get("host", "localhost")

    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Say>This call is being transcribed.</Say>
    <Connect>
        <Stream url="wss://{host}/stream" />
    </Connect>
</Response>"""
    return Response(
        content=xml,
        media_type="application/xml",
    )

