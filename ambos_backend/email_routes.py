"""Email sending APIs using Resend integration."""

import os

from fastapi import APIRouter, HTTPException
import httpx

# Create router
router = APIRouter(prefix="/api/v1/email", tags=["email"])

RESEND_ENDPOINT = "https://api.resend.com/emails"


@router.post("/send")
async def send_email(receiver: str, subject: str, html_content: str):
    """Send an email using Resend."""
    api_key = os.environ.get("RESEND_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="RESEND_API_KEY is not configured",
        )

    payload = {
        "from": os.environ.get("RESEND_FROM", "AMOS <onboarding@resend.dev>"),
        "to": receiver,
        "subject": subject,
        "html": html_content if html_content else "<p>This is a placeholder email body</p>"
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
    }

    async with httpx.AsyncClient() as client:
        response = await client.post(RESEND_ENDPOINT, json=payload, headers=headers)

        if response.status_code != 200:
            raise HTTPException(
                status_code=response.status_code,
                detail=response.json().get("message", "Failed to send email")
            )

    return {"message": "Email sent successfully", "id": response.json().get("id")}
