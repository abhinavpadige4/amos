"""Google Calendar OAuth refresh-token handling."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx


GOOGLE_OAUTH_CREDENTIAL_PREFIX = "amos-google-oauth-v1:"


def decode_google_oauth_credential(value: str | None) -> dict[str, Any] | None:
    if not value or not value.startswith(GOOGLE_OAUTH_CREDENTIAL_PREFIX):
        return None
    try:
        payload = json.loads(value[len(GOOGLE_OAUTH_CREDENTIAL_PREFIX) :])
    except ValueError as exc:
        raise ValueError("Saved Google Calendar OAuth credentials are invalid.") from exc
    if not isinstance(payload, dict):
        raise ValueError("Saved Google Calendar OAuth credentials are invalid.")
    return payload


def encode_google_oauth_credential(payload: dict[str, Any]) -> str:
    return GOOGLE_OAUTH_CREDENTIAL_PREFIX + json.dumps(payload, separators=(",", ":"))


async def resolve_google_access_token(
    credential: str, *, force_refresh: bool = False
) -> tuple[str, str | None]:
    oauth = decode_google_oauth_credential(credential)
    if oauth is None:
        return credential, None

    access_token = oauth.get("access_token")
    expires_at = oauth.get("expires_at", 0)
    if (
        not force_refresh
        and isinstance(access_token, str)
        and access_token
        and isinstance(expires_at, (int, float))
        and expires_at > time.time() + 120
    ):
        return access_token, None

    required = ("refresh_token", "client_id", "client_secret")
    if any(not isinstance(oauth.get(field), str) or not oauth[field] for field in required):
        raise ValueError(
            "Google Calendar refresh credentials are incomplete. Reconnect the integration."
        )

    try:
        async with httpx.AsyncClient(timeout=15, follow_redirects=False) as client:
            response = await client.post(
                "https://oauth2.googleapis.com/token",
                data={
                    "grant_type": "refresh_token",
                    "refresh_token": oauth["refresh_token"],
                    "client_id": oauth["client_id"],
                    "client_secret": oauth["client_secret"],
                },
            )
    except httpx.TimeoutException as exc:
        raise ValueError("Google Calendar token refresh timed out.") from exc
    except httpx.RequestError as exc:
        raise ValueError(
            f"Could not refresh the Google Calendar token ({type(exc).__name__})."
        ) from exc

    if response.is_error:
        try:
            error = response.json().get("error")
        except (ValueError, AttributeError):
            error = None
        if error == "invalid_client":
            raise ValueError(
                "Google rejected the OAuth client credentials (invalid_client). "
                "Use the client ID and current client secret that belong to the "
                "same OAuth client used to issue this refresh token."
            )
        if error == "invalid_grant":
            raise ValueError(
                "Google rejected the refresh token (invalid_grant). It may be "
                "revoked, expired, or issued to a different OAuth client. "
                "Authorize again to obtain a new refresh token."
            )
        detail = f": {error}" if isinstance(error, str) and error else ""
        raise ValueError(
            f"Google Calendar token refresh failed (HTTP {response.status_code}{detail}). "
            "Check the refresh token and OAuth client credentials."
        )

    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError("Google returned an invalid token refresh response.") from exc
    token = payload.get("access_token") if isinstance(payload, dict) else None
    expires_in = payload.get("expires_in") if isinstance(payload, dict) else None
    if not isinstance(token, str) or not token or not isinstance(expires_in, (int, float)):
        raise ValueError("Google returned an incomplete token refresh response.")

    oauth["access_token"] = token
    oauth["expires_at"] = time.time() + expires_in
    return token, encode_google_oauth_credential(oauth)
