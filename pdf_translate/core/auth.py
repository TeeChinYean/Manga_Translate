"""Optional login for the web UI (env APP_PASSWORD). Used when hosting on the LAN.

HTTP Basic auth: the browser asks once, any user name, password = APP_PASSWORD.
Without APP_PASSWORD every request passes (local use).
"""
import base64
import os
import secrets


def password() -> str:
    return os.getenv("APP_PASSWORD", "")


def check_header(auth_header: str, expected: str) -> bool:
    """True when the Authorization header carries the expected password (or none is required)."""
    if not expected:
        return True
    if not auth_header or not auth_header.lower().startswith("basic "):
        return False
    try:
        decoded = base64.b64decode(auth_header[6:].strip()).decode("utf-8")
    except Exception:
        return False
    _, _, given = decoded.partition(":")
    return secrets.compare_digest(given.encode(), expected.encode())


def install(app):
    """Add the login check to a FastAPI app."""
    from fastapi.responses import Response

    @app.middleware("http")
    async def _require_password(request, call_next):
        if check_header(request.headers.get("authorization", ""), password()):
            return await call_next(request)
        return Response("Login required", status_code=401,
                        headers={"WWW-Authenticate": 'Basic realm="Manga Translate", charset="UTF-8"'})
