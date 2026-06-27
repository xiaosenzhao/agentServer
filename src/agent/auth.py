"""JWT authentication.

WARNING: _DEV_SECRET_KEY is a hardcoded test constant for local development only.
Production deployments MUST set the JWT_SECRET_KEY environment variable.
TODO: implement RS256 public/private key pair support for production.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import jwt
from fastapi import HTTPException, Request

_DEV_SECRET_KEY = "amap-outbound-agent-dev-secret-key-for-local-testing-only-DO-NOT-USE-IN-PRODUCTION"


def _get_secret_key() -> str:
    return os.environ.get("JWT_SECRET_KEY", _DEV_SECRET_KEY)


@dataclass
class AuthUser:
    user_id: str
    role: str = ""
    extra: dict | None = None


def decode_token(token: str) -> AuthUser:
    try:
        payload = jwt.decode(token, _get_secret_key(), algorithms=["HS256"])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError as e:
        raise HTTPException(status_code=401, detail=f"Invalid token: {e}")

    user_id = payload.get("user_id") or payload.get("sub")
    if not user_id:
        raise HTTPException(status_code=401, detail="Token missing user_id")

    return AuthUser(
        user_id=user_id,
        role=payload.get("role", ""),
        extra={k: v for k, v in payload.items() if k not in ("user_id", "sub", "role", "exp", "iat")},
    )


def get_auth_user(request: Request) -> AuthUser:
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Authorization header")
    token = auth_header[7:]
    return decode_token(token)


def create_token(user_id: str, role: str = "", expires_in: int = 86400, **extra) -> str:
    """Create a JWT token. For development and testing only."""
    import time
    payload = {
        "user_id": user_id,
        "role": role,
        "iat": int(time.time()),
        "exp": int(time.time()) + expires_in,
        **extra,
    }
    return jwt.encode(payload, _get_secret_key(), algorithm="HS256")
