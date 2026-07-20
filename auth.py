"""Authentication middleware for the local embedding API."""
import hashlib
import hmac
import logging
import time
from typing import Optional

from cachetools import TTLCache
from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader

from config import Config

logger = logging.getLogger(__name__)

API_KEY_HEADER = "X-API-Key"
SIGNATURE_HEADER = "X-Signature"
TIMESTAMP_HEADER = "X-Timestamp"
NONCE_HEADER = "X-Nonce"

api_key_header = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)
signature_header = APIKeyHeader(name=SIGNATURE_HEADER, auto_error=False)
timestamp_header = APIKeyHeader(name=TIMESTAMP_HEADER, auto_error=False)
nonce_header = APIKeyHeader(name=NONCE_HEADER, auto_error=False)

_nonce_cache: TTLCache[str, bool] = TTLCache(maxsize=10000, ttl=600)


async def verify_api_key(request: Request, api_key: str = Security(api_key_header)):
    if not Config.REQUIRE_API_KEY:
        return True

    if not Config.API_KEY:
        logger.warning("API key required but not configured. Allowing all requests.")
        return True

    if not api_key:
        raise HTTPException(
            status_code=401,
            detail=f"API key required. Provide {API_KEY_HEADER} header.",
        )

    if api_key != Config.API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")

    return True


async def verify_signed_request(
    request: Request,
    signature: Optional[str] = Security(signature_header),
    timestamp: Optional[str] = Security(timestamp_header),
    nonce: Optional[str] = Security(nonce_header),
):
    if not Config.REQUIRE_API_KEY:
        return True

    if not Config.PUBLIC_KEY:
        api_key = request.headers.get(API_KEY_HEADER)
        return await verify_api_key(request, api_key)

    if not signature or not timestamp or not nonce:
        raise HTTPException(
            status_code=401,
            detail="Signed request requires X-Signature, X-Timestamp, and X-Nonce headers",
        )

    try:
        request_time = int(timestamp)
        if abs(int(time.time()) - request_time) > 600:
            raise HTTPException(
                status_code=401,
                detail="Request timestamp is outside acceptable window (10 minutes)",
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid timestamp format") from exc

    if nonce in _nonce_cache:
        raise HTTPException(status_code=403, detail="Replay attack detected: nonce already used")

    body = await request.body()
    body_hash = hashlib.sha256(body).hexdigest() if body else ""
    message = f"{request.method.upper()}:{request.url.path}:{timestamp}:{nonce}:{body_hash}"

    expected_signature = hmac.new(
        Config.PUBLIC_KEY.encode(),
        message.encode(),
        hashlib.sha256,
    ).hexdigest()

    if not hmac.compare_digest(signature, expected_signature):
        raise HTTPException(status_code=403, detail="Invalid signature")

    _nonce_cache[nonce] = True
    return True
