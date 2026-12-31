"""Input validation, CSP constants, API token parsing, and Redis connectivity helpers."""

from __future__ import annotations

import base64
import binascii
import io
import os
from pathlib import Path
from typing import Any

import redis as redis_lib
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_IMAGE_WIDTH = 4096
MAX_IMAGE_HEIGHT = 4096
MAX_IMAGE_PIXELS = 16_000_000

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com; "
    "img-src 'self' blob: data:; "
    "connect-src 'self'; "
    "media-src 'self' mediastream: blob:; "
    "object-src 'none'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'"
)

FORMAT_TO_MIME: dict[str, str] = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "BMP": "image/bmp",
    "GIF": "image/gif",
}

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


def parse_api_tokens(raw_tokens: str) -> dict[str, str]:
    """Parse 'token:user_id,token2:user2' strictly requiring unique tokens."""
    mapping: dict[str, str] = {}
    for entry in raw_tokens.split(","):
        item = entry.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(
                "Invalid EMOTIX_API_TOKENS entry; each entry must use 'token:user_id' format."
            )
        token, user_id = item.split(":", 1)
        token, user_id = token.strip(), user_id.strip()
        if not token or not user_id:
            raise ValueError(
                "Invalid EMOTIX_API_TOKENS entry; token and user_id must both be non-empty."
            )
        if token in mapping:
            raise ValueError("Duplicate token detected in EMOTIX_API_TOKENS.")
        mapping[token] = user_id
    return mapping


def configure_redis(is_prod: bool) -> tuple[str, Any]:
    """Validate Redis URI and verify connectivity; forbid memory:// fallback in prod."""
    redis_url = (
        os.getenv("EMOTIX_REDIS_URL")
        or os.getenv("REDIS_URL")
        or ""
    ).strip()

    if is_prod and not redis_url:
        raise RuntimeError(
            "EMOTIX_REDIS_URL must be set in production (memory:// fallback is disabled)."
        )

    if not redis_url:
        return "memory://", None

    if not redis_url.startswith(("redis://", "rediss://")):
        raise RuntimeError("EMOTIX_REDIS_URL must start with redis:// or rediss://.")

    client = redis_lib.from_url(redis_url, socket_connect_timeout=2, socket_timeout=2)
    try:
        if not client.ping():
            raise RuntimeError("Redis PING returned False.")
    except Exception as exc:
        raise RuntimeError(f"Failed to connect to Redis at EMOTIX_REDIS_URL: {exc}") from exc

    return redis_url, client


def decode_base64_image(data_url: str) -> bytes:
    """Decode and validate base64 image payloads or data URLs."""
    if not isinstance(data_url, str) or not data_url.strip():
        raise ValueError("Empty image_base64 payload.")

    raw = data_url.strip()
    if raw.startswith("data:"):
        header, _, body = raw.partition(",")
        if not body or ";base64" not in header.lower():
            raise ValueError("Malformed data URL; expected base64 image data URI.")
        mime_part = header[5:].split(";", 1)[0].strip().lower()
        if not mime_part.startswith("image/"):
            raise ValueError("Unsupported data URL MIME type; expected image/*.")
        encoded = body
    else:
        encoded = raw

    if len(encoded) > (MAX_UPLOAD_BYTES * 4 // 3) + 1024:
        raise ValueError("Encoded image exceeds 10 MB limit.")

    try:
        decoded = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 image encoding.") from exc

    if not decoded:
        raise ValueError("Decoded image is empty.")
    return decoded


def validate_image_bytes(image_bytes: bytes) -> str:
    """Validate byte size, dimensions, pixel limit, and return PIL-verified MIME type."""
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("Image exceeds 10 MB maximum size.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            fmt = img.format
            if fmt not in FORMAT_TO_MIME:
                raise ValueError(f"Unsupported image format: {fmt}")
            width, height = img.size
            if width <= 0 or height <= 0:
                raise ValueError("Image has invalid zero dimensions.")
            if width > MAX_IMAGE_WIDTH or height > MAX_IMAGE_HEIGHT:
                raise ValueError(
                    f"Image dimensions {width}x{height} exceed {MAX_IMAGE_WIDTH}x{MAX_IMAGE_HEIGHT} limit."
                )
            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError(
                    f"Image pixel count {width * height} exceeds {MAX_IMAGE_PIXELS} limit."
                )
            img.verify()
            return FORMAT_TO_MIME[fmt]
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid image file: {exc}") from exc


def sanitize_upload_filename(raw_filename: str | None) -> str:
    """Return a safe, bounded filename without directory traversal or control characters."""
    cleaned = secure_filename(Path(raw_filename or "").name)
    return (cleaned or "upload.jpg")[:128]
