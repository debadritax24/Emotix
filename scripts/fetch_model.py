"""Fetch and SHA-256-verify the trained EMOTIX Keras model before startup."""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

CHUNK_SIZE = 1024 * 1024  # 1 MiB
HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"


def compute_sha256(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def validate_keras_artifact(path: Path) -> None:
    """Verify the downloaded file is non-empty and a valid .keras zip or .h5 file."""
    if not path.exists() or path.stat().st_size == 0:
        raise ValueError(f"Model artifact is empty or missing: {path}")

    suffix = path.suffix.lower()
    if suffix == ".keras":
        if not zipfile.is_zipfile(path):
            raise ValueError(f"Invalid .keras archive (corrupt or wrong file): {path}")
    elif suffix == ".h5":
        with path.open("rb") as handle:
            header = handle.read(len(HDF5_MAGIC))
        if header != HDF5_MAGIC:
            raise ValueError(f"Invalid .h5 HDF5 header: {path}")


def _validate_inputs(url: str, expected_sha256: str) -> tuple[str, str]:
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            "EMOTIX_MODEL_URL must be a valid http(s) URL pointing to the trained model."
        )

    cleaned_sha = expected_sha256.strip().lower()
    if len(cleaned_sha) != 64 or any(c not in "0123456789abcdef" for c in cleaned_sha):
        raise ValueError(
            "EMOTIX_MODEL_SHA256 must be a valid 64-character hex SHA-256 digest."
        )
    return url.strip(), cleaned_sha


def fetch_model(
    model_url: str | None = None,
    expected_sha256: str | None = None,
    output_path: Path | str | None = None,
    timeout: int = 120,
) -> Path:
    """Atomically download and verify the model artifact.

    Raises ValueError/RuntimeError on missing/invalid URL, checksum mismatch, or corrupt file.
    """
    raw_url = model_url if model_url is not None else os.getenv("EMOTIX_MODEL_URL", "")
    raw_sha = (
        expected_sha256
        if expected_sha256 is not None
        else os.getenv("EMOTIX_MODEL_SHA256", "")
    )
    target = Path(
        output_path
        if output_path is not None
        else os.getenv("EMOTIX_MODEL_PATH", "models/emotix_cnn.keras")
    )

    url, sha_expected = _validate_inputs(raw_url, raw_sha)
    if target.exists() and target.is_dir():
        raise ValueError(f"EMOTIX_MODEL_PATH points to a directory, expected file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)

    # Reuse an existing artifact only if it passes both format and SHA-256 verification
    if target.exists():
        if compute_sha256(target) == sha_expected:
            validate_keras_artifact(target)
            print(f"Verified existing model artifact at {target} (sha256={sha_expected})")
            return target
        print(f"Existing model at {target} failed checksum; re-downloading...")

    fd, tmp_name = tempfile.mkstemp(
        prefix=".model_download_",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    os.close(fd)

    try:
        print(f"Downloading model artifact from {url} -> {target}")
        req = urllib.request.Request(url, headers={"User-Agent": "emotix-fetch-model/1.0"})
        digest = hashlib.sha256()
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as out:
            final_scheme = urllib.parse.urlparse(resp.geturl()).scheme.lower()
            if final_scheme not in {"http", "https"}:
                raise RuntimeError(f"Unsupported redirect scheme: {final_scheme}")
            if getattr(resp, "status", 200) >= 400:
                raise RuntimeError(f"HTTP error {resp.status} downloading model")
            while True:
                chunk = resp.read(CHUNK_SIZE)
                if not chunk:
                    break
                digest.update(chunk)
                out.write(chunk)

        actual_sha = digest.hexdigest().lower()
        if actual_sha != sha_expected:
            raise ValueError(
                f"SHA-256 checksum mismatch: expected {sha_expected}, got {actual_sha}"
            )

        # Rename temporarily with target suffix to validate archive/header before atomic replace
        validate_path = tmp_path.with_suffix(target.suffix or ".keras")
        os.replace(tmp_path, validate_path)
        tmp_path = validate_path
        validate_keras_artifact(tmp_path)

        os.replace(tmp_path, target)
        print(f"Model artifact verified and installed at {target} ({target.stat().st_size} bytes)")
        return target
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def main() -> int:
    try:
        fetch_model()
    except (ValueError, RuntimeError, urllib.error.URLError, OSError) as exc:
        print(f"ERROR: Failed to fetch/verify model artifact: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
