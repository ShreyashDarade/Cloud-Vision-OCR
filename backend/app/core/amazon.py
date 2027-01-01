"""Amazon's request signature, used by its services and by most shared file storage."""

import datetime
import hashlib
import hmac
from collections.abc import Callable
from urllib.parse import urlsplit


def sign_for_amazon(
    method: str,
    url: str,
    content: bytes,
    headers: dict[str, str],
    secret: dict[str, str],
    service: str,
) -> dict[str, str]:
    """Amazon's request signature, version 4."""
    parts = urlsplit(url)
    moment = datetime.datetime.now(datetime.UTC)
    stamp, day = moment.strftime("%Y%m%dT%H%M%SZ"), moment.strftime("%Y%m%d")
    signed = {key.lower(): value for key, value in headers.items()} | {
        "host": parts.netloc,
        "x-amz-date": stamp,
    }
    names = ";".join(sorted(signed))
    canonical = "\n".join(
        [
            method,
            parts.path or "/",
            parts.query,
            *(f"{name}:{signed[name].strip()}" for name in sorted(signed)),
            "",
            names,
            hashlib.sha256(content).hexdigest(),
        ]
    )
    scope = f"{day}/{secret['region']}/{service}/aws4_request"
    to_sign = "\n".join(
        ["AWS4-HMAC-SHA256", stamp, scope, hashlib.sha256(canonical.encode()).hexdigest()]
    )
    step: Callable[[bytes, str], bytes] = lambda key, text: hmac.new(  # noqa: E731
        key, text.encode(), hashlib.sha256
    ).digest()
    key = f"AWS4{secret['secret_access_key']}".encode()
    for part in (day, secret["region"], service, "aws4_request"):
        key = step(key, part)
    return {
        "X-Amz-Date": stamp,
        "Authorization": (
            f"AWS4-HMAC-SHA256 Credential={secret['access_key_id']}/{scope}, "
            f"SignedHeaders={names}, Signature={step(key, to_sign).hex()}"
        ),
    }
