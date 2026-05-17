import os
import time
import hashlib
import hmac
from functools import wraps
from flask import request, jsonify

SERVICE_API_KEY = os.environ.get("SERVICE_API_KEY", "").strip()

# In-memory rate limiter
_rate_limit_window = 60  # seconds
_rate_limit_max = int(os.environ.get("RATE_LIMIT_PER_MINUTE", "300"))
_rate_limit_buckets: dict[str, list[float]] = {}

def _check_rate_limit() -> bool:
    key = request.remote_addr or "unknown"
    now = time.time()
    window = now - _rate_limit_window
    bucket = _rate_limit_buckets.get(key, [])
    bucket = [t for t in bucket if t > window]
    if len(bucket) >= _rate_limit_max:
        return False
    bucket.append(now)
    _rate_limit_buckets[key] = bucket
    return True

def _cleanup_rate_buckets():
    now = time.time()
    window = now - _rate_limit_window
    expired = [k for k, v in _rate_limit_buckets.items() if v and v[-1] < window]
    for k in expired:
        del _rate_limit_buckets[k]

# Clean up stale buckets every 100 calls
_cleanup_counter = 0

def rate_limit(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        global _cleanup_counter
        _cleanup_counter += 1
        if _cleanup_counter % 100 == 0:
            _cleanup_rate_buckets()
        if not _check_rate_limit():
            return jsonify({"error": "rate limit exceeded"}), 429
        return f(*args, **kwargs)
    return decorated

def require_auth(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not SERVICE_API_KEY:
            from flask import current_app
            if current_app.debug:
                return f(*args, **kwargs)
            return jsonify({"error": "SERVICE_API_KEY not configured"}), 500
        auth_header = request.headers.get("Authorization", "")
        parts = auth_header.split()
        if len(parts) != 2 or parts[0] != "Bearer":
            return jsonify({"error": "missing or malformed Authorization header"}), 401
        provided = parts[1]
        if not hmac.compare_digest(provided, SERVICE_API_KEY):
            return jsonify({"error": "invalid API key"}), 403
        return f(*args, **kwargs)
    return decorated

def require_auth_or_key(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not SERVICE_API_KEY:
            return f(*args, **kwargs)
        auth_header = request.headers.get("Authorization", "")
        parts = auth_header.split()
        if len(parts) == 2 and parts[0] == "Bearer":
            if hmac.compare_digest(parts[1], SERVICE_API_KEY):
                return f(*args, **kwargs)
        return jsonify({"error": "unauthorized"}), 403
    return decorated
