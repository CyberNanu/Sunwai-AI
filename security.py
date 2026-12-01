"""Security helpers: input cleaning, password policy, upload validation, login throttling."""
import io
import re
import threading
import time
from collections import defaultdict, deque

MAX_UPLOAD_BYTES = 3 * 1024 * 1024      # 3 MB
MAX_PIXELS = 25_000_000                 # blocks decompression-bomb images
SESSION_TIMEOUT = 30 * 60               # seconds of inactivity before auto-logout
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(value, max_len=2000) -> str:
    """Remove control characters, trim and cap length. (Output is still HTML-escaped when shown.)"""
    return _CTRL.sub("", str(value if value is not None else "")).strip()[:max_len]


def password_issues(pw: str) -> list:
    issues = []
    if len(pw) < 8:
        issues.append("use at least 8 characters")
    if not re.search(r"[a-z]", pw):
        issues.append("add a lowercase letter")
    if not re.search(r"[A-Z]", pw):
        issues.append("add an uppercase letter")
    if not re.search(r"\d", pw):
        issues.append("add a number")
    return issues


def validate_image(data: bytes):
    """Accept only real PNG/JPEG files. Re-encodes the image, which strips hidden metadata
    and any payload appended to the file. Returns (clean_bytes, extension)."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("Image is larger than 3 MB.")
    try:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = MAX_PIXELS
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        img.verify()
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        raise ValueError("The file is not a valid image.") from None
    if fmt not in ("PNG", "JPEG"):
        raise ValueError("Only PNG or JPEG images are allowed.")
    out = io.BytesIO()
    (img.convert("RGB") if fmt == "JPEG" else img).save(out, format=fmt)
    return out.getvalue(), (".jpg" if fmt == "JPEG" else ".png")


class LoginLimiter:
    """Locks an account for a while after repeated failed logins (brute-force protection)."""

    def __init__(self, max_attempts=5, window=300):
        self.max, self.window = max_attempts, window
        self._q, self._lock = defaultdict(deque), threading.Lock()

    def locked_for(self, key: str) -> int:
        with self._lock:
            q, now = self._q[key], time.time()
            while q and now - q[0] > self.window:
                q.popleft()
            return int(q[0] + self.window - now) + 1 if len(q) >= self.max else 0

    def fail(self, key: str):
        with self._lock:
            self._q[key].append(time.time())

    def reset(self, key: str):
        with self._lock:
            self._q.pop(key, None)


LIMITER = LoginLimiter()