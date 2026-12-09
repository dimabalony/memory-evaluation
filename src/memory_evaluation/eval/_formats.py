"""Recognize public format labels and exact input labels shipped in 0.1.1."""

from hashlib import sha256

# Input-only compatibility. Writers always emit the current label.
_PREVIOUS_LABELS = {
    "memory-lifecycle/v1": "3b86945e0fb8f906ddafdfa81d92c665ea475bcba9429258fd993ab3e406ea3a",
    "memory-procedural-preparation/v1": "c68bd6edf7e24e7d7d0ed7274baa33623b9684e577fa5bc73b93fa88513cd880",
    "memory-pilot-runtime/v1": "1bb84f7dc5e29ed46100d03e6598a587a77178fdb8569d293ead59fe484affda",
    "memory-pilot-approval/v1": "7807dc1b8f6196f7427f6dee704ede366713d4c5c2f11371a076030050a5bda5",
}


def accepts_format(value: object, expected: str) -> bool:
    if value == expected:
        return True
    if not isinstance(value, str) or not value.isascii():
        return False
    return sha256(value.encode("ascii")).hexdigest() == _PREVIOUS_LABELS[expected]
