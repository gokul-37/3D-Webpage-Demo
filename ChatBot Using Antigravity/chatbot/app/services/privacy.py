"""
Privacy, PII & Sensitive Health-Data Redaction Utilities for MediBot.

Safety & Health-Information Handling
------------------------------------
Patient and caregiver conversations may mention symptoms, epilepsy history,
names, ages, dates of birth, phone numbers, or emails. To protect privacy:
1. No identifying personal fields are required or collected by default.
2. Phone numbers, emails, dates/DOB strings, IDs, and name phrases are
   masked cleanly via deterministic regex filters.
3. Sensitive health answers and message text are NOT logged in plain text
   or stored inside feedback / analytics tables by default.
"""

from __future__ import annotations

import re
from copy import deepcopy
from typing import Any


_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?\(?\d{3,5}\)?[\s-]?\d{3,5}[\s-]?\d{2,5}(?!\d)"
)
_EMAIL_RE = re.compile(
    r"\b([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*(@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b"
)
_DOB_RE = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})\b"
)
_ID_RE = re.compile(
    r"\b(?:MRN|PAT|SSN|APT|ID)[:\s#-]*([A-Za-z0-9-]{3,})\b",
    re.IGNORECASE,
)
_NAME_PHRASE_RE = re.compile(
    r"\b(?:(?:[Mm]y|[Cc]hild(?:'s)?|[Pp]atient(?:'s)?)\s+name\s+is|[Ii]\s+am)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})",
)

SENSITIVE_KEYS = {
    "patient_phone",
    "phone",
    "mobile",
    "patient_email",
    "email",
    "patient_name",
    "name",
    "dob",
    "date_of_birth",
    "medical_record",
    "patient_id",
    "ssn",
    "token",
    "authorization",
    "symptom_focus",
    "symptom_progression",
    "prior_genetic_testing",
    "answers",
}


def mask_phone(phone: str) -> str:
    """Mask all but the last 4 digits of a phone number."""
    digits = re.sub(r"\D", "", phone)
    if len(digits) < 4:
        return "****"
    return f"{'*' * max(4, len(digits) - 4)}{digits[-4:]}"


def mask_email(email: str) -> str:
    """Redact local part of an email address while preserving domain."""
    return _EMAIL_RE.sub(r"\1***\2", email)


def mask_sensitive_text(text: str) -> str:
    """Redact phone numbers, emails, dates/DOB, IDs, and explicit names in text."""
    if not text:
        return text
    masked = _EMAIL_RE.sub(r"\1***\2", text)
    masked = _DOB_RE.sub("[date-redacted]", masked)
    masked = _NAME_PHRASE_RE.sub("[name-redacted]", masked)

    def _mask_phone_match(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = re.sub(r"\D", "", raw)
        if len(digits) < 7:
            return raw
        return mask_phone(raw)

    masked = _PHONE_RE.sub(_mask_phone_match, masked)
    masked = _ID_RE.sub("[id-redacted]", masked)
    return masked


def redact_for_storage(text: str | None, allow_store: bool = False) -> str:
    """Redact user health utterances completely unless persistence is explicitly enabled."""
    if not text:
        return ""
    if not allow_store:
        return "[redacted - privacy default]"
    return mask_sensitive_text(text)


def mask_dict(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of a dictionary with sensitive/health fields redacted for logs."""
    safe = deepcopy(payload)
    for key, val in list(safe.items()):
        if isinstance(val, dict):
            safe[key] = mask_dict(val)
        elif isinstance(val, str):
            lower_key = key.lower()
            if lower_key in SENSITIVE_KEYS:
                safe[key] = "[redacted]"
            else:
                safe[key] = mask_sensitive_text(val)
        elif key.lower() in SENSITIVE_KEYS:
            safe[key] = "[redacted]"
    return safe
