from __future__ import annotations

from typing import TypedDict

from lx_anonymizer._native import native


class PatientFallbackInfo(TypedDict):
    first_name: str | None
    last_name: str | None
    dob: str | None
    gender: str | None
    casenumber: str | None


def extract_patient_info_from_text(text: str) -> PatientFallbackInfo | None:
    result = native.extract_patient_fallback(text)
    if result is None:
        return None
    first_name, last_name, dob, gender, casenumber = result
    return PatientFallbackInfo(
        first_name=first_name,
        last_name=last_name,
        dob=dob,
        gender=gender,
        casenumber=casenumber,
    )
