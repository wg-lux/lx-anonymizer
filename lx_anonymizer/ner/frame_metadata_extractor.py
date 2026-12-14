# lx_anonymizer/frame_cleaner/frame_metadata_extractor.py
"""
Frame-specific metadata extraction module for video processing.

This module provides specialized metadata extraction functionality optimized for video frames:
- Direct pattern matching for frame overlays
- Medical terminology recognition
- Patient data extraction from frame text
- Optimized for real-time frame processing

Separated from PDF processing logic to maintain clean architecture.
"""

import logging
from collections.abc import Mapping
from datetime import date, datetime

from lx_anonymizer._native import native
from lx_anonymizer.sensitive_meta_interface import SensitiveMeta

logger = logging.getLogger(__name__)


class FrameMetadataExtractor:
    """
    Specialized metadata extractor for video frame text processing.

    Optimized for:
    - Fast pattern matching on frame overlay text
    - Medical information extraction
    - Patient data detection
    - German medical terminology
    """

    _SENTINELS = {"unknown", "none", "n/a", "na", "unbekannt", "undefined", "-"}

    def __init__(self) -> None:
        self.meta = SensitiveMeta()

    def extract_metadata_from_frame_text(self, text: str) -> dict[str, object]:
        if not text or not text.strip():
            return self.meta.to_dict()

        (
            first_name,
            last_name,
            dob,
            casenumber,
            examination_date,
            examination_time,
            examiner_first_name,
            examiner_last_name,
            gender,
        ) = native.extract_frame_metadata(text)

        # Validate both dates and the rest of the observation before accumulating.
        self.meta.safe_update(
            {
                "first_name": first_name,
                "last_name": last_name,
                "dob": date(*dob) if dob is not None else None,
                "casenumber": casenumber,
                "examination_date": date(*examination_date)
                if examination_date is not None
                else None,
                "examination_time": examination_time,
                "examiner_first_name": examiner_first_name,
                "examiner_last_name": examiner_last_name,
                "gender": gender,
            }
        )
        return self.meta.to_dict()

    @staticmethod
    def _flags(metadata: Mapping[str, object]) -> tuple[bool, bool]:
        values = (
            metadata.get(key)
            for key in (
                "first_name",
                "last_name",
                "dob",
                "casenumber",
                "examination_date",
                "gender",
            )
        )
        return native.frame_metadata_flags(
            [
                (value is not None, value if isinstance(value, str) else None)
                for value in values
            ],
            not metadata,
        )

    def is_sensitive_content(self, metadata: Mapping[str, object]) -> bool:
        return self._flags(metadata)[0]

    def is_complete(self, metadata: Mapping[str, object]) -> bool:
        return self._flags(metadata)[1]

    def merge_metadata(
        self, existing: Mapping[str, object], new: Mapping[str, object]
    ) -> dict[str, object]:
        """
        Safe merge via SensitiveMeta:
        - Only non-blank values from `new` can fill blanks in `existing`
        - dicts/lists are kept as-is (SensitiveMeta is flat)
        - If both a DOB and an exam date are present but ambiguous:
          * newer date → examination_date
          * older date → dob
        """
        # OCR backends include diagnostic keys alongside clinical fields.
        # SensitiveMeta.safe_update is the explicit mixed-payload boundary; using
        # it also remains compatible with older lx-dtypes releases.
        result_meta = SensitiveMeta()
        result_meta.safe_update(existing)
        result_meta.safe_update(new)

        merged = result_meta.to_dict()

        # Enforce DOB vs exam-date rule if both (or ambiguous) are present anywhere
        dob_raw = (new or {}).get("dob") or (existing or {}).get("dob")
        exam_raw = (new or {}).get("examination_date") or (existing or {}).get(
            "examination_date"
        )

        # If one of them is missing but we have multiple date-like values somewhere else,
        # try to infer: choose max as exam, min as dob.
        if dob_raw or exam_raw:
            dob_dt = self._to_date(dob_raw)
            exam_dt = self._to_date(exam_raw)

            if dob_dt and exam_dt:
                # both parse → order
                if exam_dt < dob_dt:
                    exam_dt, dob_dt = dob_dt, exam_dt
            else:
                # if one is missing, do nothing special
                pass

            # write back safely (isoformat)
            inferred: dict[str, object] = {}
            if exam_dt:
                inferred["examination_date"] = exam_dt.isoformat()
            if dob_dt:
                inferred["dob"] = dob_dt.isoformat()
            result_meta.safe_update(inferred)
            merged = result_meta.to_dict()

        populated_fields = sorted(
            key for key, value in merged.items() if self._is_nonblank(value)
        )
        logger.debug(
            "Metadata merge completed: populated_field_count=%d populated_fields=%s",
            len(populated_fields),
            populated_fields,
        )
        return merged

    # ---------- helpers ----------

    @staticmethod
    def _is_nonblank(v: object) -> bool:
        if v is None:
            return False
        if isinstance(v, str):
            s = v.strip()
            return bool(s) and s.lower() not in FrameMetadataExtractor._SENTINELS
        return True  # keep 0/False/[]/{} as “present” for our purpose

    def _to_date(self, value: object) -> date | None:
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, date):
            return value
        if isinstance(value, str):
            parsed = native.parse_metadata_date_text(value)
            if parsed is not None:
                return date(*parsed)
        return None
