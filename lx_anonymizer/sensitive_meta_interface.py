import logging
from collections.abc import Mapping
from datetime import date
from functools import cache
from typing import cast

from lx_dtypes.models.meta.SensitiveMeta import SensitiveMeta as DTypeSensitiveMeta
from lx_dtypes.models.meta.SensitiveMeta import (
    SensitiveMetaDataDict,
    SensitiveMetaState,
    SensitiveMetaStateDataDict,
)
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from lx_anonymizer._native import native

logger = logging.getLogger(__name__)


def _validation_codes(error: ValidationError) -> str:
    # Never include input, message, context, arbitrary keys, or clinical values.
    return ",".join(
        sorted(
            {
                f"{item['loc'][0] if item['loc'] and item['loc'][0] in DTypeSensitiveMeta.model_fields else 'metadata'}:{item['type']}"
                for item in error.errors(
                    include_input=False, include_context=False, include_url=False
                )
            }
        )
    )


class SensitiveMetaResolutionError(ValueError):
    """Invalid recognized metadata; the message contains no extracted values."""


class SensitiveMeta(DTypeSensitiveMeta):
    """Stable, mixed-input boundary for sensitive metadata.

    Upstream extractors intentionally pass mappings containing non-sensitive
    fields.  This compatibility layer projects those mappings onto the shared
    dtype, repairs the common OCR error where birth and examination dates are
    reversed, and keeps fill-only updates transactional.
    """

    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    @model_validator(mode="before")
    @classmethod
    def normalize_input_payload(cls, data: object) -> object:
        if not isinstance(data, Mapping):
            return data

        normalized: dict[str, object] = {}
        typed_data = cast(Mapping[object, object], data)
        for raw_key, raw_value in typed_data.items():
            key = cls._LEGACY_FIELD_ALIASES.get(str(raw_key), str(raw_key))
            if key not in cls.model_fields:
                continue
            if key in normalized and cls._is_nonblank(normalized[key]):
                continue
            normalized[key] = cls._normalize_value(raw_value, key)

        dob = cls._parsed_date(normalized.get("dob"))
        examination_date = cls._parsed_date(normalized.get("examination_date"))
        if dob is not None and examination_date is not None and examination_date < dob:
            normalized["dob"], normalized["examination_date"] = (
                examination_date,
                dob,
            )
        return normalized

    @classmethod
    def _parsed_date(cls, value: object) -> date | None:
        """Narrow normalized date input without accepting datetimes."""
        return cls._parse_date_like(value)

    @classmethod
    @cache
    def _merge_policy(cls) -> native.SensitiveMetaMerge:
        return native.create_sensitive_meta_merge(
            list(cls.model_fields), sorted(cls._NULL_STRINGS)
        )

    def safe_update(
        self,
        data: object = None,
        **kwargs: object,
    ) -> None:
        """Fill blank fields atomically; reject invalid updates without exposing PHI."""
        payload: dict[str, object] = {}
        if isinstance(data, BaseModel):
            payload.update(data.model_dump())
        elif isinstance(data, Mapping):
            for key, value in cast(Mapping[object, object], data).items():
                payload[str(key)] = value
        elif data is not None:
            raise SensitiveMetaResolutionError("Unsupported sensitive metadata input")

        payload.update(kwargs)
        if not payload:
            return

        model_type = type(self)
        try:
            validated_updates = model_type.from_mixed_mapping(payload)
        except ValidationError as exc:
            codes = _validation_codes(exc)
            logger.error("sensitive_metadata_validation_failed codes=%s", codes)
            raise SensitiveMetaResolutionError(
                f"Invalid sensitive metadata update ({codes})"
            ) from None

        candidate = self._merge_policy().merge(vars(self), vars(validated_updates))
        if candidate is None:
            return
        merged_payload, filled_fields = candidate

        try:
            # Date-role repair belongs to one observation, never to a merge of
            # observations: swapping here could overwrite an established DOB.
            merged = DTypeSensitiveMeta.model_validate(merged_payload)
        except ValidationError as exc:
            codes = _validation_codes(exc)
            logger.error("sensitive_metadata_validation_failed codes=%s", codes)
            raise SensitiveMetaResolutionError(
                f"Inconsistent sensitive metadata update ({codes})"
            ) from None

        # Preserve validated nested model instances; model_dump() would flatten
        # SensitiveMetaState into an untyped dictionary here.
        for field in model_type.model_fields:
            object.__setattr__(self, field, getattr(merged, field))
        self.__pydantic_fields_set__.update(filled_fields)


def sensitive_meta_to_dict(meta: SensitiveMeta) -> dict[str, object]:
    """Dump SensitiveMeta while preserving inherited dtype fields."""
    payload = meta.model_dump(mode="json")
    for field_name in SensitiveMeta.model_fields:
        if field_name in payload:
            continue
        value = getattr(meta, field_name, None)
        if value is not None:
            if hasattr(value, "isoformat"):
                value = value.isoformat()
            else:
                value = str(value)
        payload[field_name] = value
    return payload


__all__ = [
    "SensitiveMeta",
    "SensitiveMetaDataDict",
    "SensitiveMetaResolutionError",
    "SensitiveMetaState",
    "SensitiveMetaStateDataDict",
    "sensitive_meta_to_dict",
]
