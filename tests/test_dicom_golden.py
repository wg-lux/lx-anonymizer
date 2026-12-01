"""Golden parity tests for DICOM de-identification (Rust port, phase 6).

Expectations were recorded from the pure-Python implementation; the tests use
only the public API (`StablePseudonymRegistry`, `DicomAnonymizer`) so they keep
passing after the private helpers move to ``lx-dicom-text``.
"""

from __future__ import annotations

# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

from lx_anonymizer.dicom_anonymization import (
    DicomAnonymizationError,
    DicomAnonymizer,
    StablePseudonymRegistry,
)
from tests.test_dicom_anonymization import (
    _dataset,  # pyright: ignore[reportPrivateUsage]
)

_SECRET = b"0123456789abcdef0123456789abcdef"


@pytest.mark.parametrize(
    ("original", "pseudonym", "shift_days"),
    [
        ("PID-1", "PAT_bdaa9dbc7cd771687d48c1eff05d493e", -604),
        # The pseudonym strips Python whitespace; the date shift does not.
        (" PID-1 ", "PAT_bdaa9dbc7cd771687d48c1eff05d493e", -1114),
        ("Müller\x1c", "PAT_1e2a831b86aee635fcd1552cea8b2e43", 3533),
        ("ORIGINAL-123", "PAT_efafe4b450523740ebfd979ee53b0ccc", 3539),
    ],
)
def test_patient_pseudonyms_golden(
    original: str, pseudonym: str, shift_days: int
) -> None:
    registry = StablePseudonymRegistry(_SECRET)
    assert registry.patient_id(original) == pseudonym
    assert registry.date_shift_days(original) == shift_days


@pytest.mark.parametrize(
    ("original", "pseudonym"),
    [
        ("1.2.3", "2.25.241028277342944690482036179399709979979"),
        (" 1.2.3\n", "2.25.241028277342944690482036179399709979979"),
        ("1.2.826.0.1.3680043.10.1.3", "2.25.212788486994936194270966573576115084178"),
    ],
)
def test_uid_pseudonyms_golden(original: str, pseudonym: str) -> None:
    assert StablePseudonymRegistry(_SECRET).uid(original) == pseudonym


@pytest.mark.parametrize("value", ["", "   ", "\x1c\x1f"])
def test_empty_identifiers_raise(value: str) -> None:
    registry = StablePseudonymRegistry(_SECRET)
    with pytest.raises(DicomAnonymizationError):
        registry.patient_id(value)
    with pytest.raises(DicomAnonymizationError):
        registry.uid(value)


@pytest.mark.parametrize("secret", [b"", b"x" * 31])
def test_short_secret_raises(secret: bytes) -> None:
    with pytest.raises(DicomAnonymizationError):
        StablePseudonymRegistry(secret)


@pytest.mark.parametrize(
    ("patients", "uids"),
    [
        ({"a": "x", "b": "x"}, {}),
        ({}, {"a": " "}),
        ({" ": "x"}, {}),
    ],
)
def test_invalid_seed_mappings_raise(
    patients: dict[str, str], uids: dict[str, str]
) -> None:
    with pytest.raises(DicomAnonymizationError):
        StablePseudonymRegistry(_SECRET, patient_mappings=patients, uid_mappings=uids)


def test_seeded_mapping_collision_raises() -> None:
    pseudonym = StablePseudonymRegistry(_SECRET).uid("1.2.3")
    registry = StablePseudonymRegistry(_SECRET, uid_mappings={"9.9": pseudonym})
    with pytest.raises(DicomAnonymizationError):
        registry.uid("1.2.3")


def _write(path: Path, payload: str) -> Path:
    path.write_bytes(payload.encode("utf-8"))
    return path


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ("id_old,id_new\nA,PAT_1\n", {"A": "PAT_1"}),
        ('id_old,id_new\r\n"a,1",x\r\n\r\nb ,"y""z"\r', {"a,1": "x", "b": 'y"z'}),
        ('id_old,id_new\n"multi\nline",x\n', {"multi\nline": "x"}),
        ("id_old,id_new\na,b,extra\n", {"a": "b"}),
        ("id_old,id_new\nÄ\x1c,Ü\n", {"Ä": "Ü"}),
        ("id_old,id_new\na,x\na,x\n", {"a": "x"}),
        ("id_old,id_new\n", {}),
    ],
)
def test_mapping_csv_parsing_golden(
    tmp_path: Path, payload: str, expected: dict[str, str]
) -> None:
    secret = _write(tmp_path / "secret", "  " + _SECRET.decode() + "\n\x0b")
    registry = StablePseudonymRegistry.from_files(
        secret, uid_mapping_file=_write(tmp_path / "uid.csv", payload)
    )
    assert dict(registry.uid_mappings) == expected


@pytest.mark.parametrize(
    "payload",
    [
        "",
        "\nid_old,id_new\n",
        "﻿id_old,id_new\nA,B\n",
        "old,new\na,b\n",
        "id_old,id_new\n,b\n",
        "id_old,id_new\na, \n",
        "id_old,id_new\na,b\na,c\n",
        "id_old,id_new\na,x\nb,x\n",
    ],
)
def test_mapping_csv_invalid_input_raises(tmp_path: Path, payload: str) -> None:
    with pytest.raises(DicomAnonymizationError):
        StablePseudonymRegistry.from_files(
            _write(tmp_path / "secret", _SECRET.decode()),
            patient_mapping_file=_write(tmp_path / "patients.csv", payload),
        )


def test_mapping_csv_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(DicomAnonymizationError):
        StablePseudonymRegistry.from_files(
            _write(tmp_path / "secret", _SECRET.decode()),
            patient_mapping_file=tmp_path / "absent.csv",
        )


def test_write_csvs_round_trip(tmp_path: Path) -> None:
    registry = StablePseudonymRegistry(
        _SECRET, patient_mappings={"b": "PAT_2", 'a,"x"': "PAT_1", "Ä\r1": "PAT_3"}
    )
    patient_path, uid_path = registry.write_csvs(tmp_path)
    assert patient_path.read_bytes().decode("utf-8") == (
        'id_old,id_new\n"a,""x""",PAT_1\nb,PAT_2\n"Ä\r1",PAT_3\n'
    )
    assert uid_path.read_bytes().decode("utf-8") == "id_old,id_new\n"
    reloaded = StablePseudonymRegistry.from_files(
        _write(tmp_path / "secret", _SECRET.decode()), patient_mapping_file=patient_path
    )
    assert dict(reloaded.patient_mappings) == dict(registry.patient_mappings)


class _Capture:
    def __init__(self) -> None:
        self.images: list[npt.NDArray[np.uint8]] = []

    def detect(self, image: Image.Image) -> list[tuple[int, int, int, int]]:
        self.images.append(np.asarray(image)[..., 0].copy())
        return []


@pytest.mark.parametrize(
    ("photometric", "total", "row0", "row5"),
    [
        (
            "MONOCHROME2",
            24132,
            [255, 0, 0, 1, 2, 4, 5, 6],
            [104, 105, 106, 108, 109, 110, 112, 113],
        ),
        (
            "MONOCHROME1",
            24828,
            [0, 255, 255, 254, 253, 251, 250, 249],
            [151, 150, 149, 147, 146, 145, 143, 142],
        ),
    ],
)
def test_dataset_sanitization_and_pixel_normalization_golden(
    photometric: str, total: int, row0: list[int], row5: list[int]
) -> None:
    dataset = _dataset(photometric_interpretation=photometric)
    ramp = (np.arange(12 * 16, dtype=np.uint16).reshape(12, 16) * 17) % 4096
    ramp[0, 0] = 4095
    dataset.PixelData = ramp.tobytes()
    capture = _Capture()
    anonymizer = DicomAnonymizer(
        StablePseudonymRegistry(_SECRET),
        capture,  # pyright: ignore[reportArgumentType]
        pixel_modalities=frozenset({"DX"}),
    )
    out, masked = anonymizer.anonymize_dataset(dataset)
    assert masked == 0
    image = capture.images[0]
    assert image.shape == (12, 16)
    assert int(image.sum()) == total
    assert image[0, :8].tolist() == row0
    assert image[5, :8].tolist() == row5
    assert out.PatientID == "PAT_efafe4b450523740ebfd979ee53b0ccc"
    assert out.StudyDate == "20360323"
    assert out.AcquisitionDateTime == "20360323112233.1234"
    assert out.StudyInstanceUID == "2.25.32654665064199421084270804997682938681"
    assert str(out.PatientName) == "ANON^PATIENT"
    assert str(out.ReferringPhysicianName) == ""
    assert out.RequestedProcedureDescription == ""
    assert (0x0011, 0x0010) not in out
