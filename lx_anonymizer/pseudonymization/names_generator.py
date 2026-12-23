from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

import gender_guesser.detector as gender
from lx_dtypes.models.contracts.text_anonymization import (
    DateOfBirthCore,
    GenderDisplayLabel,
    GenderGuess,
    PersonNameMetadata,
)

from lx_anonymizer.pseudonymization import names_adder
from lx_anonymizer.runtime_types import Box as Box
from lx_anonymizer.setup.custom_logger import get_logger
from lx_anonymizer.setup.directory_setup import create_temp_directory

logger = get_logger(__name__)

temp_dir, data_base_dir, csv_dir = create_temp_directory()


DetectedWords = Sequence[str]
_add_name_to_image = names_adder.add_name_to_image
_add_full_name_to_image = names_adder.add_full_name_to_image
_add_device_name_to_image = names_adder.add_device_name_to_image
_gender_detector = gender.Detector()


parent_dir = Path(__file__).resolve().parent.parent

# Define file paths
names_dict_dir = parent_dir / "names_dict"
female_names_file = names_dict_dir / "first_and_last_names_female_ascii.txt"
male_names_file = names_dict_dir / "first_and_last_names_male_ascii.txt"
female_first_names_file = names_dict_dir / "first_names_female_ascii.txt"
female_last_names_file = names_dict_dir / "last_names_female_ascii.txt"
neutral_first_names_file = names_dict_dir / "first_names_neutral_ascii.txt"
neutral_last_names_file = names_dict_dir / "last_names_neutral_ascii.txt"
male_first_names_file = names_dict_dir / "first_names_male_ascii.txt"
male_last_names_file = names_dict_dir / "last_names_male_ascii.txt"


def load_names(file_path: Path) -> list[str]:
    with file_path.open("r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


female_names: list[str] = load_names(female_names_file)
male_names: list[str] = load_names(male_names_file)
neutral_first_names: list[str] = load_names(neutral_first_names_file)
neutral_last_names: list[str] = load_names(neutral_last_names_file)
female_first_names: list[str] = load_names(female_first_names_file)
female_last_names: list[str] = load_names(female_last_names_file)
male_first_names: list[str] = load_names(male_first_names_file)
male_last_names: list[str] = load_names(male_last_names_file)


def _pick_random_name(choices: list[str]) -> str:
    index = random.randint(0, len(choices) - 1)
    return choices[index]


def _normalize_gender_guess(name: str) -> GenderGuess:
    guess = _gender_detector.get_gender(name).lower().strip()
    for gender_value in GenderGuess:
        if gender_value.value == guess:
            return gender_value
    return GenderGuess.UNKNOWN


def _display_label(guess: GenderGuess) -> GenderDisplayLabel:
    if guess in (GenderGuess.MALE, GenderGuess.MOSTLY_MALE):
        return GenderDisplayLabel.MALE
    if guess in (GenderGuess.FEMALE, GenderGuess.MOSTLY_FEMALE):
        return GenderDisplayLabel.FEMALE
    return GenderDisplayLabel.NEUTRAL


def _name_parts(label: GenderDisplayLabel) -> tuple[str, str]:
    if label is GenderDisplayLabel.MALE:
        logger.info("Male gender")
        first, last = male_first_names, male_last_names
    elif label is GenderDisplayLabel.FEMALE:
        logger.info("Female gender")
        first, last = female_first_names, female_last_names
    else:
        logger.info("Neutral or unknown gender")
        first, last = neutral_first_names, neutral_last_names
    return _pick_random_name(first), _pick_random_name(last)


def get_random_full_name(name: str) -> str:
    label = _display_label(_normalize_gender_guess(name))
    return " ".join(_name_parts(label))


def person_meta(name: str) -> PersonNameMetadata:
    gender_label = _display_label(_normalize_gender_guess(name))
    first_name, last_name = _name_parts(gender_label)
    return PersonNameMetadata(
        first_name=first_name,
        last_name=last_name,
        dob=DateOfBirthCore(
            day=random.randint(1, 28),
            month=random.randint(1, 12),
            year=random.randint(1950, 2020),
        ),
        gender_label=gender_label,
    )


def getindex(file: TextIO) -> int:
    file_length = len(file.readlines())
    file.seek(0)
    return random.randint(0, file_length - 1)


def _to_box_key(box: Box) -> str:
    return f"{box[0]},{box[1]},{box[2]},{box[3]}"


def _word_gender(words: DetectedWords) -> tuple[GenderGuess, GenderDisplayLabel]:
    if not words:
        raise ValueError("Expected detected words to contain at least one entry")
    guess = _normalize_gender_guess(words[0])
    return guess, _display_label(guess)


def gender_and_handle_full_names(
    words: DetectedWords,
    box: Box,
    image_path: str,
    device: str = "olympus_cv_1500",
) -> tuple[dict[tuple[str, str], Path], GenderGuess]:
    guess, label = _word_gender(words)
    if label is GenderDisplayLabel.MALE:
        choices = male_names
    elif label is GenderDisplayLabel.FEMALE:
        choices = female_names
    else:
        choices = female_names + male_names
    output = _add_full_name_to_image(random.choice(choices), label.value.lower(), box)
    return {(_to_box_key(box), image_path): output}, guess


def gender_and_handle_separate_names(
    words: DetectedWords,
    first_name_box: Box,
    last_name_box: Box,
    image_path: str,
    device: str,
) -> tuple[dict[tuple[str, str], Path], GenderGuess]:
    guess, label = _word_gender(words)
    first, last = _name_parts(label)
    output = _add_name_to_image(
        first, last, label.value.lower(), first_name_box, last_name_box, device
    )
    box = (first_name_box[0], first_name_box[1], last_name_box[2], last_name_box[3])
    return {(_to_box_key(box), image_path): output}, guess


def gender_and_handle_device_names(
    words: DetectedWords,
    box: Box,
    image_path: str,
    device: str = "olympus_cv_1500",
) -> tuple[dict[tuple[str, str], Path], GenderGuess]:
    guess, label = _word_gender(words)
    name = " ".join(_name_parts(label))
    output = _add_device_name_to_image(name, label.value.lower(), device)
    return {(_to_box_key(box), image_path): output}, guess
