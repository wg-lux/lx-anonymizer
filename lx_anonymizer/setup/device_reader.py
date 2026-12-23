import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import cv2

from lx_anonymizer.region_processing.box_operations import make_box_from_device_list
from lx_anonymizer.runtime_types import Box
from lx_anonymizer.setup.custom_logger import get_logger

logger = get_logger(__name__)


def parse_color(color_str: str) -> tuple[int, ...]:
    logger.debug("parsing color")
    return tuple(map(int, color_str.strip("()").split(",")))


# Font mapping
FONT_MAP = {
    "FONT_HERSHEY_SIMPLEX": cv2.FONT_HERSHEY_SIMPLEX,  # type: ignore
    "FONT_HERSHEY_PLAIN": cv2.FONT_HERSHEY_PLAIN,  # type: ignore
    "FONT_HERSHEY_DUPLEX": cv2.FONT_HERSHEY_DUPLEX,  # type: ignore
    "FONT_HERSHEY_COMPLEX": cv2.FONT_HERSHEY_COMPLEX,  # type: ignore
    "FONT_HERSHEY_TRIPLEX": cv2.FONT_HERSHEY_TRIPLEX,  # type: ignore
    "FONT_HERSHEY_COMPLEX_SMALL": cv2.FONT_HERSHEY_COMPLEX_SMALL,  # type: ignore
    "FONT_HERSHEY_SCRIPT_SIMPLEX": cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,  # type: ignore
    "FONT_HERSHEY_SCRIPT_COMPLEX": cv2.FONT_HERSHEY_SCRIPT_COMPLEX,  # type: ignore
}

base_dir = Path(__file__).resolve().parent


_Fields = Mapping[str, object]
_Color = str | tuple[int, ...]
_Formatting = tuple[_Color, _Color, str | int, float, int, str]
_Rect = tuple[int, int, int, int]  # x, y, width, height


def _formatting(fields: _Fields, *, full_device: bool) -> _Formatting:
    background: _Color = "(255, 255, 255)"
    foreground: _Color = "(0, 0, 0)"
    font: int | str = "FONT_HERSHEY_DUPLEX" if full_device else cv2.FONT_HERSHEY_SIMPLEX
    scale = 2.0 if full_device else 1.0
    thickness = 2
    formatting = "first_name last_name"

    # Preserve file order: the last of font_size and font_scale wins for text.
    for key in fields:
        if key == "background_color":
            background = parse_color(cast(str, fields[key]))
        elif key == "text_color":
            foreground = parse_color(cast(str, fields[key]))
        elif key == "font":
            font_key = cast(str, fields[key])
            if font_key not in FONT_MAP:
                logger.debug(
                    f"Warning: Font '{font_key}' not recognized. Using default font."
                )
            font = FONT_MAP.get(font_key, cv2.FONT_HERSHEY_SIMPLEX)
        elif key == "font_size":
            scale = cast(int, fields[key]) / 20
        elif key == "text_formatting":
            formatting = cast(str, fields[key])
        elif not full_device and key == "font_scale":
            scale = cast(float, fields[key])
        elif not full_device and key == "font_thickness":
            thickness = cast(int, fields[key])
    return background, foreground, font, scale, thickness, formatting


def _name_rectangles(
    fields: _Fields, first: _Rect = (0, 0, 100, 20), last: _Rect = (100, 0, 100, 20)
) -> tuple[_Rect, _Rect]:
    # Match exact keys from iteration, even for malformed non-object profiles.
    keys = tuple(fields)

    def coordinate(key: str, default: int) -> int:
        return cast(int, fields[key]) if key in keys else default

    return (
        (
            coordinate("first_name_x", first[0]),
            coordinate("first_name_y", first[1]),
            coordinate("first_name_width", first[2]),
            coordinate("first_name_height", first[3]),
        ),
        (
            coordinate("last_name_x", last[0]),
            coordinate("last_name_y", last[1]),
            coordinate("last_name_width", last[2]),
            coordinate("last_name_height", last[3]),
        ),
    )


def read_device(device: str) -> tuple[*_Formatting, *_Rect, *_Rect]:
    logger.debug(f"reading device config for {device}")
    # Keep the legacy filename distinct from the per-field readers below.
    with open(str(Path(base_dir) / f"devices{device}.json")) as stream:
        fields: _Fields = json.load(stream)["fields"]
        formatting = _formatting(fields, full_device=True)
        first, last = _name_rectangles(fields)
        return (*formatting, *first, *last)


def read_name_boxes(
    device: str,
    first_name_x: int = 0,
    first_name_y: int = 0,
    first_name_width: int = 100,
    first_name_height: int = 20,
    last_name_x: int = 100,
    last_name_y: int = 0,
    last_name_width: int = 100,
    last_name_height: int = 20,
    parameter: bool = False,
) -> tuple[Box | None, Box | None]:
    logger.debug(f"reading device patient name config for {device}")
    if parameter:
        return None, None

    device_file_path = Path(base_dir) / f"devices/{device}.json"

    with open(str(device_file_path)) as json_parameters:
        logger.debug(f"device file path opened:{device_file_path}")
        first, last = _name_rectangles(
            json.load(json_parameters)["fields"],
            (first_name_x, first_name_y, first_name_width, first_name_height),
            (last_name_x, last_name_y, last_name_width, last_name_height),
        )
        if first == last == (0, 0, 0, 0):
            return None, None
        return make_box_from_device_list(*first), make_box_from_device_list(*last)


def read_background_color(device: str) -> _Color:
    logger.debug(f"reading device background color config for {device}")
    with open(str(Path(base_dir) / f"devices/{device}.json")) as stream:
        fields: _Fields = json.load(stream)["fields"]
        for key in fields:
            if key == "background_color":
                return parse_color(cast(str, fields[key]))
        return "(225, 225, 225)"


def read_text_formatting(device: str) -> _Formatting:
    with open(str(Path(base_dir) / f"devices/{device}.json")) as stream:
        return _formatting(json.load(stream)["fields"], full_device=False)
