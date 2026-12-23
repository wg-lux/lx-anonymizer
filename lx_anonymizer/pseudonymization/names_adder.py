import ast
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from string import ascii_letters, digits
from typing import Literal, Optional, cast

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lx_anonymizer.runtime_types import Box as Box
from lx_anonymizer.runtime_types import ImageArray as ImageArray
from lx_anonymizer.setup.custom_logger import get_logger
from lx_anonymizer.setup.device_reader import read_device, read_text_formatting
from lx_anonymizer.setup.directory_setup import create_temp_directory

logger = get_logger(__name__)

RGBColor = tuple[int, int, int]
FontSource = str | int
PilFont = ImageFont.ImageFont | ImageFont.FreeTypeFont
TextFormattingConfig = tuple[object, object, FontSource, float, int, str]
DeviceConfig = tuple[*TextFormattingConfig, *Box, *Box]

# Create or read temporary directory
temp_dir, base_dir, csv_dir = create_temp_directory(Path.cwd())


def numpy_to_pil(np_img_bgr: ImageArray) -> Image.Image:
    """
    Convert an OpenCV-style (BGR) NumPy array to a Pillow (RGB) Image.
    """
    return Image.fromarray(np_img_bgr[:, :, ::-1])  # flip BGR -> RGB


def pil_to_numpy(pil_img: Image.Image) -> ImageArray:
    """
    Convert a Pillow (RGB) Image to an OpenCV-style (BGR) NumPy array.
    """
    return cast(ImageArray, np.array(pil_img)[:, :, ::-1])  # flip RGB -> BGR


def _parse_rgb_color(value: object) -> RGBColor:
    parsed = cast(object, ast.literal_eval(value)) if isinstance(value, str) else value
    if not isinstance(parsed, Sequence):
        raise ValueError("Invalid RGB color format. Expected three values.")
    parsed_seq = cast(Sequence[object], parsed)
    if len(parsed_seq) != 3:
        raise ValueError("Invalid RGB color format. Expected three values.")
    red, green, blue = cast(tuple[int, int, int], tuple(parsed_seq))
    return (int(red), int(green), int(blue))


def load_font(font_or_path: FontSource | None, font_size: int = 40) -> PilFont:
    """
    Try loading a TTF font if given a path;
    if 'font_or_path' is already an int (like cv2.FONT_HERSHEY_SIMPLEX),
    or if loading fails, fallback to a default Pillow font.
    """
    if isinstance(font_or_path, str):
        try:
            return ImageFont.truetype(font_or_path, font_size)
        except Exception:
            logger.warning(
                f"Could not load TTF font at '{font_or_path}'. Falling back to Pillow default."
            )
            return ImageFont.load_default()
    else:
        # If user passed in e.g. cv2.FONT_HERSHEY_SIMPLEX, just use default
        return ImageFont.load_default()


def upscale_image(image: ImageArray, scale_factor: int = 2) -> ImageArray:
    """
    Upscale an image by the given factor using Pillow's resampling.
    """
    pil_img = Image.fromarray(image)  # This image is already RGB or BGR?
    width, height = pil_img.size
    new_width = width * scale_factor
    new_height = height * scale_factor
    pil_img = pil_img.resize((new_width, new_height), resample=Image.Resampling.BICUBIC)
    return cast(ImageArray, np.array(pil_img))  # Return as NumPy array (RGB)


def compute_uniform_font_scale(
    text1: str,
    text2: str,
    font: FontSource | None,
    box1: Box,
    box2: Box,
    font_thickness: int,
) -> int:
    """
    Dummy function for Pillow usage. In OpenCV you used `cv2.getTextSize` to gauge scale.
    Here we won't do actual 'scaling' changes. We can approximate by stepping down in 0.1 increments
    and checking if it fits using Pillow’s text metrics.
    """
    (startX1, startY1, endX1, endY1) = box1
    (startX2, startY2, endX2, endY2) = box2

    width1 = endX1 - startX1
    height1 = endY1 - startY1
    width2 = endX2 - startX2
    height2 = endY2 - startY2

    # Pillow 'font_thickness' doesn't directly matter. We'll approximate with a stepping approach.
    font_size = 100  # start high
    while font_size > 5:
        pil_font = load_font(font, font_size)
        # measure text1
        w1, h1 = measure_text_size_pil(text1, pil_font)
        # measure text2
        w2, h2 = measure_text_size_pil(text2, pil_font)
        if w1 <= width1 and h1 <= height1 and w2 <= width2 and h2 <= height2:
            # We'll interpret "font_scale" as the final "font_size" for usage
            return font_size
        font_size -= 5

    return 10  # some small fallback


def measure_text_size_pil(text: str, font: PilFont) -> tuple[int, int]:
    """
    Returns (width, height) of `text` using Pillow's textbbox.
    """
    dummy_img = Image.new("RGB", (1, 1))
    draw = ImageDraw.Draw(dummy_img)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    return int(right - left), int(bottom - top)


def format_name(name: str, format_string: str) -> str:
    names = name.split()
    if len(names) < 2:
        return name
    return format_string.replace("first_name", names[0]).replace(
        "last_name", " ".join(names[1:])
    )


def validate_coordinates(coords: object) -> None:
    if not isinstance(coords, tuple) or len(cast(tuple[object, ...], coords)) != 4:
        message = "Invalid coordinates format. Expected a tuple of four elements."
        logger.error(message)
        raise ValueError(message)
    if not all(
        isinstance(coord, int) and coord >= 0
        for coord in cast(tuple[object, ...], coords)
    ):
        message = "Coordinates must be non-negative integers."
        logger.error(message)
        raise ValueError(message)


def _draw_name(
    text: str,
    font: FontSource | None,
    font_scale: float,
    font_color: RGBColor,
    background_color: RGBColor,
    first: Box,
    last: Box,
    line_spacing: int,
    layout: Literal["stacked", "inline", "free"],
) -> ImageArray:
    validate_coordinates(first)
    validate_coordinates(last)
    # Device coordinates carry width and height, not opposite corners.
    width = max(first[2], last[2])
    if layout == "stacked":
        size = (width + 20, first[3] + last[3] + line_spacing + 10)
        x = 10
    else:
        size = (width + 10, max(first[3], last[3]) + 10)
        x = 5

    image = Image.new("RGB", size, color=background_color)
    draw = ImageDraw.Draw(image)
    pil_font = load_font(font, int(font_scale if font_scale > 2 else font_scale * 30))
    names = text.split("\n", 2)
    first_name = names[0]
    last_name = names[1] if len(names) > 1 else ""
    # Free text uses independent vertical positions for the two names.
    first_y = first[3] if layout == "free" else x + first[3]
    last_y = last[3] + line_spacing + (0 if layout == "free" else first_y)
    draw.text((x, first_y), first_name, fill=font_color, font=pil_font)
    if last_name:
        draw.text((x, last_y), last_name, fill=font_color, font=pil_font)
    return cast(ImageArray, np.array(image))


def draw_text_with_line_break(
    text: str,
    font: FontSource | None,
    font_scale: float,
    font_color: RGBColor,
    font_thickness: int,
    background_color: RGBColor,
    first_name_coords: Box,
    last_name_coords: Box,
    line_spacing: int = 20,
) -> ImageArray:
    return _draw_name(
        text,
        font,
        font_scale,
        font_color,
        background_color,
        first_name_coords,
        last_name_coords,
        line_spacing,
        "stacked",
    )


def draw_text_without_line_break(
    text: str,
    font: FontSource | None,
    font_scale: float,
    font_color: RGBColor,
    font_thickness: int,
    background_color: RGBColor,
    first_name_coords: Box,
    last_name_coords: Box,
    line_spacing: int,
) -> ImageArray:
    return _draw_name(
        text,
        font,
        font_scale,
        font_color,
        background_color,
        first_name_coords,
        last_name_coords,
        line_spacing,
        "inline",
    )


def draw_free_text(
    text: str,
    font: FontSource | None,
    font_scale: float,
    font_color: RGBColor,
    font_thickness: int,
    background_color: RGBColor,
    first_name_coords: Box,
    last_name_coords: Box,
    line_spacing: int,
) -> ImageArray:
    return _draw_name(
        text,
        font,
        font_scale,
        font_color,
        background_color,
        first_name_coords,
        last_name_coords,
        line_spacing,
        "free",
    )


def add_device_name_to_image(
    name: str,
    gender_par: str,
    device: Optional[str] = None,
    font: Optional[str] = None,
    font_size: int = 100,
    background_color: tuple[int, int, int] = (0, 0, 0),
    font_color: RGBColor = (255, 255, 255),
    text_formatting: str | None = None,
    line_spacing: int = 40,
    font_scale: float = 1,
    font_thickness: int = 1,
) -> Path:
    try:
        if device is None:
            raise ValueError("device is required for device-specific rendering")
        raw_device_config = cast(object | None, read_device(device))
        if raw_device_config is None:
            logger.error(f"No configuration found for device: {device}")
            raise ValueError(f"No configuration found for device: {device}")
        device_config = cast(DeviceConfig, raw_device_config)

        background, foreground, configured_font, font_scale, _, text_formatting = (
            device_config[:6]
        )
        background_color = _parse_rgb_color(background)
        font_color = _parse_rgb_color(foreground)
        if isinstance(configured_font, str) and configured_font:
            font = configured_font
        first_name_coords = device_config[6:10]
        last_name_coords = device_config[10:]
    except (FileNotFoundError, KeyError, ValueError) as e:
        logger.error(
            f"Error reading device configuration: {e}. Using default parameters."
        )
        background_color = (0, 0, 0)
        font_color = (255, 255, 255)
        font = None
        font_scale = 1
        text_formatting = "first_name last_name"
        first_name_coords = (50, 50, 200, 50)
        last_name_coords = (50, 110, 200, 50)

    if font is None:
        font = "arial.ttf"  # fallback

    formatted_name = format_name(name, text_formatting or "first_name last_name")
    render = (
        draw_text_with_line_break
        if "\n" in formatted_name
        else draw_text_without_line_break
    )
    text_img = render(
        formatted_name,
        font,
        font_scale,
        font_color,
        1,
        background_color,
        first_name_coords,
        last_name_coords,
        line_spacing,
    )
    output_image_path = _save_name_image(text_img, gender_par, short_id=True)
    logger.debug(
        f"Temporary name image from device config saved to {output_image_path}"
    )
    return output_image_path


def draw_text_to_fit(
    text: str,
    font: FontSource | None,
    box: Box,
    font_color: RGBColor,
    font_thickness: int,
    background_color: RGBColor,
) -> tuple[ImageArray, int]:
    """
    Reimplementation with Pillow. Returns (np_array_rgb, font_scale_used).
    We'll guess a 'font_size' by stepping downward until it fits.
    """
    (startX, startY, endX, endY) = box
    box_width = endX - startX
    box_height = endY - startY

    # We'll do a stepping approach to find max font_size
    max_possible_size = 100
    best_font_size = 10
    for size in range(max_possible_size, 5, -2):
        test_font = load_font(font, size)
        w, h = measure_text_size_pil(text, test_font)
        if w <= box_width and h <= box_height:
            best_font_size = size
            break

    # Now draw with best_font_size
    pil_img = Image.new("RGB", (box_width, box_height), color=background_color)
    draw = ImageDraw.Draw(pil_img)
    final_font = load_font(font, best_font_size)
    w, h = measure_text_size_pil(text, final_font)

    # center
    x = (box_width - w) // 2
    y = (box_height - h) // 2
    draw.text((x, y), text, fill=font_color, font=final_font)

    # Return as NumPy array
    return cast(ImageArray, np.array(pil_img)), best_font_size


# Keep letter size table for consistency, even though we rely on Pillow
LETTER_SIZE_TABLE: dict[str, tuple[int, int]] = {
    char: (10, 20) for char in ascii_letters + " " + digits
}
LETTER_SIZE_TABLE.update(dict.fromkeys("fijltIJ 1", (5, 20)))
LETTER_SIZE_TABLE.update(dict.fromkeys("mwMW", (15, 20)))


def calculate_text_size(
    text: str, font_scale: float, font_thickness: int
) -> tuple[int, int]:
    """
    This is the old function name. We'll just measure using Pillow's approach with a 'default' font size.
    The letter table is no longer crucial if using Pillow directly.
    """
    # We'll pick an approximate base size
    test_font = ImageFont.load_default()  # or load_font("arial.ttf", base_font_size)
    w, h = measure_text_size_pil(text, test_font)
    logger.debug(f"Text size calculated by PIL approach: ({w}, {h})")
    return w, h


def enlarge_box(
    box: Box, required_width: int, required_height: int, padding: int = 10
) -> Box:
    startX, startY, endX, endY = box
    current_width = endX - startX
    current_height = endY - startY

    new_width = max(current_width, required_width + 2 * padding)
    new_height = max(current_height, required_height + 2 * padding)

    new_startX = startX - (new_width - current_width) // 2
    new_startY = startY - (new_height - current_height) // 2
    new_endX = new_startX + new_width
    new_endY = new_startY + new_height

    logger.debug(
        f"Changed box coordinates from ({startX}, {startY}, {endX}, {endY}) to ({new_startX}, {new_startY}, {new_endX}, {new_endY})"
    )
    return new_startX, new_startY, new_endX, new_endY


def draw_text_centered(
    text: str,
    font: FontSource | None,
    font_scale: float,
    font_color: RGBColor,
    font_thickness: int,
    background_color: RGBColor,
    box: Box,
    padding: int = 10,
) -> ImageArray:
    """
    Pillow version of the center-draw.
    We'll create a new image with size at least 'box' plus any needed expansions.
    Returns a NumPy array (RGB).
    """
    text_width, text_height = calculate_text_size(text, font_scale, font_thickness)
    startX, startY, endX, endY = enlarge_box(box, text_width, text_height, padding)
    box_width = endX - startX
    box_height = endY - startY

    pil_img = Image.new("RGB", (box_width, box_height), color=background_color)
    draw = ImageDraw.Draw(pil_img)

    # interpret font_scale as a font size
    final_font_size = int(font_scale if font_scale > 2 else font_scale * 30)
    pil_font = load_font(font, final_font_size)

    x = (box_width - text_width) // 2
    y = (box_height - text_height) // 2

    draw.text((x, y), text, fill=font_color, font=pil_font)
    logger.debug(
        f"Text drawn centrally: ({text_width}x{text_height}), position=({x},{y}), scale={font_scale}"
    )

    return cast(ImageArray, np.array(pil_img))  # RGB


def hconcat_resize_min_with_spacing(
    im_list: list[ImageArray],
    spacing: int = 10,
    interpolation: int = cv2.INTER_CUBIC,
) -> ImageArray:
    """
    This is specific to OpenCV usage. We'll keep it as is,
    just ensure 'im' is a NumPy array in BGR or RGB.
    """
    h_min = min(im.shape[0] for im in im_list)
    im_list_resize: list[ImageArray] = []
    for im in im_list:
        # scale to h_min
        w = int(im.shape[1] * h_min / im.shape[0])
        resized = cv2.resize(im, (w, h_min), interpolation=interpolation)
        im_list_resize.append(resized)

    total_width = (
        sum(img.shape[1] for img in im_list_resize)
        + (len(im_list_resize) - 1) * spacing
    )
    result_image = cast(
        ImageArray, np.full((h_min, total_width, 3), 255, dtype=np.uint8)
    )

    current_x = 0
    for image in im_list_resize:
        result_image[:, current_x : current_x + image.shape[1]] = image
        current_x += image.shape[1] + spacing

    return result_image


def _save_name_image(image: ImageArray, gender: str, *, short_id: bool) -> Path:
    unique_id = str(uuid.uuid4())
    if short_id:
        unique_id = unique_id[:8]
    path = Path(temp_dir) / f"{gender}_{int(time.time())}_{unique_id}.png"
    cv2.imwrite(str(path), image[:, :, ::-1])  # Pillow RGB to OpenCV BGR
    return path


def add_name_to_image(
    first_name: str,
    last_name: str,
    gender_par: str,
    first_name_box: Box,
    last_name_box: Box,
    device: str | None = None,
    font: FontSource | None = None,
    font_size: int = 100,
    background_color: str | RGBColor = "(255, 255, 255)",
    font_color: str | RGBColor = "(0, 0, 0)",
    text_formatting: str = "first_name last_name",
    line_spacing: int = 40,
    font_scale: float = 1,
    font_thickness: int = 1,
) -> Path:
    logger.info(f"Adding name to image: {first_name} {last_name}")

    try:
        device_name = device if device is not None else "default"
        config = cast(TextFormattingConfig | None, read_text_formatting(device_name))
        if config is None:
            raise ValueError(
                f"No text formatting configuration found for device: {device}"
            )

        (
            background_color_raw,
            font_color_raw,
            font_path,
            _font_scale_cfg,
            _font_thickness_cfg,
            _text_formatting_cfg,
        ) = config
        background_color = _parse_rgb_color(background_color_raw)
        font_color = _parse_rgb_color(font_color_raw)
        font = font_path or font  # override
        font_thickness = 1
    except (FileNotFoundError, KeyError, ValueError) as e:
        logger.debug(
            f"Error reading device configuration: {e}. Using default parameters."
        )
        background_color = (255, 255, 255)
        font_color = (0, 0, 0)
        font = "arial.ttf"
        font_thickness = 1

    standard_height = max(
        first_name_box[3] - first_name_box[1], last_name_box[3] - last_name_box[1]
    )
    fixed_spacing = 5

    def render_name(text: str, box: Box) -> ImageArray:
        x, y, right = box[:3]
        image, _ = draw_text_to_fit(
            text,
            font,
            (x, y, right, y + standard_height),
            font_color,
            font_thickness,
            background_color,
        )
        return image

    text_img_fn = render_name(first_name, first_name_box)
    text_img_ln = render_name(last_name, last_name_box)

    total_width = text_img_fn.shape[1] + fixed_spacing + text_img_ln.shape[1]
    final_img = cast(
        ImageArray,
        np.full((standard_height, total_width, 3), background_color, dtype=np.uint8),
    )

    # Place first name
    final_img[:, : text_img_fn.shape[1]] = cv2.resize(
        text_img_fn, (text_img_fn.shape[1], standard_height)
    )
    # Place last name after spacing
    start_x = text_img_fn.shape[1] + fixed_spacing
    final_img[:, start_x : start_x + text_img_ln.shape[1]] = cv2.resize(
        text_img_ln, (text_img_ln.shape[1], standard_height)
    )

    output_image_path = _save_name_image(final_img, gender_par, short_id=False)
    logger.debug(f"Name added to image. Image saved to {output_image_path}")
    logger.info(f"Image saved to {output_image_path}")
    return output_image_path


def add_full_name_to_image(
    name: str,
    gender_par: str,
    box: Box,
    font: FontSource | None = None,
    font_size: int = 100,
    background_color: RGBColor = (0, 0, 0),
    font_color: RGBColor = (255, 255, 255),
    font_scale: float = 1,
    font_thickness: int = 1,
) -> Path:
    """
    Pillow-based reimplementation of add_full_name_to_image.
    """
    StartX, _StartY, EndX, _EndY = box
    box_width = EndX - StartX

    if font is None:
        font = "arial.ttf"

    text_img, _actual_scale = draw_text_to_fit(
        name, font, box, font_color, font_thickness, background_color
    )

    # If the text overflows, enlarge
    pil_font = load_font(font, 30)  # approximate
    w, _h = measure_text_size_pil(name, pil_font)
    if w > box_width:
        new_width = int(w) + 20
        bigger = cast(
            ImageArray,
            np.full(
                (text_img.shape[0], new_width, 3), background_color, dtype=np.uint8
            ),
        )
        bigger[:, : text_img.shape[1]] = text_img
        text_img = bigger

    output_image_path = _save_name_image(text_img, gender_par, short_id=True)
    logger.info(f"Image saved to {output_image_path}")
    return output_image_path
