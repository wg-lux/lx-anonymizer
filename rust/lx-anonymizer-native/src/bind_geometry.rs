//! Python bindings for the geometry domain (`rust/crates/lx-geometry`): OCR
//! text quality, box geometry, ROI expansion, colour sampling and fuzzy
//! matching. Python facades: `ocr.ocr_frame_tesserocr`,
//! `region_processing.box_operations`, `region_processing.region_detector`
//! and `nlp.fuzzy_matching`. Defaults live in those facades, so no binding
//! here uses `#[pyo3(signature = ...)]`.

use lx_geometry::{ColorImageView, GeometryError, PixelBox};
use numpy::{PyArrayDyn, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::gen_stub_pyfunction;

use crate::capabilities::NativeCapability;
use crate::errors::{NativeError, NativeResult};
use crate::stubs::native_stub;

pub const CAPABILITIES: &[NativeCapability] = &[
    // v2: NFC composition, Python whitespace/letter semantics, loose
    // structured-overlay check, finite confidence required.
    NativeCapability {
        name: "ocr_text",
        contract: "ocr_text_v2",
        legacy_contracts: &["ocr_text_v1"],
    },
    // v2: validated boxes/arrays raise NativeValidationError, expand_roi added,
    // make_box_from_name_native removed.
    NativeCapability {
        name: "roi_box_ops",
        contract: "roi_box_ops_v2",
        legacy_contracts: &["roi_box_ops_v1"],
    },
    // v2: threshold validated, deterministic first-best tie-break, no global
    // rayon pool.
    NativeCapability {
        name: "fuzzy_match",
        contract: "fuzzy_match_v2",
        legacy_contracts: &["parallel_fuzzy_match_v1"],
    },
];

impl From<GeometryError> for NativeError {
    fn from(error: GeometryError) -> Self {
        match error {
            GeometryError::Invariant(_) => NativeError::invariant(error.to_string()),
            GeometryError::InvalidBox { .. }
            | GeometryError::InvalidArgument { .. }
            | GeometryError::InvalidImage(_)
            | GeometryError::EmptyRegion { .. }
            | GeometryError::Overflow(_) => NativeError::validation(error.to_string()),
        }
    }
}

type BoxTuple = (i32, i32, i32, i32);
type OcrTuple = (String, BoxTuple);

fn to_entries(items: Vec<OcrTuple>) -> NativeResult<Vec<lx_geometry::OcrEntry>> {
    items
        .into_iter()
        .map(|(text, bbox)| Ok((text, PixelBox::try_from(bbox)?)))
        .collect()
}

fn from_entries(items: Vec<lx_geometry::OcrEntry>) -> Vec<OcrTuple> {
    items
        .into_iter()
        .map(|(text, bbox)| (text, bbox.as_tuple()))
        .collect()
}

/// Validate a numpy array as a C-contiguous `uint8` `H x W x C` (C >= 3)
/// buffer and run `operation` on a borrowed view. Never copies.
fn with_color_view<R>(
    image: &Bound<'_, PyUntypedArray>,
    operation: impl FnOnce(&ColorImageView<'_>) -> Result<R, GeometryError>,
) -> NativeResult<R> {
    let typed = image.downcast::<PyArrayDyn<u8>>().map_err(|_| {
        NativeError::validation(format!(
            "image must be a numpy uint8 array, got dtype {}",
            image.dtype()
        ))
    })?;
    if !image.is_c_contiguous() {
        return Err(NativeError::validation(
            "image must be C-contiguous; pass numpy.ascontiguousarray(image) explicitly",
        ));
    }
    let readonly = typed
        .try_readonly()
        .map_err(|err| NativeError::validation(format!("image is mutably borrowed: {err}")))?;
    let data = readonly
        .as_slice()
        .map_err(|err| NativeError::invariant(format!("contiguous array has no slice: {err}")))?;
    let view = ColorImageView::new(data, readonly.shape())?;
    Ok(operation(&view)?)
}

// ------------------------------------------------------------------ OCR text

/// NFC-compose and clean OCR text (see `lx_geometry::normalize_ocr_text`).
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn normalize_ocr_text(text: &str) -> NativeResult<String> {
    Ok(lx_geometry::normalize_ocr_text(text)?)
}

/// True when `text` looks like OCR noise; structured overlays never are.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn is_gibberish(text: &str) -> NativeResult<bool> {
    Ok(lx_geometry::is_gibberish(text)?)
}

/// Gibberish score in [0, 1]; higher is worse.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn gibberish_score(text: &str) -> NativeResult<f64> {
    Ok(lx_geometry::gibberish_score(text)?)
}

/// True for times, compact codes, ratios and standalone 4+ digit numbers.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn looks_structured_overlay_text(text: &str) -> NativeResult<bool> {
    Ok(lx_geometry::looks_structured_overlay_text(text)?)
}

/// Sort key `(is_empty, is_gibberish, score, -conf, -len)`; smaller is better.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn candidate_rank(text: &str, conf: f64) -> NativeResult<(u8, u8, f64, f64, i64)> {
    Ok(lx_geometry::candidate_rank(text, conf)?)
}

// ------------------------------------------------------------ fuzzy matching

/// Best Jaro-Winkler candidate `(match or None, ratio)`; ties keep the first.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn fuzzy_match_best(
    py: Python<'_>,
    snippet_text: String,
    candidates: Vec<String>,
    threshold: f64,
) -> NativeResult<(Option<String>, f64)> {
    Ok(py.allow_threads(move || {
        lx_geometry::fuzzy_match_best(&snippet_text, candidates, threshold)
    })?)
}

// ------------------------------------------------------------- box geometry

/// Keep OCR results whose stripped text has at least `min_text_len` chars.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn filter_empty_boxes_native(
    ocr_results: Vec<OcrTuple>,
    min_text_len: i64,
) -> NativeResult<Vec<OcrTuple>> {
    let kept = lx_geometry::filter_empty_boxes(to_entries(ocr_results)?, min_text_len)?;
    Ok(from_entries(kept))
}

/// Merge horizontally adjacent boxes on the same line.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn combine_boxes_native(
    text_with_boxes: Vec<OcrTuple>,
    y_tolerance: i32,
) -> NativeResult<Vec<OcrTuple>> {
    let merged = lx_geometry::combine_boxes(to_entries(text_with_boxes)?, y_tolerance)?;
    Ok(from_entries(merged))
}

/// True when both top-left corners lie within 10 px on each axis.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn close_to_box_native(name_box: BoxTuple, phrase_box: BoxTuple) -> NativeResult<bool> {
    Ok(lx_geometry::close_to_box(
        PixelBox::try_from(name_box)?,
        PixelBox::try_from(phrase_box)?,
    ))
}

/// `(x, y, w, h)` to `(x1, y1, x2, y2)`.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn make_box_from_device_list_native(x: i32, y: i32, w: i32, h: i32) -> NativeResult<BoxTuple> {
    Ok(lx_geometry::make_box_from_device_list(x, y, w, h)?.as_tuple())
}

/// First same-line box far enough right of `phrase_box`, or a new one.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn find_or_create_close_box_native(
    phrase_box: BoxTuple,
    boxes: Vec<BoxTuple>,
    image_width: i32,
    min_offset: i32,
) -> NativeResult<BoxTuple> {
    let boxes = boxes
        .into_iter()
        .map(PixelBox::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(lx_geometry::find_or_create_close_box(
        PixelBox::try_from(phrase_box)?,
        &boxes,
        image_width,
        min_offset,
    )?)
}

/// Grow a box by `expansion` px per side, clamped to the image.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn expand_roi(
    start_x: i32,
    start_y: i32,
    end_x: i32,
    end_y: i32,
    expansion: i32,
    image_height: i32,
    image_width: i32,
) -> NativeResult<BoxTuple> {
    Ok(lx_geometry::expand_roi(
        PixelBox::new(start_x, start_y, end_x, end_y)?,
        expansion,
        image_height,
        image_width,
    )?)
}

// ------------------------------------------------------------ pixel sampling

native_stub! {
    name: "get_dominant_color_native",
    signature: "image: numpy.typing.NDArray[numpy.uint8], box_region: tuple[int, int, int, int] | None",
    returns: "tuple[int, int, int]",
    imports: ["numpy", "numpy.typing"],
    doc: "Truncated mean of the first three channels of a C-contiguous uint8 HxWxC (C >= 3) image,\nover `box_region` clamped to the image or the whole image for None.\nRaises NativeValidationError for other arrays or an empty region.",
}
#[pyfunction]
#[pyo3(signature = (image, box_region))]
fn get_dominant_color_native(
    image: &Bound<'_, PyUntypedArray>,
    box_region: Option<BoxTuple>,
) -> NativeResult<(u8, u8, u8)> {
    let region = box_region.map(PixelBox::try_from).transpose()?;
    with_color_view(image, |view| view.mean_color(region))
}

native_stub! {
    name: "extend_boxes_if_needed_native",
    signature: "image: numpy.typing.NDArray[numpy.uint8], boxes: typing.Sequence[tuple[int, int, int, int]], extension_margin: int, color_threshold: float",
    returns: "list[tuple[int, int, int, int]]",
    imports: ["numpy", "numpy.typing", "typing"],
    doc: "Grow each box towards neighbouring strips whose mean colour differs by more than\n`color_threshold`. Same image requirements as get_dominant_color_native.",
}
#[pyfunction]
fn extend_boxes_if_needed_native(
    image: &Bound<'_, PyUntypedArray>,
    boxes: Vec<BoxTuple>,
    extension_margin: i32,
    color_threshold: f64,
) -> NativeResult<Vec<BoxTuple>> {
    let boxes = boxes
        .into_iter()
        .map(PixelBox::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    let extended = with_color_view(image, |view| {
        lx_geometry::extend_boxes_if_needed(view, &boxes, extension_margin, color_threshold)
    })?;
    Ok(extended.into_iter().map(PixelBox::as_tuple).collect())
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(normalize_ocr_text, module)?)?;
    module.add_function(wrap_pyfunction!(is_gibberish, module)?)?;
    module.add_function(wrap_pyfunction!(gibberish_score, module)?)?;
    module.add_function(wrap_pyfunction!(looks_structured_overlay_text, module)?)?;
    module.add_function(wrap_pyfunction!(candidate_rank, module)?)?;
    module.add_function(wrap_pyfunction!(fuzzy_match_best, module)?)?;
    module.add_function(wrap_pyfunction!(filter_empty_boxes_native, module)?)?;
    module.add_function(wrap_pyfunction!(combine_boxes_native, module)?)?;
    module.add_function(wrap_pyfunction!(close_to_box_native, module)?)?;
    module.add_function(wrap_pyfunction!(make_box_from_device_list_native, module)?)?;
    module.add_function(wrap_pyfunction!(find_or_create_close_box_native, module)?)?;
    module.add_function(wrap_pyfunction!(expand_roi, module)?)?;
    module.add_function(wrap_pyfunction!(get_dominant_color_native, module)?)?;
    module.add_function(wrap_pyfunction!(extend_boxes_if_needed_native, module)?)?;
    Ok(())
}
