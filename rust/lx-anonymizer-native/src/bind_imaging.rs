//! Typed NumPy boundaries for imaging kernels. Borrowed views stay under the GIL.

#![allow(
    clippy::useless_conversion,
    reason = "PyO3 0.22 emits an identity conversion for PyResult wrappers"
)]

use lx_imaging::{
    east,
    error::ImagingError,
    fill,
    frame::FrameView,
    ocr_roi, phi_rows,
    region_merge::{self, RegionBox, SplitAxis},
    roi::{self as roi_normalization, NormalizedRoi, RoiScalar},
    screening, sticker,
};
use numpy::ndarray::Dimension;
use numpy::{
    Element, IntoPyArray, Ix1, Ix2, Ix3, Ix4, IxDyn, PyArray, PyArray2, PyArray3, PyArrayMethods,
    PyReadonlyArray, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::{
    exceptions::PyOverflowError,
    prelude::*,
    types::{PyBool, PyFloat, PyInt, PyString},
};

#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::gen_stub_pyfunction;

use crate::{
    capabilities::NativeCapability,
    errors::{NativeError, NativeResult},
    stubs::native_stub,
};

pub const CAPABILITIES: &[NativeCapability] = &[
    NativeCapability {
        name: "detector_postprocessing",
        contract: "detector_postprocessing_v1",
        legacy_contracts: &[],
    },
    NativeCapability {
        name: "imaging_geometry",
        contract: "imaging_geometry_v1",
        legacy_contracts: &[],
    },
    NativeCapability {
        name: "frame_pixel_analysis",
        contract: "frame_pixel_analysis_v1",
        legacy_contracts: &[],
    },
    NativeCapability {
        name: "pixel_box_redaction",
        contract: "pixel_box_redaction_v1",
        legacy_contracts: &[],
    },
];

impl From<ImagingError> for NativeError {
    fn from(error: ImagingError) -> Self {
        Self::validation(error.to_string())
    }
}

fn read_array<'py, T: Element, D: Dimension>(
    array: &Bound<'py, PyUntypedArray>,
) -> NativeResult<PyReadonlyArray<'py, T, D>> {
    array
        .downcast::<PyArray<T, D>>()
        .map_err(|_| NativeError::validation("unexpected image dtype or dimensions"))?
        .try_readonly()
        .map_err(|_| NativeError::validation("image is already mutably borrowed"))
}

type Roi = (i64, i64, i64, i64);

fn roi((x, y, width, height): Roi) -> NormalizedRoi {
    NormalizedRoi {
        x,
        y,
        width,
        height,
    }
}

fn read_bgr<'py>(
    frame: &Bound<'py, PyUntypedArray>,
) -> NativeResult<PyReadonlyArray<'py, u8, Ix3>> {
    read_array(frame).map_err(|_| NativeError::validation("expected a uint8 BGR frame"))
}

fn with_frame<T>(
    frame: &Bound<'_, PyUntypedArray>,
    operation: impl FnOnce(FrameView<'_>) -> NativeResult<T>,
) -> NativeResult<T> {
    if frame.ndim() == 2 {
        let gray = read_array::<u8, Ix2>(frame)?;
        operation(FrameView::gray(gray.as_array()))
    } else {
        let bgr = read_array::<u8, Ix3>(frame)?;
        operation(FrameView::bgr(bgr.as_array())?)
    }
}

native_stub! {
    name: "white_mask_native", signature: "frame: numpy.ndarray",
    returns: "numpy.typing.NDArray[numpy.uint8]", imports: ["numpy", "numpy.typing"],
    doc: "Threshold uint8 grayscale or BGR pixels for sticker detection.",
}
#[pyfunction]
fn white_mask_native<'py>(
    py: Python<'py>,
    frame: &Bound<'py, PyUntypedArray>,
) -> NativeResult<Bound<'py, PyArray2<u8>>> {
    let mask = with_frame(frame, |view| Ok(sticker::white_mask(&view)?))?;
    let shape = (mask.height(), mask.width());
    let array = numpy::ndarray::Array2::from_shape_vec(shape, mask.into_vec())
        .map_err(|_| NativeError::invariant("invalid mask layout"))?;
    Ok(array.into_pyarray_bound(py))
}

native_stub! {
    name: "score_sticker_native", signature: "frame: numpy.ndarray, region: tuple[int, int, int, int]",
    returns: "tuple[int, int, int]", imports: ["numpy"],
    doc: "Return paper, enclosed-print and ROI pixel counts.",
}
#[pyfunction]
fn score_sticker_native(
    frame: &Bound<'_, PyUntypedArray>,
    region: Roi,
) -> NativeResult<(u64, u64, u64)> {
    with_frame(frame, |view| {
        let score = sticker::score_sticker(&view, &roi(region))?;
        Ok((
            score.largest_region_pixels(),
            score.print_pixels(),
            score.roi_pixels(),
        ))
    })
}

native_stub! {
    name: "mucosa_fraction_native", signature: "frame: numpy.ndarray, region: tuple[int, int, int, int]",
    returns: "float", imports: ["numpy"],
    doc: "Measure saturated red and pink pixels in a BGR ROI.",
}
#[pyfunction]
fn mucosa_fraction_native(frame: &Bound<'_, PyUntypedArray>, region: Roi) -> NativeResult<f64> {
    let frame = read_bgr(frame)?;
    Ok(screening::mucosa_fraction(frame.as_array(), &roi(region))?)
}

native_stub! {
    name: "overlay_pixels_native", signature: "frame: numpy.ndarray, region: tuple[int, int, int, int]",
    returns: "numpy.typing.NDArray[numpy.uint8]", imports: ["numpy", "numpy.typing"],
    doc: "Extract overlay pixels outside the endoscope ROI.",
}
#[pyfunction]
fn overlay_pixels_native<'py>(
    py: Python<'py>,
    frame: &Bound<'py, PyUntypedArray>,
    region: Roi,
) -> NativeResult<Bound<'py, PyArray2<u8>>> {
    let frame = read_bgr(frame)?;
    Ok(screening::overlay_pixels(frame.as_array(), &roi(region))?.into_pyarray_bound(py))
}

native_stub! {
    name: "overlay_changed_native", signature: "reference: numpy.ndarray, current: numpy.ndarray",
    returns: "bool", imports: ["numpy"],
    doc: "Compare two uint8 BGR overlay buffers.",
}
#[pyfunction]
fn overlay_changed_native(
    reference: &Bound<'_, PyUntypedArray>,
    current: &Bound<'_, PyUntypedArray>,
) -> NativeResult<bool> {
    let reference = read_array::<u8, Ix2>(reference)?;
    let current = read_array::<u8, Ix2>(current)?;
    Ok(screening::overlay_changed(
        reference.as_array(),
        current.as_array(),
    ))
}

type PreviousOverlay<'py> = (Vec<usize>, Bound<'py, PyUntypedArray>, i64);
type ScreenResult<'py> = (&'static str, bool, Bound<'py, PyArray2<u8>>);

native_stub! {
    name: "screen_frame_native",
    signature: "frame: numpy.ndarray, region: tuple[int, int, int, int], sticker: bool, reference: tuple[typing.Sequence[int], numpy.ndarray, int] | None, max_reuse: int",
    returns: "tuple[str, bool, numpy.typing.NDArray[numpy.uint8]]", imports: ["numpy", "numpy.typing", "typing"],
    doc: "Screen a frame and return its OCR decision and overlay.",
}
#[pyfunction]
#[pyo3(signature = (frame, region, sticker, reference, max_reuse))]
fn screen_frame_native<'py>(
    py: Python<'py>,
    frame: &Bound<'py, PyUntypedArray>,
    region: Roi,
    sticker: bool,
    reference: Option<PreviousOverlay<'py>>,
    max_reuse: i64,
) -> NativeResult<ScreenResult<'py>> {
    let frame = read_bgr(frame)?;
    let previous = reference
        .as_ref()
        .map(|(_, pixels, _)| read_array::<u8, Ix2>(pixels))
        .transpose()?;
    let reference =
        reference
            .as_ref()
            .zip(previous.as_ref())
            .map(
                |((shape, _, frames_since_ocr), pixels)| screening::ScreenReference {
                    frame_shape: shape,
                    overlay_pixels: pixels.as_array(),
                    frames_since_ocr: *frames_since_ocr,
                },
            );
    let decision = screening::screen_frame(
        frame.as_array(),
        &roi(region),
        sticker,
        reference.as_ref(),
        max_reuse,
    )?;
    Ok((
        decision.reason.as_str(),
        decision.clean_inside,
        decision.overlay_pixels.into_pyarray_bound(py),
    ))
}

native_stub! {
    name: "fill_boxes_native",
    signature: "image: numpy.ndarray, boxes: typing.Sequence[tuple[int, int, int, int]], fill_value: int | float",
    returns: "numpy.ndarray",
    imports: ["numpy", "numpy.typing", "typing"],
    doc: "Return a filled copy of a grayscale or channel-last pixel buffer.",
}
#[pyfunction]
fn fill_boxes_native<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyUntypedArray>,
    boxes: Vec<fill::PixelBox>,
    fill_value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyUntypedArray>> {
    let value = if fill_value.is_instance_of::<PyInt>() {
        fill::FillValue::Int(fill_value.extract()?)
    } else {
        fill::FillValue::Float(fill_value.extract()?)
    };
    macro_rules! fill_dtype {
        ($element:ty) => {
            if let Ok(typed) = image.downcast::<PyArray<$element, IxDyn>>() {
                let source = typed
                    .try_readonly()
                    .map_err(|_| NativeError::validation("image is already mutably borrowed"))?;
                let result =
                    fill::fill_boxes(source.as_array(), &boxes, value).map_err(|error| {
                        if matches!(error, ImagingError::Overflow(_)) {
                            PyOverflowError::new_err(error.to_string())
                        } else {
                            NativeError::from(error).into()
                        }
                    })?;
                return Ok(result.into_pyarray_bound(py).into_any().downcast_into()?);
            }
        };
    }
    fill_dtype!(u8);
    fill_dtype!(u16);
    fill_dtype!(i16);
    fill_dtype!(f32);
    fill_dtype!(u32);
    fill_dtype!(i32);
    fill_dtype!(f64);
    fill_dtype!(i8);
    fill_dtype!(u64);
    fill_dtype!(i64);
    fill_dtype!(bool);
    Err(NativeError::validation("unsupported image dtype").into())
}

native_stub! {
    name: "fill_detector_regions_native",
    signature: "frame: numpy.ndarray, regions: typing.Sequence[tuple[int, int, int, int]]",
    returns: "int", imports: ["numpy", "typing"],
    doc: "Black out valid detector boxes in a writable uint8 BGR frame.",
}
#[pyfunction]
fn fill_detector_regions_native(
    frame: &Bound<'_, PyUntypedArray>,
    regions: Vec<fill::PixelBox>,
) -> NativeResult<usize> {
    let mut frame = frame
        .downcast::<PyArray3<u8>>()
        .map_err(|_| NativeError::validation("expected a uint8 BGR frame"))?
        .try_readwrite()
        .map_err(|_| NativeError::validation("frame must be writable and exclusively borrowed"))?;
    if frame.shape().last() != Some(&3) || !frame.is_c_contiguous() {
        return Err(NativeError::validation("expected a contiguous BGR frame"));
    }
    Ok(fill::fill_detector_regions(frame.as_array_mut(), &regions))
}

fn roi_scalar(value: &Bound<'_, PyAny>) -> PyResult<RoiScalar> {
    Ok(if value.is_none() {
        RoiScalar::Null
    } else if value.is_instance_of::<PyBool>() {
        RoiScalar::Bool(value.extract()?)
    } else if value.is_instance_of::<PyInt>() {
        match value.extract::<i64>() {
            Ok(number) => RoiScalar::Int(number),
            Err(error) if error.is_instance_of::<PyOverflowError>(value.py()) => RoiScalar::HugeInt,
            Err(error) => return Err(error),
        }
    } else if value.is_instance_of::<PyFloat>() {
        RoiScalar::Float(value.extract()?)
    } else if value.is_instance_of::<PyString>() {
        RoiScalar::Str(value.extract()?)
    } else {
        RoiScalar::Other
    })
}

native_stub! {
    name: "normalize_roi_native", signature: "entries: typing.Sequence[tuple[str, object]]",
    returns: "tuple[int, int, int, int] | typing.Literal[\"empty\", \"missing\", \"invalid\"]", imports: ["typing"],
    doc: "Normalize a mapping's ROI aliases and validated coordinates.",
}
#[pyfunction]
fn normalize_roi_native(
    py: Python<'_>,
    entries: Vec<(String, Bound<'_, PyAny>)>,
) -> PyResult<PyObject> {
    let entries = entries
        .into_iter()
        .map(|(key, value)| Ok((key, roi_scalar(&value)?)))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(match roi_normalization::normalize_roi(&entries) {
        Ok(region) => (region.x, region.y, region.width, region.height).into_py(py),
        Err(roi_normalization::RoiRejection::Empty) => "empty".into_py(py),
        Err(roi_normalization::RoiRejection::MissingKeys(_)) => "missing".into_py(py),
        Err(roi_normalization::RoiRejection::Invalid { .. }) => "invalid".into_py(py),
    })
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn region_enclosing_box(boxes: Vec<RegionBox>) -> RegionBox {
    region_merge::enclosing_box(&boxes)
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn region_bounding_box_xywh(boxes: Vec<RegionBox>) -> NativeResult<RegionBox> {
    let corners = boxes
        .into_iter()
        .map(|(x, y, w, h)| {
            let end = || NativeError::validation("box coordinates overflow");
            Ok((
                x,
                y,
                x.checked_add(w).ok_or_else(end)?,
                y.checked_add(h).ok_or_else(end)?,
            ))
        })
        .collect::<NativeResult<Vec<_>>>()?;
    Ok(region_merge::enclosing_box(&corners))
}

native_stub! {
    name: "region_split_recursive",
    signature: "boxes: typing.Sequence[tuple[int, int, int, int]], axis: str, gap_threshold: int | None, merge_distance: int, depth: int, max_depth: int",
    returns: "list[tuple[int, int, int, int]]", imports: ["typing"],
    doc: "Split boxes on alternating axes around the largest gaps.",
}
#[pyfunction]
#[pyo3(signature = (boxes, axis, gap_threshold, merge_distance, depth, max_depth))]
fn region_split_recursive(
    py: Python<'_>,
    boxes: Vec<RegionBox>,
    axis: &str,
    gap_threshold: Option<i64>,
    merge_distance: i64,
    depth: u32,
    max_depth: u32,
) -> NativeResult<Vec<RegionBox>> {
    let axis = match axis {
        "x" => SplitAxis::X,
        "y" => SplitAxis::Y,
        _ => return Err(NativeError::validation("split axis must be x or y")),
    };
    if max_depth > 128 {
        return Err(NativeError::validation("region split depth exceeds 128"));
    }
    Ok(py.allow_threads(move || {
        region_merge::create_bounding_boxes_recursive(
            &boxes,
            axis,
            gap_threshold,
            merge_distance,
            depth,
            max_depth,
        )
    }))
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn region_merge_nearby(
    py: Python<'_>,
    boxes: Vec<RegionBox>,
    merge_distance: i64,
) -> Vec<RegionBox> {
    py.allow_threads(move || region_merge::merge_nearby_regions(&boxes, merge_distance))
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn region_should_merge(first: RegionBox, second: RegionBox, merge_distance: i64) -> bool {
    region_merge::regions_should_merge(first, second, merge_distance)
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn region_word_span(
    py: Python<'_>,
    text: String,
    boxes: Vec<(String, RegionBox)>,
) -> Vec<RegionBox> {
    py.allow_threads(move || region_merge::find_word_boxes_for_text_span(&text, &boxes))
}

type DetectionTuple = (i64, i64, i64, i64, f64);

fn detection_tuple(detection: east::Detection) -> DetectionTuple {
    (
        detection.start_x,
        detection.start_y,
        detection.end_x,
        detection.end_y,
        detection.confidence,
    )
}

fn detection(value: DetectionTuple) -> east::Detection {
    let (start_x, start_y, end_x, end_y, confidence) = value;
    east::Detection {
        start_x,
        start_y,
        end_x,
        end_y,
        confidence,
    }
}

native_stub! {
    name: "east_postprocess_native",
    signature: "scores: numpy.ndarray, geometry: numpy.ndarray, confidence: float, dimensions: tuple[int, int, int, int]",
    returns: "list[tuple[int, int, int, int, float]]", imports: ["numpy"],
    doc: "Decode, filter, and merge EAST model outputs.",
}
#[pyfunction]
fn east_postprocess_native(
    scores: &Bound<'_, PyUntypedArray>,
    geometry: &Bound<'_, PyUntypedArray>,
    confidence: f64,
    dimensions: (i64, i64, i64, i64),
) -> NativeResult<Vec<DetectionTuple>> {
    let scores = read_array::<f32, Ix4>(scores)?;
    let geometry = read_array::<f32, Ix4>(geometry)?;
    let (orig_width, orig_height, input_width, input_height) = dimensions;
    let dims = east::EastGeometry {
        orig_width,
        orig_height,
        input_width,
        input_height,
    };
    Ok(
        east::postprocess(scores.as_array(), geometry.as_array(), confidence, dims)?
            .into_iter()
            .map(detection_tuple)
            .collect(),
    )
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn east_nms_native(
    py: Python<'_>,
    boxes: Vec<(f64, f64, f64, f64)>,
    probs: Vec<f64>,
    has_probs: bool,
    use_float32: bool,
    overlap: f64,
) -> NativeResult<Vec<usize>> {
    py.allow_threads(move || {
        let probs = has_probs.then_some(probs.as_slice());
        if use_float32 {
            let coords: Vec<_> = boxes
                .into_iter()
                .map(|(a, b, c, d)| [a as f32, b as f32, c as f32, d as f32])
                .collect();
            Ok(east::nms_indices(&coords, probs, overlap)?)
        } else {
            let coords: Vec<_> = boxes.into_iter().map(|(a, b, c, d)| [a, b, c, d]).collect();
            Ok(east::nms_indices(&coords, probs, overlap)?)
        }
    })
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn east_clip_box_native(bbox: RegionBox, width: i64, height: i64) -> Option<RegionBox> {
    east::clip_box_to_image(bbox, width, height)
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn east_merge_native(
    detections: Vec<DetectionTuple>,
    horizontal: i64,
    line: i64,
) -> Vec<DetectionTuple> {
    let values: Vec<_> = detections.into_iter().map(detection).collect();
    east::merge_close_detections(&values, horizontal, line)
        .into_iter()
        .map(detection_tuple)
        .collect()
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn east_sort_native(
    detections: Vec<DetectionTuple>,
    vertical: i64,
) -> NativeResult<Vec<DetectionTuple>> {
    let values: Vec<_> = detections.into_iter().map(detection).collect();
    Ok(east::sort_detections(&values, vertical)?
        .into_iter()
        .map(detection_tuple)
        .collect())
}

type PhiTransform = (i64, i64, i64, f64, f64, i64, i64);

fn phi_transform(value: PhiTransform) -> phi_rows::InputTransform {
    let (image_width, image_height, input_size, scale_x, scale_y, offset_x, offset_y) = value;
    phi_rows::InputTransform {
        image_width,
        image_height,
        input_size,
        scale_x,
        scale_y,
        offset_x,
        offset_y,
        resized_width: 0,
        resized_height: 0,
    }
}

fn phi_box_format(format: &str) -> NativeResult<phi_rows::BoxFormat> {
    match format {
        "xyxy" => Ok(phi_rows::BoxFormat::Xyxy),
        "yolo_xywh" => Ok(phi_rows::BoxFormat::YoloXywh),
        _ => Err(NativeError::validation("unknown PHI box format")),
    }
}

fn phi_score_format(format: &str) -> NativeResult<phi_rows::ScoreFormat> {
    match format {
        "objectness" => Ok(phi_rows::ScoreFormat::Objectness),
        "class_scores" => Ok(phi_rows::ScoreFormat::ClassScores),
        _ => Err(NativeError::validation("unknown PHI score format")),
    }
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn phi_class_ids(config: &str) -> NativeResult<Vec<i64>> {
    Ok(phi_rows::parse_class_ids(config)?)
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn phi_input_transform(
    width: i64,
    height: i64,
    input_size: i64,
    mode: &str,
) -> NativeResult<(PhiTransform, (i64, i64))> {
    let mode = match mode {
        "letterbox" => phi_rows::ResizeMode::Letterbox,
        "stretch" => phi_rows::ResizeMode::Stretch,
        _ => return Err(NativeError::validation("unknown PHI resize mode")),
    };
    let value = phi_rows::input_transform(width, height, input_size, mode)?;
    Ok((
        (
            value.image_width,
            value.image_height,
            value.input_size,
            value.scale_x,
            value.scale_y,
            value.offset_x,
            value.offset_y,
        ),
        (value.resized_width, value.resized_height),
    ))
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn phi_score_row(row: Vec<f32>, format: &str) -> NativeResult<(f64, usize)> {
    Ok(phi_rows::score_row(&row, phi_score_format(format)?))
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn phi_convert_box(
    bbox: (f32, f32, f32, f32),
    transform: PhiTransform,
    format: &str,
) -> NativeResult<Option<RegionBox>> {
    let (a, b, c, d) = bbox;
    Ok(phi_rows::convert_box(
        [a, b, c, d],
        &phi_transform(transform),
        phi_box_format(format)?,
    )?)
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn phi_nms_native(
    py: Python<'_>,
    boxes: Vec<RegionBox>,
    scores: Vec<f64>,
    threshold: f64,
) -> NativeResult<Vec<RegionBox>> {
    py.allow_threads(move || Ok(phi_rows::nms_boxes(&boxes, &scores, threshold)?))
}

native_stub! {
    name: "phi_rows_to_boxes_native",
    signature: "rows: numpy.ndarray, transform: tuple[int, int, int, float, float, int, int], confidence: float, score_format: str, box_format: str, allowed_classes: typing.Sequence[int]",
    returns: "tuple[list[tuple[int, int, int, int]], list[float]]", imports: ["numpy", "typing"],
    doc: "Filter PHI detection rows and map their boxes to original image coordinates.",
}
#[pyfunction]
fn phi_rows_to_boxes_native(
    rows: &Bound<'_, PyUntypedArray>,
    transform: PhiTransform,
    confidence: f64,
    score_format: &str,
    box_format: &str,
    allowed_classes: Vec<i64>,
) -> NativeResult<(Vec<RegionBox>, Vec<f64>)> {
    let rows = read_array::<f32, Ix2>(rows)?;
    let filter = phi_rows::RowFilter {
        confidence_threshold: confidence,
        score_format: phi_score_format(score_format)?,
        box_format: phi_box_format(box_format)?,
        allowed_class_ids: allowed_classes,
    };
    let view = rows.as_array();
    let slice = view
        .as_slice()
        .ok_or_else(|| NativeError::validation("PHI rows must be contiguous"))?;
    Ok(phi_rows::boxes_from_rows(
        slice,
        view.ncols(),
        &phi_transform(transform),
        &filter,
    )?)
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn ocr_crop_rect_native(
    region: Roi,
    height: usize,
    width: usize,
) -> NativeResult<Option<(usize, usize, usize, usize)>> {
    let (x, y, w, h) = region;
    let roi = ocr_roi::FlatRoi {
        x: ocr_roi::RoiField::Int(x),
        y: ocr_roi::RoiField::Int(y),
        width: ocr_roi::RoiField::Int(w),
        height: ocr_roi::RoiField::Int(h),
    };
    Ok(ocr_roi::crop_rect(Some(&roi), height, width)?.map(|r| (r.x, r.y, r.x2, r.y2)))
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn ocr_confidence_native(score: f64) -> f64 {
    ocr_roi::normalize_confidence(Some(score))
}

type OcrEntryTuple = (String, f64, Vec<(i64, i64)>, [i64; 4]);

native_stub! {
    name: "ocr_detection_entry_native",
    signature: "values: numpy.typing.NDArray[numpy.float64], text: str, score: float, x_offset: int, y_offset: int",
    returns: "tuple[str, float, list[tuple[int, int]], list[int]] | None",
    imports: ["numpy", "numpy.typing"],
    doc: "Validate a model box and transform it into frame coordinates.",
}
#[pyfunction]
fn ocr_detection_entry_native(
    values: &Bound<'_, PyUntypedArray>,
    text: &str,
    score: f64,
    x_offset: i64,
    y_offset: i64,
) -> NativeResult<Option<OcrEntryTuple>> {
    let values = read_array::<f64, Ix1>(values)?;
    let coords = values
        .as_slice()
        .map_err(|_| NativeError::validation("OCR coordinates must be contiguous"))?;
    Ok(
        ocr_roi::rapidocr_entry(coords, text, Some(score), x_offset, y_offset)?
            .map(|entry| (entry.text, entry.confidence, entry.points, entry.bbox)),
    )
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(white_mask_native, module)?)?;
    module.add_function(wrap_pyfunction!(score_sticker_native, module)?)?;
    module.add_function(wrap_pyfunction!(mucosa_fraction_native, module)?)?;
    module.add_function(wrap_pyfunction!(overlay_pixels_native, module)?)?;
    module.add_function(wrap_pyfunction!(overlay_changed_native, module)?)?;
    module.add_function(wrap_pyfunction!(screen_frame_native, module)?)?;
    module.add_function(wrap_pyfunction!(fill_boxes_native, module)?)?;
    module.add_function(wrap_pyfunction!(fill_detector_regions_native, module)?)?;
    module.add_function(wrap_pyfunction!(normalize_roi_native, module)?)?;
    module.add_function(wrap_pyfunction!(region_enclosing_box, module)?)?;
    module.add_function(wrap_pyfunction!(region_bounding_box_xywh, module)?)?;
    module.add_function(wrap_pyfunction!(region_split_recursive, module)?)?;
    module.add_function(wrap_pyfunction!(region_merge_nearby, module)?)?;
    module.add_function(wrap_pyfunction!(region_should_merge, module)?)?;
    module.add_function(wrap_pyfunction!(region_word_span, module)?)?;
    module.add_function(wrap_pyfunction!(east_postprocess_native, module)?)?;
    module.add_function(wrap_pyfunction!(east_nms_native, module)?)?;
    module.add_function(wrap_pyfunction!(east_clip_box_native, module)?)?;
    module.add_function(wrap_pyfunction!(east_merge_native, module)?)?;
    module.add_function(wrap_pyfunction!(east_sort_native, module)?)?;
    module.add_function(wrap_pyfunction!(phi_class_ids, module)?)?;
    module.add_function(wrap_pyfunction!(phi_input_transform, module)?)?;
    module.add_function(wrap_pyfunction!(phi_score_row, module)?)?;
    module.add_function(wrap_pyfunction!(phi_convert_box, module)?)?;
    module.add_function(wrap_pyfunction!(phi_nms_native, module)?)?;
    module.add_function(wrap_pyfunction!(phi_rows_to_boxes_native, module)?)?;
    module.add_function(wrap_pyfunction!(ocr_crop_rect_native, module)?)?;
    module.add_function(wrap_pyfunction!(ocr_confidence_native, module)?)?;
    module.add_function(wrap_pyfunction!(ocr_detection_entry_native, module)?)?;
    Ok(())
}
