//! Python bindings for attempt-local video analysis.

#![allow(
    clippy::useless_conversion,
    reason = "PyO3 0.22 emits an identity conversion for PyResult wrappers"
)]

use numpy::PyUntypedArray;
use pyo3::{
    class::gc::{PyTraverseError, PyVisit},
    prelude::*,
    types::{PyDict, PyList, PySet, PyString, PyTuple},
};
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};

use crate::{
    capabilities::NativeCapability,
    errors::{NativeError, NativeResult},
    payload::{contract, Payload, SensitiveMetadata},
};

pub const CAPABILITIES: &[NativeCapability] = &[NativeCapability {
    name: "frame_cleaner_run_state",
    contract: "frame_cleaner_run_state_v1",
    legacy_contracts: &[],
}];

contract!(
    FrameCandidates,
    "list[lx_dtypes.models.meta.VideoMeta.FrameCollectionItem]",
    "lx_dtypes.models.meta.VideoMeta"
);
contract!(
    FrameObservations,
    "list[lx_dtypes.models.meta.VideoMeta.FrameObservation]",
    "lx_dtypes.models.meta.VideoMeta"
);
contract!(OcrTexts, "list[str]");
contract!(StickerScores, "list[int]");
contract!(FramePixels, "numpy.ndarray", "numpy");
contract!(
    MetadataTextCache,
    "collections.OrderedDict[str, None]",
    "collections"
);
contract!(
    ScreenCounts,
    "dict[lx_anonymizer.frame_cleaner.frame_screening.OcrScreenReason, int]",
    "lx_anonymizer.frame_cleaner.frame_screening"
);
contract!(OcrResult, "tuple[str, float, dict[str, object]]");
contract!(
    ScreenRoi,
    "lx_anonymizer.utils.roi_normalization.NormalizedRoi",
    "lx_anonymizer.utils.roi_normalization"
);
contract!(AnalysisCoverage, "lx_anonymizer.processing_contracts" => "MetadataAnalysisCoverage");
contract!(ScreenAnchor, "lx_anonymizer.frame_cleaner.frame_screening" => "ScreenReference");

/// Mutable analysis data for one video. The Python cleaner owns its lifetime.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass]
struct FrameCleanerRunState {
    #[pyo3(get, set)]
    total_frames: i64,
    #[pyo3(get, set)]
    frame_collection: Payload<PyList, FrameCandidates>,
    #[pyo3(get, set)]
    frame_observations: Payload<PyList, FrameObservations>,
    #[pyo3(get, set)]
    ocr_text_collection: Payload<PyList, OcrTexts>,
    #[pyo3(get, set)]
    frame_sticker_pixels: Payload<PyList, StickerScores>,
    sensitive_meta: Option<Payload<PyAny, SensitiveMetadata>>,
    #[pyo3(get, set)]
    metadata_analysis: Option<Payload<PyAny, AnalysisCoverage>>,
    #[pyo3(get, set)]
    model_failure_requires_mask: bool,
    #[pyo3(get, set)]
    fallback_mask_applied: bool,
    #[pyo3(get)]
    llm_calls: usize,
    llm_seen_texts: Py<PySet>,
    #[pyo3(get)]
    previous_ocr_frame: Option<Payload<PyUntypedArray, FramePixels>>,
    #[pyo3(get)]
    previous_ocr_result: Option<Payload<PyTuple, OcrResult>>,
    #[pyo3(get, set)]
    ocr_cache_hits: usize,
    metadata_text_cache: Option<Payload<PyDict, MetadataTextCache>>,
    #[pyo3(get)]
    screen_decisions: Payload<PyDict, ScreenCounts>,
    #[pyo3(get, set)]
    screen_roi: Option<Payload<PyDict, ScreenRoi>>,
    #[pyo3(get, set)]
    screen_reference: Option<Payload<PyAny, ScreenAnchor>>,
    #[pyo3(get)]
    phi_sample_stride: usize,
    #[pyo3(get)]
    phi_sample_limit: usize,
    #[pyo3(get, set)]
    phi_frames_processed: usize,
}

/// Allocate fresh analysis state for one video.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn create_frame_cleaner_run_state(
    py: Python<'_>,
    sensitive_meta: Payload<PyAny, SensitiveMetadata>,
    phi_sample_limit: usize,
) -> PyResult<FrameCleanerRunState> {
    if phi_sample_limit == 0 {
        return Err(NativeError::validation("PHI sample limit must be positive").into());
    }
    let metadata_text_cache = py
        .import_bound("collections")?
        .getattr("OrderedDict")?
        .call0()?
        .downcast_into::<PyDict>()?
        .unbind();
    Ok(FrameCleanerRunState {
        total_frames: 0,
        frame_collection: Payload::new(PyList::empty_bound(py).unbind()),
        frame_observations: Payload::new(PyList::empty_bound(py).unbind()),
        ocr_text_collection: Payload::new(PyList::empty_bound(py).unbind()),
        frame_sticker_pixels: Payload::new(PyList::empty_bound(py).unbind()),
        sensitive_meta: Some(sensitive_meta),
        metadata_analysis: None,
        model_failure_requires_mask: false,
        fallback_mask_applied: false,
        llm_calls: 0,
        llm_seen_texts: PySet::empty_bound(py)?.unbind(),
        previous_ocr_frame: None,
        previous_ocr_result: None,
        ocr_cache_hits: 0,
        metadata_text_cache: Some(Payload::new(metadata_text_cache)),
        screen_decisions: Payload::new(PyDict::new_bound(py).unbind()),
        screen_roi: None,
        screen_reference: None,
        phi_sample_stride: 1,
        phi_sample_limit,
        phi_frames_processed: 0,
    })
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl FrameCleanerRunState {
    fn set_phi_sampling(&mut self, limit: usize, stride: usize) -> NativeResult<()> {
        if limit == 0 || stride == 0 {
            return Err(NativeError::validation(
                "PHI sample limit and stride must be positive",
            ));
        }
        self.phi_sample_limit = limit;
        self.phi_sample_stride = stride;
        Ok(())
    }

    fn has_seen_llm_text(&self, text: &Bound<'_, PyString>) -> PyResult<bool> {
        self.llm_seen_texts.bind(text.py()).contains(text)
    }

    fn record_llm_call(&mut self, text: &Bound<'_, PyString>) -> PyResult<()> {
        let next_count = self
            .llm_calls
            .checked_add(1)
            .ok_or_else(|| NativeError::invariant("Video LLM call count overflow"))?;
        self.llm_seen_texts.bind(text.py()).add(text)?;
        self.llm_calls = next_count;
        Ok(())
    }

    #[getter]
    fn metadata_text_cache(&self, py: Python<'_>) -> PyResult<Payload<PyDict, MetadataTextCache>> {
        required_payload(&self.metadata_text_cache, py)
    }

    #[getter]
    fn sensitive_meta(&self, py: Python<'_>) -> PyResult<Payload<PyAny, SensitiveMetadata>> {
        required_payload(&self.sensitive_meta, py)
    }

    fn record_ocr(
        &mut self,
        frame: Payload<PyUntypedArray, FramePixels>,
        result: Payload<PyTuple, OcrResult>,
    ) {
        self.previous_ocr_frame = Some(frame);
        self.previous_ocr_result = Some(result);
    }

    fn clear_frame_cache(&mut self) {
        self.previous_ocr_frame = None;
        self.previous_ocr_result = None;
        self.screen_reference = None;
    }
}

fn required_payload<T, C>(
    payload: &Option<Payload<T, C>>,
    py: Python<'_>,
) -> PyResult<Payload<T, C>> {
    payload
        .as_ref()
        .map(|value| Payload::new(value.0.clone_ref(py)))
        .ok_or_else(|| NativeError::invariant("Video run state was cleared").into())
}

#[pymethods]
impl FrameCleanerRunState {
    #[setter]
    fn set_sensitive_meta(&mut self, value: Payload<PyAny, SensitiveMetadata>) {
        self.sensitive_meta = Some(value);
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.frame_collection.0)?;
        visit.call(&self.frame_observations.0)?;
        visit.call(&self.ocr_text_collection.0)?;
        visit.call(&self.frame_sticker_pixels.0)?;
        visit.call(&self.llm_seen_texts)?;
        visit.call(&self.screen_decisions.0)?;
        if let Some(value) = &self.metadata_text_cache {
            visit.call(&value.0)?;
        }
        if let Some(value) = &self.sensitive_meta {
            visit.call(&value.0)?;
        }
        if let Some(value) = &self.metadata_analysis {
            visit.call(&value.0)?;
        }
        if let Some(value) = &self.previous_ocr_frame {
            visit.call(&value.0)?;
        }
        if let Some(value) = &self.previous_ocr_result {
            visit.call(&value.0)?;
        }
        if let Some(value) = &self.screen_roi {
            visit.call(&value.0)?;
        }
        if let Some(value) = &self.screen_reference {
            visit.call(&value.0)?;
        }
        Ok(())
    }

    fn __clear__(&mut self, py: Python<'_>) {
        self.frame_collection = Payload::new(PyList::empty_bound(py).unbind());
        self.frame_observations = Payload::new(PyList::empty_bound(py).unbind());
        self.ocr_text_collection = Payload::new(PyList::empty_bound(py).unbind());
        self.frame_sticker_pixels = Payload::new(PyList::empty_bound(py).unbind());
        self.sensitive_meta = None;
        self.llm_seen_texts.bind(py).clear();
        self.screen_decisions = Payload::new(PyDict::new_bound(py).unbind());
        self.metadata_text_cache = None;
        self.metadata_analysis = None;
        self.screen_roi = None;
        self.clear_frame_cache();
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<FrameCleanerRunState>()?;
    module.add_function(wrap_pyfunction!(create_frame_cleaner_run_state, module)?)
}
