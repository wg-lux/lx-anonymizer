//! Typed, in-memory state for one report invocation.

use pyo3::{
    class::gc::{PyTraverseError, PyVisit},
    prelude::*,
};
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyfunction};

use crate::{
    capabilities::NativeCapability,
    payload::{contract, Payload, SensitiveMetadata},
};

pub const CAPABILITIES: &[NativeCapability] = &[NativeCapability {
    name: "report_reader_run_state",
    contract: "report_reader_run_state_v1",
    legacy_contracts: &[],
}];

contract!(ExtractionEvidence, "lx_dtypes.models.contracts.report_anonymization" => "ReportExtractionEvidence");

/// Collected metadata and evidence for one report. GC can clear the references.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass]
struct ReportReaderRunState {
    #[pyo3(get, set)]
    sensitive_meta: Option<Payload<PyAny, SensitiveMetadata>>,
    #[pyo3(get, set)]
    extraction_evidence: Option<Payload<PyAny, ExtractionEvidence>>,
}

/// Create a fresh report state with no extraction evidence.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn create_report_reader_run_state(
    sensitive_meta: Payload<PyAny, SensitiveMetadata>,
) -> ReportReaderRunState {
    ReportReaderRunState {
        sensitive_meta: Some(sensitive_meta),
        extraction_evidence: None,
    }
}

#[pymethods]
impl ReportReaderRunState {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(value) = &self.sensitive_meta {
            visit.call(&value.0)?;
        }
        if let Some(value) = &self.extraction_evidence {
            visit.call(&value.0)?;
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        self.sensitive_meta = None;
        self.extraction_evidence = None;
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ReportReaderRunState>()?;
    module.add_function(wrap_pyfunction!(create_report_reader_run_state, module)?)
}
