//! Fill-only merging over validated fields from the shared lx-dtypes schema.

#![allow(
    clippy::useless_conversion,
    reason = "PyO3 0.22 emits an identity conversion for PyResult wrappers"
)]

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySet, PyString, PyTuple};
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::{PyStubType, TypeInfo};

use crate::capabilities::NativeCapability;

pub const CAPABILITIES: &[NativeCapability] = &[NativeCapability {
    name: "sensitive_meta_merge",
    contract: "sensitive_meta_merge_v1",
    legacy_contracts: &[],
}];

/// A borrowed field map from a validated metadata model.
struct MetadataFields<'py>(Bound<'py, PyDict>);

#[cfg(feature = "stub-gen")]
impl PyStubType for MetadataFields<'_> {
    fn type_output() -> TypeInfo {
        TypeInfo::builtin("dict[str, object]")
    }
}

impl<'py> FromPyObject<'py> for MetadataFields<'py> {
    fn extract_bound(value: &Bound<'py, PyAny>) -> PyResult<Self> {
        Ok(Self(value.downcast::<PyDict>()?.clone()))
    }
}

impl IntoPy<PyObject> for MetadataFields<'_> {
    fn into_py(self, _py: Python<'_>) -> PyObject {
        self.0.into_any().unbind()
    }
}

type MergedMetadata<'py> = (MetadataFields<'py>, Vec<Py<PyString>>);

/// Immutable merge policy for validated sensitive metadata observations.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(frozen, module = "lx_anonymizer._lx_anonymizer_native")]
struct SensitiveMetaMerge {
    fillable_fields: Vec<Py<PyString>>,
    null_strings: Vec<String>,
    max_null_length: usize,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl SensitiveMetaMerge {
    /// Return a candidate and the fields filled by this observation, if any.
    fn merge<'py>(
        &self,
        py: Python<'py>,
        current: MetadataFields<'py>,
        observation: MetadataFields<'py>,
    ) -> PyResult<Option<MergedMetadata<'py>>> {
        let mut candidate = None;
        let mut filled = Vec::new();
        for field in &self.fillable_fields {
            let key = field.bind(py);
            let Some(value) = observation.0.get_item(key)? else {
                continue;
            };
            if self.is_blank(&value)? {
                continue;
            }
            if let Some(existing) = current.0.get_item(key)? {
                if !self.is_blank(&existing)? {
                    continue;
                }
            }
            let merged = match &mut candidate {
                Some(merged) => merged,
                slot @ None => slot.insert(current.0.copy()?),
            };
            merged.set_item(key, value)?;
            filled.push(field.clone_ref(py));
        }
        Ok(candidate.map(|fields| (MetadataFields(fields), filled)))
    }
}

impl SensitiveMetaMerge {
    fn is_blank(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        if value.is_none() {
            return Ok(true);
        }
        if let Ok(text) = value.downcast::<PyString>() {
            if let Ok(ascii) = text.to_str() {
                if ascii.is_ascii() {
                    let stripped = ascii.trim_matches(|c: char| {
                        c.is_ascii_whitespace() || matches!(c, '\x0b' | '\x1c'..='\x1f')
                    });
                    return Ok(self
                        .null_strings
                        .iter()
                        .any(|blank| blank.eq_ignore_ascii_case(stripped)));
                }
            }
            // Use Python's whitespace and casefold rules for Unicode strings.
            let stripped = text.call_method0("strip")?;
            if stripped.len()? > self.max_null_length {
                return Ok(false);
            }
            let folded = stripped.call_method0("casefold")?;
            let folded = folded.downcast::<PyString>()?.to_str();
            return Ok(folded.is_ok_and(|text| self.null_strings.iter().any(|blank| blank == text)));
        }
        if let Ok(list) = value.downcast::<PyList>() {
            return Ok(list.is_empty());
        }
        if let Ok(dict) = value.downcast::<PyDict>() {
            return Ok(dict.is_empty());
        }
        if let Ok(set) = value.downcast::<PySet>() {
            return Ok(set.is_empty());
        }
        if let Ok(tuple) = value.downcast::<PyTuple>() {
            return Ok(tuple.is_empty());
        }
        Ok(false)
    }
}

/// Build a reusable merge policy from the shared schema and its blank markers.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn create_sensitive_meta_merge(
    py: Python<'_>,
    fields: Vec<String>,
    null_strings: Vec<String>,
) -> SensitiveMetaMerge {
    let fillable_fields = fields
        .iter()
        .map(String::as_str)
        .filter(|field| !matches!(*field, "uuid" | "created_at" | "sensitive_meta_state"))
        .map(|field| PyString::intern_bound(py, field).unbind())
        .collect();
    let max_null_length = null_strings
        .iter()
        .map(|text| text.len())
        .max()
        .unwrap_or(0);
    SensitiveMetaMerge {
        fillable_fields,
        null_strings,
        max_null_length,
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SensitiveMetaMerge>()?;
    module.add_function(wrap_pyfunction!(create_sensitive_meta_merge, module)?)
}
