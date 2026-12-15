//! Capability contracts advertised to Python and to endoreg-db.
//!
//! endoreg-db's `LX_ANONYMIZER_REQUIRED_NATIVE_CAPABILITIES` setting names
//! plain strings that `lx_anonymizer._native.require_native_capabilities`
//! checks against `native_capabilities()`. Deployed settings may still name
//! legacy contracts (`ocr_text_v1`, ...), so a capability keeps advertising its
//! legacy names until removal is coordinated through endoreg-db's
//! `feature-tracking/VideoStorageNormalization.yml`.
//!
//! Each `bind_*.rs` owns `pub const CAPABILITIES: &[NativeCapability]`;
//! [`ALL_CAPABILITIES`] aggregates them. Bump `contract` (e.g. `_v2` -> `_v3`)
//! whenever observable behaviour of the capability changes, and move the old
//! contract into `legacy_contracts` if deployed settings may still name it.

use pyo3::prelude::*;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::gen_stub_pyfunction;

use crate::{
    bind_dicom_text, bind_frame_state, bind_geometry, bind_imaging, bind_report,
    bind_sensitive_meta, bind_video,
};

/// Bumped when the module's Python-visible calling conventions change
/// incompatibly. 2: typed exceptions, stubs, capability contracts.
pub const NATIVE_ABI_VERSION: u32 = 2;

const IMPLEMENTATION_VERSION: &str = env!("CARGO_PKG_VERSION");

/// One capability family and the contract versions it satisfies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeCapability {
    /// Stable family name, e.g. `ocr_text`.
    pub name: &'static str,
    /// Current contract version, e.g. `ocr_text_v2`.
    pub contract: &'static str,
    /// Older contract names still advertised for deployed settings.
    pub legacy_contracts: &'static [&'static str],
}

/// Every domain's capabilities, in registration order.
pub const ALL_CAPABILITIES: &[&[NativeCapability]] = &[
    bind_geometry::CAPABILITIES,
    bind_frame_state::CAPABILITIES,
    bind_imaging::CAPABILITIES,
    bind_video::CAPABILITIES,
    bind_dicom_text::CAPABILITIES,
    bind_report::CAPABILITIES,
    bind_sensitive_meta::CAPABILITIES,
];

fn all_capabilities() -> impl Iterator<Item = &'static NativeCapability> {
    ALL_CAPABILITIES.iter().flat_map(|domain| domain.iter())
}

/// Version of the extension's Python calling conventions.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
pub fn native_abi_version() -> u32 {
    NATIVE_ABI_VERSION
}

/// Every contract name this build satisfies: current and legacy.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
pub fn native_capabilities() -> Vec<&'static str> {
    all_capabilities()
        .flat_map(|capability| {
            std::iter::once(capability.contract).chain(capability.legacy_contracts.iter().copied())
        })
        .collect()
}

/// `(name, contract_version, implementation_version)` per capability family,
/// in endoreg-db's `native_capabilities()` format.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
pub fn native_capability_contracts() -> Vec<(&'static str, &'static str, &'static str)> {
    all_capabilities()
        .map(|capability| (capability.name, capability.contract, IMPLEMENTATION_VERSION))
        .collect()
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(native_abi_version, module)?)?;
    module.add_function(wrap_pyfunction!(native_capabilities, module)?)?;
    module.add_function(wrap_pyfunction!(native_capability_contracts, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn legacy_names_stay_advertised() {
        let names: BTreeSet<_> = native_capabilities().into_iter().collect();
        for legacy in ["ocr_text_v1", "roi_box_ops_v1", "parallel_fuzzy_match_v1"] {
            assert!(names.contains(legacy), "{legacy} must stay advertised");
        }
    }

    #[test]
    fn names_and_contracts_are_unique() {
        let names: Vec<_> = native_capabilities();
        assert_eq!(names.iter().collect::<BTreeSet<_>>().len(), names.len());
        let families: Vec<_> = all_capabilities().map(|c| c.name).collect();
        assert_eq!(
            families.iter().collect::<BTreeSet<_>>().len(),
            families.len()
        );
        for capability in all_capabilities() {
            assert!(capability.contract.starts_with(capability.name));
        }
    }
}
