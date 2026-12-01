//! Collects `#[gen_stub_*]` and [`native_stub!`] declarations into
//! `lx_anonymizer/_lx_anonymizer_native.pyi` (run `cargo run --features stub-gen --bin stub_gen`).
//!
//! Prefer `#[gen_stub_pyfunction]` / `#[gen_stub_pyclass]` /
//! `#[gen_stub_pymethods]` on the binding itself. Declare a function with
//! [`native_stub!`] (next to the binding, in its `bind_*.rs`) only where
//! pyo3-stub-gen 0.6 would publish a weaker or invalid signature:
//!
//! * numpy arrays (`PyReadonlyArray*`, `PyUntypedArray`): the generator has no
//!   numpy support with `default-features = false` and would emit `Any`;
//! * `#[pyo3(signature = (...))]` with defaults: the generator drops every
//!   parameter type. Prefer putting defaults in the Python facade instead.

#[cfg(feature = "stub-gen")]
pyo3_stub_gen::define_stub_info_gatherer!(stub_info);

/// Build a stub type that is rendered verbatim and imports `modules`.
#[cfg(feature = "stub-gen")]
pub fn stub_type(name: &str, modules: &[&str]) -> pyo3_stub_gen::TypeInfo {
    let mut info = pyo3_stub_gen::TypeInfo::builtin(name);
    for module in modules {
        info.import
            .extend(pyo3_stub_gen::TypeInfo::with_module("", (*module).into()).import);
    }
    info
}

/// Declare a hand-written stub for one module-level `#[pyfunction]`.
///
/// ```ignore
/// crate::stubs::native_stub! {
///     name: "get_dominant_color",
///     signature: "image: numpy.typing.NDArray[numpy.uint8], box_region: tuple[int, int, int, int] | None",
///     returns: "tuple[int, int, int]",
///     imports: ["numpy", "numpy.typing"],
///     doc: "Mean colour of a uint8 image region.",
/// }
/// ```
///
/// `signature` is emitted verbatim between the parentheses and must be fully
/// typed (strict Pyright reads the stub). `imports` lists every module the
/// signature or return type names.
macro_rules! native_stub {
    (
        name: $name:literal,
        signature: $signature:literal,
        returns: $returns:literal,
        imports: [$($import:literal),* $(,)?],
        doc: $doc:literal $(,)?
    ) => {
        #[cfg(feature = "stub-gen")]
        ::pyo3_stub_gen::inventory::submit! {
            ::pyo3_stub_gen::type_info::PyFunctionInfo {
                name: $name,
                args: &[],
                r#return: || $crate::stubs::stub_type($returns, &[$($import),*]),
                doc: $doc,
                signature: ::core::option::Option::Some($signature),
                module: ::core::option::Option::None,
            }
        }
    };
}
pub(crate) use native_stub;
