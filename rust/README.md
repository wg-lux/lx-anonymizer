# Native extension (`_lx_anonymizer_native`)

The root `Cargo.toml` builds the PyO3 crate in `rust/lx-anonymizer-native/` as
`lx_anonymizer._lx_anonymizer_native`. It is a workspace over the pure-Rust
domain crates in `rust/crates/*` (`lx-geometry`, `lx-imaging`, `lx-video`,
`lx-dicom-text`). The crates have no PyO3 dependency, use
`#![forbid(unsafe_code)]`, return `thiserror` enums and are tested with
`cargo test -p <crate>`.

Python imports the extension only through `lx_anonymizer._native`:

```python
from lx_anonymizer._native import native  # statically typed by the .pyi
```

A missing extension is an `ImportError` at import time. There is no Python
fallback, and capability probing with `getattr` or `hasattr` is not allowed.

## Layout

| File | Role |
| --- | --- |
| `src/lib.rs` | Registration only: `errors`, `capabilities`, then each `bind_*::register`. |
| `src/errors.rs` | `ErrorKind`, `NativeError`, `NativeResult`, `IntoPyResult`, Python exception classes. |
| `src/capabilities.rs` | `NativeCapability`, `ALL_CAPABILITIES`, `native_capabilities()`, `native_capability_contracts()`, `native_abi_version()`. |
| `src/stubs.rs` | `stub_info()` gatherer, the `native_stub!` macro and `stub_type()`. |
| `src/bin/stub_gen.rs` | Writes `lx_anonymizer/_lx_anonymizer_native.pyi`. Available with the `stub-gen` Cargo feature. |
| `src/bind_<domain>.rs` | One per domain: `CAPABILITIES`, `register()`, `impl From<CrateError> for NativeError`, and the `#[pyfunction]`s. |

## Adding a binding (do this in your own `bind_<domain>.rs`)

1. **Pure logic goes in the crate.** Put it in `rust/crates/lx-<domain>/` and
   return `Result<T, YourCrateError>`. No PyO3, `unwrap`, `expect`, `panic!` or
   `[]` indexing (see *Lints*).

2. **Classify the crate error once**, with an exhaustive `match` so that new
   variants force a decision:

   ```rust
   impl From<lx_imaging::ImagingError> for NativeError {
       fn from(error: lx_imaging::ImagingError) -> Self {
           match error {
               ImagingError::Internal(_) => NativeError::invariant(error.to_string()),
               ImagingError::BadShape { .. } => NativeError::validation(error.to_string()),
           }
       }
   }
   ```

   | Kind | Python class | Base | Use for |
   | --- | --- | --- | --- |
   | `NativeError::validation` | `NativeValidationError` | `ValueError` | invalid caller input |
   | `NativeError::invariant` | `NativeInvariantError` | `RuntimeError` | defects in the extension |
   | `NativeError::integrity` | `NativeIntegrityError` | `RuntimeError` | malformed or truncated media, DICOM or artifacts |
   | `NativeError::process` | `NativeProcessError` | `RuntimeError` | owned FFmpeg/FFprobe process, pipe or temp-path failure |
   | `NativeError::timeline` | `NativeTimelineError` | `RuntimeError` | frame, timestamp or duration invariants |

3. **Write the function and convert errors with `?`.**

   ```rust
   use pyo3_stub_gen::derive::gen_stub_pyfunction;
   use crate::errors::{IntoPyResult, NativeResult};

   /// One-line docstring; it is copied into the .pyi.
   #[gen_stub_pyfunction]
   #[pyfunction]
   fn mask_plan(frame_count: u32) -> NativeResult<Vec<u32>> {
       Ok(lx_video::mask_plan(frame_count)?)   // crate error -> NativeError via From
   }

   // When the body also does fallible Python work, return PyResult:
   #[gen_stub_pyfunction]
   #[pyfunction]
   fn mixed(py: Python<'_>, x: u32) -> PyResult<u32> {
       let y = lx_video::step(x).into_pyresult()?;   // crate error -> PyErr
       Ok(y)
   }
   ```

   Then add `module.add_function(wrap_pyfunction!(mask_plan, module)?)?;` to
   your `register()`. For a class, add `#[gen_stub_pyclass]` on the
   `#[pyclass]` struct and `#[gen_stub_pymethods]` on the `#[pymethods]`
   block, then call `module.add_class::<T>()?`. Do not reuse the
   contract-model names `Box`, `Roi`, `OcrResult`, ... for pyclasses
   (`tests/test_type_contract_ownership.py`).

4. **Do not use `#[pyo3(signature = (...))]` defaults.** pyo3-stub-gen 0.6
   drops every parameter type when a signature is given. Defaults belong in the
   Python facade, which keeps the existing public signature.

5. **numpy parameters need a hand-written stub.** With
   `default-features = false`, the generator has no numpy support. Take
   `&Bound<'_, PyUntypedArray>`, validate dtype, ndim, channels and
   C-contiguity explicitly and raise `NativeValidationError`. Never copy
   silently. Then declare the stub next to the function and leave out
   `#[gen_stub_pyfunction]`:

   ```rust
   use crate::stubs::native_stub;

   native_stub! {
       name: "get_dominant_color_native",
       signature: "image: numpy.typing.NDArray[numpy.uint8], box_region: tuple[int, int, int, int] | None",
       returns: "tuple[int, int, int]",
       imports: ["numpy", "numpy.typing"],
       doc: "Docstring copied into the .pyi.",
   }
   #[pyfunction]
   #[pyo3(signature = (image, box_region))]   // no defaults; silences the implicit-Option warning
   fn get_dominant_color_native(image: &Bound<'_, PyUntypedArray>, box_region: Option<BoxTuple>) -> NativeResult<(u8, u8, u8)> { ... }
   ```

   `bind_geometry.rs::with_color_view` is the reference validator.

6. **Declare the capability.** Add an entry to your `CAPABILITIES`:

   ```rust
   pub const CAPABILITIES: &[NativeCapability] = &[NativeCapability {
       name: "video_mask_plan",          // stable family name
       contract: "video_mask_plan_v1",   // bump when observable behaviour changes
       legacy_contracts: &[],            // older names deployed endoreg-db settings may still require
   }];
   ```

   `native_capabilities()` lists every `contract` and `legacy_contracts`
   name, which is what `require_native_capabilities` checks.
   `native_capability_contracts()` returns `(name, contract, crate version)`.
   Never remove a legacy name without coordinating through endoreg-db's
   `feature-tracking/VideoStorageNormalization.yml`.

7. **Regenerate and commit the stub**: `cargo run --features stub-gen --bin stub_gen`. The `.pyi`
   is excluded from Ruff formatting so the drift check stays exact.

8. **Keep the GIL rule.** Use `py.allow_threads` only for pure work over owned
   data (see `fuzzy_match_best`). Do not use the global rayon pool unless it is
   measured and capped.

## Lints

`[workspace.lints.clippy]` in the root `Cargo.toml` denies `unwrap_used`,
`expect_used`, `panic`, `indexing_slicing`, `unreachable`, `todo` and
`unimplemented` for the PyO3 crate and every crate that sets
`[lints] workspace = true` (all four do; keep it in any new crate).
`clippy.toml` allows these lints inside `#[cfg(test)]` code. A panic reaches
Python as `PanicException`, a `BaseException` that the `except Exception`
boundaries in Celery tasks miss.

If an exception is unavoidable, scope it to a single expression with a reason:
`#[expect(clippy::indexing_slicing, reason = "bounds checked above")]`.

The PyO3 crate builds with edition 2021. pyo3 0.22's macro expansions trip
`unsafe_op_in_unsafe_fn` under edition 2024, and edition 2021 avoids that
without a crate-wide `allow`. The domain crates use edition 2024.

## Features and linking

`extension-module` is enabled only by maturin (`[tool.maturin] features` in
`pyproject.toml`). Without it, `cargo test` and `stub_gen` link libpython and
can embed an interpreter. Tests that touch Python call
`pyo3::prepare_freethreaded_python()` first.

## Verification

```sh
export PATH=/home/admin/lx-anonymizer/.devenv/profile/bin:$PATH
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
uv sync --extra dev                       # rebuilds the extension into the venv
cargo run --features stub-gen --bin stub_gen && git diff --exit-code lx_anonymizer/_lx_anonymizer_native.pyi
.venv/bin/pyright                         # or .devenv/state/venv/bin/pyright
uv run pytest -q tests/test_ocr_text_native.py tests/test_native_box_operations.py
python scripts/lint_structure.py
```
