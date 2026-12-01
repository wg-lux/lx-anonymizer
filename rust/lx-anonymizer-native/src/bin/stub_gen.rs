//! Regenerates `lx_anonymizer/_lx_anonymizer_native.pyi` from the
//! `#[gen_stub_*]` and `native_stub!` declarations. Not shipped in the wheel.
//!
//! Run from the repository root: `cargo run --features stub-gen --bin stub_gen`.

fn main() -> pyo3_stub_gen::Result<()> {
    _lx_anonymizer_native::stub_info()?.generate()?;
    Ok(())
}
