//! Typed references to Python-owned values shared by native run-state bindings.

use pyo3::{prelude::*, PyTypeCheck};
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::{PyStubType, TypeInfo};
use std::marker::PhantomData;

/// A typed reference to a Python-owned payload. Read access only increments the
/// reference count, even for large NumPy buffers and frame observation lists.
pub(crate) struct Payload<T, C>(pub(crate) Py<T>, PhantomData<C>);

pub(crate) trait PayloadContract {
    #[cfg(feature = "stub-gen")]
    fn stub() -> TypeInfo;

    fn validate(_value: &Bound<'_, PyAny>) -> PyResult<()> {
        Ok(())
    }
}

impl<T, C> Payload<T, C> {
    pub(crate) fn new(value: Py<T>) -> Self {
        Self(value, PhantomData)
    }
}

#[cfg(feature = "stub-gen")]
impl<T, C: PayloadContract> PyStubType for Payload<T, C> {
    fn type_output() -> TypeInfo {
        C::stub()
    }
}

impl<T, C> ToPyObject for Payload<T, C> {
    fn to_object(&self, py: Python<'_>) -> PyObject {
        self.0.clone_ref(py).into_any()
    }
}

impl<T, C> IntoPy<PyObject> for Payload<T, C> {
    fn into_py(self, _py: Python<'_>) -> PyObject {
        self.0.into_any()
    }
}

impl<'py, T: PyTypeCheck, C: PayloadContract> FromPyObject<'py> for Payload<T, C> {
    fn extract_bound(value: &Bound<'py, PyAny>) -> PyResult<Self> {
        let typed = value.downcast::<T>()?;
        C::validate(value)?;
        Ok(Self::new(typed.clone().unbind()))
    }
}

macro_rules! contract {
    ($name:ident, $annotation:literal $(, $import:literal)* $(;)?) => {
        pub(crate) struct $name;
        impl $crate::payload::PayloadContract for $name {
            #[cfg(feature = "stub-gen")]
            fn stub() -> pyo3_stub_gen::TypeInfo {
                $crate::stubs::stub_type($annotation, &[$($import),*])
            }
        }
    };
    ($name:ident, $module:literal => $class:literal) => {
        pub(crate) struct $name;
        impl $crate::payload::PayloadContract for $name {
            #[cfg(feature = "stub-gen")]
            fn stub() -> pyo3_stub_gen::TypeInfo {
                $crate::stubs::stub_type(concat!($module, ".", $class), &[$module])
            }

            fn validate(value: &Bound<'_, PyAny>) -> PyResult<()> {
                static CLASS: pyo3::sync::GILOnceCell<PyObject> = pyo3::sync::GILOnceCell::new();
                let py = value.py();
                let class = CLASS.get_or_try_init(py, || -> PyResult<_> {
                    Ok(py.import_bound($module)?.getattr($class)?.unbind())
                })?;
                if !value.is_instance(class.bind(py))? {
                    return Err($crate::errors::NativeError::validation(concat!("Expected ", $class)).into());
                }
                Ok(())
            }
        }
    };
}

pub(crate) use contract;

contract!(SensitiveMetadata, "lx_anonymizer.sensitive_meta_interface" => "SensitiveMeta");
