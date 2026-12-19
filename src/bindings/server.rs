//! PyO3 bindings for `WriterServer`.

use super::{session_closed_err, storage_err};
use crate::{PublicationDiagnostics, WriterServer, WriterServerHandle};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;
use std::sync::Mutex;

enum PyWriterServerState {
    Bound(WriterServer),
    Running(WriterServerHandle),
    Stopped,
}

#[pyclass(name = "WriterServer", module = "cortex_memory", frozen)]
pub(super) struct PyWriterServer {
    endpoint: String,
    state: Mutex<PyWriterServerState>,
}

#[pymethods]
impl PyWriterServer {
    #[new]
    #[pyo3(signature = (path, bind_addr="127.0.0.1:0"))]
    fn new(py: Python<'_>, path: PathBuf, bind_addr: &str) -> PyResult<Self> {
        let server = py.detach(|| WriterServer::bind(path, bind_addr))?;
        let endpoint = server.endpoint().to_owned();
        Ok(Self {
            endpoint,
            state: Mutex::new(PyWriterServerState::Bound(server)),
        })
    }

    #[getter]
    fn endpoint(&self) -> &str {
        &self.endpoint
    }

    #[getter]
    fn closed(&self) -> PyResult<bool> {
        let guard = self
            .state
            .lock()
            .map_err(|_| storage_err("writer server lock poisoned"))?;
        Ok(matches!(*guard, PyWriterServerState::Stopped))
    }

    fn start(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| storage_err("writer server lock poisoned"))?;
            match std::mem::replace(&mut *guard, PyWriterServerState::Stopped) {
                PyWriterServerState::Bound(server) => {
                    let handle = server.start_background();
                    *guard = PyWriterServerState::Running(handle);
                    Ok(self.endpoint.clone())
                }
                PyWriterServerState::Running(handle) => {
                    *guard = PyWriterServerState::Running(handle);
                    Ok(self.endpoint.clone())
                }
                PyWriterServerState::Stopped => {
                    Err(session_closed_err("WriterServer is already closed"))
                }
            }
        })
    }

    fn serve_forever(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            let server = {
                let mut guard = self
                    .state
                    .lock()
                    .map_err(|_| storage_err("writer server lock poisoned"))?;
                match std::mem::replace(&mut *guard, PyWriterServerState::Stopped) {
                    PyWriterServerState::Bound(srv) => srv,
                    PyWriterServerState::Running(handle) => {
                        *guard = PyWriterServerState::Running(handle);
                        return Err(storage_err(
                            "WriterServer is already running in the background",
                        ));
                    }
                    PyWriterServerState::Stopped => {
                        return Err(session_closed_err("WriterServer is already closed"));
                    }
                }
            };
            server.serve()?;
            Ok(())
        })
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| storage_err("writer server lock poisoned"))?;
            let prev = std::mem::replace(&mut *guard, PyWriterServerState::Stopped);
            if let PyWriterServerState::Running(mut handle) = prev {
                handle.shutdown();
            }
            Ok(())
        })
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let stats = py.detach(|| {
            let guard = self
                .state
                .lock()
                .map_err(|_| storage_err("writer server lock poisoned"))?;
            let st = match &*guard {
                PyWriterServerState::Bound(s) => Some(s.stats()),
                PyWriterServerState::Running(h) => Some(h.stats()),
                PyWriterServerState::Stopped => None,
            };
            Ok::<_, PyErr>(st)
        })?;
        let d = PyDict::new(py);
        if let Some(st) = stats {
            d.set_item("total_requests", st.total_requests)?;
            d.set_item("total_memories", st.total_memories)?;
            d.set_item("active_connections", st.active_connections)?;
            d.set_item(
                "publication_pending_responses",
                st.publication_pending_responses,
            )?;
            d.set_item("reconcile_requests", st.reconcile_requests)?;
            d.set_item("running", true)?;
        } else {
            d.set_item("total_requests", 0u64)?;
            d.set_item("total_memories", 0u64)?;
            d.set_item("active_connections", 0u64)?;
            d.set_item("publication_pending_responses", 0u64)?;
            d.set_item("reconcile_requests", 0u64)?;
            d.set_item("running", false)?;
        }
        Ok(d)
    }

    fn publication_diagnostics(
        &self,
        py: Python<'_>,
        scope: &str,
    ) -> PyResult<Option<PublicationDiagnostics>> {
        py.detach(|| {
            let guard = self
                .state
                .lock()
                .map_err(|_| storage_err("writer server lock poisoned"))?;
            let diag = match &*guard {
                PyWriterServerState::Bound(s) => s.publication_diagnostics(scope),
                PyWriterServerState::Running(h) => h.publication_diagnostics(scope),
                PyWriterServerState::Stopped => None,
            };
            Ok(diag)
        })
    }

    fn __enter__(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<Self>> {
        slf.start(py)?;
        Ok(slf.into())
    }

    #[pyo3(signature = (_exc_type=None, _exc_val=None, _exc_tb=None))]
    fn __exit__(
        &self,
        py: Python<'_>,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        self.close(py)?;
        Ok(false)
    }
}
