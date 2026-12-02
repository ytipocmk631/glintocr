use glintocr_core::{
    CpuMemoryMode, CudnnConvAlgoSearch, CustomModelRegistry, ExecutionProvider,
    GlintOCR as CoreGlintOCR, LayoutMode, LimitType, OcrConfig, OcrResult as CoreOcrResult,
    OcrTimings as CoreOcrTimings, TextLine as CoreTextLine, draw_ocr_boxes,
};
use image::RgbImage;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyList};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

// ---------------------------------------------------------------------------
// Thread-safe RAII worker pool (allows true parallel inference without GIL)
// ---------------------------------------------------------------------------

struct EnginePool {
    idle: Mutex<Vec<CoreGlintOCR>>,
    available: Condvar,
    vocab_size: usize,
    workers: usize,
    active_providers: HashMap<String, String>,
}

struct WorkerGuard<'a> {
    pool: &'a EnginePool,
    engine: Option<CoreGlintOCR>,
}

impl Drop for WorkerGuard<'_> {
    fn drop(&mut self) {
        if let Some(engine) = self.engine.take() {
            let mut guard = self.pool.idle.lock().unwrap_or_else(|e| e.into_inner());
            guard.push(engine);
            self.pool.available.notify_one();
        }
    }
}

impl EnginePool {
    fn new(config: OcrConfig, workers: usize) -> PyResult<Self> {
        let workers = workers.max(1);
        let mut engines = Vec::with_capacity(workers);
        let mut vocab_size = 0;
        let mut active_providers = HashMap::new();
        for _ in 0..workers {
            let eng = CoreGlintOCR::new(config.clone())
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            vocab_size = eng.vocab_size();
            if active_providers.is_empty() {
                active_providers = eng
                    .active_providers()
                    .into_iter()
                    .map(|(k, v)| (k.to_string(), v.to_string()))
                    .collect();
            }
            engines.push(eng);
        }
        Ok(Self {
            idle: Mutex::new(engines),
            available: Condvar::new(),
            vocab_size,
            workers,
            active_providers,
        })
    }

    fn checkout(&self) -> WorkerGuard<'_> {
        let mut guard = self.idle.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(engine) = guard.pop() {
                return WorkerGuard {
                    pool: self,
                    engine: Some(engine),
                };
            }
            guard = self
                .available
                .wait(guard)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    fn run_input(&self, input: ImageInput) -> PyResult<CoreOcrResult> {
        let mut guard = self.checkout();
        let eng = guard.engine.as_mut().expect("worker present");
        let res = match input {
            ImageInput::Path(p) => eng.ocr_path(&p),
            ImageInput::Encoded(bytes) => eng.ocr_bytes(&bytes),
            ImageInput::Rgb(img) => eng.ocr_rgb(&img),
        };
        res.map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn run_single_line(&self, input: ImageInput, rotate_tall: bool) -> PyResult<(String, f32)> {
        let img = input.into_rgb()?;
        let mut guard = self.checkout();
        let eng = guard.engine.as_mut().expect("worker present");
        eng.recognize_rgb(&img, rotate_tall)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn run_lines(
        &self,
        inputs: Vec<ImageInput>,
        rotate_tall: bool,
    ) -> PyResult<Vec<(String, f32)>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let crops: Vec<RgbImage> = if inputs.len() >= 4 {
            inputs
                .into_par_iter()
                .map(ImageInput::into_rgb)
                .collect::<PyResult<Vec<_>>>()?
        } else {
            inputs
                .into_iter()
                .map(ImageInput::into_rgb)
                .collect::<PyResult<Vec<_>>>()?
        };
        let mut guard = self.checkout();
        let eng = guard.engine.as_mut().expect("worker present");
        eng.recognize_crops(&crops, rotate_tall)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}

// ---------------------------------------------------------------------------
// Unified Python image input extraction (Path / bytes / PIL.Image / ndarray)
// ---------------------------------------------------------------------------

enum ImageInput {
    Path(PathBuf),
    Encoded(Vec<u8>),
    Rgb(RgbImage),
}

impl ImageInput {
    fn into_rgb(self) -> PyResult<RgbImage> {
        match self {
            Self::Rgb(img) => Ok(img),
            Self::Path(p) => image::ImageReader::open(&p)
                .map_err(|e| {
                    PyRuntimeError::new_err(format!("Failed to open {}: {e}", p.display()))
                })?
                .with_guessed_format()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .decode()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
                .map(|img| img.into_rgb8()),
            Self::Encoded(bytes) => image::load_from_memory(&bytes)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
                .map(|img| img.into_rgb8()),
        }
    }
}

fn extract_image_input(py: Python<'_>, obj: &Bound<'_, PyAny>, bgr: bool) -> PyResult<ImageInput> {
    // 1. str or pathlib.Path / os.PathLike
    if let Ok(path) = obj.extract::<PathBuf>() {
        return Ok(ImageInput::Path(path));
    }

    // 2. Encoded bytes / bytearray
    if let Ok(b) = obj.downcast::<PyBytes>() {
        return Ok(ImageInput::Encoded(b.as_bytes().to_vec()));
    }
    if let Ok(ba) = obj.downcast::<PyByteArray>() {
        return Ok(ImageInput::Encoded(ba.to_vec()));
    }

    // 3. Buffer protocol: NumPy/OpenCV HxWx3 uint8 ndarray (zero-copy slice read!) or 1D memoryview
    if let Ok(buf) = PyBuffer::<u8>::get(obj) {
        let shape = buf.shape();
        if shape.len() == 1 {
            let bytes = buf.to_vec(py)?;
            return Ok(ImageInput::Encoded(bytes));
        }
        if shape.len() == 3 && shape[2] == 3 {
            let (h, w) = (shape[0] as u32, shape[1] as u32);
            let rgb = if let Some(ro_cells) = buf.as_slice(py) {
                // SAFETY: PyBuffer<u8> holds a valid view while GIL is held; read bytes without calling .tobytes().
                let raw: Vec<u8> = ro_cells.iter().map(|c| c.get()).collect();
                raw_to_rgb(w, h, raw, bgr)?
            } else {
                raw_to_rgb(w, h, buf.to_vec(py)?, bgr)?
            };
            return Ok(ImageInput::Rgb(rgb));
        }
        return Err(PyValueError::new_err(format!(
            "Unsupported buffer shape {shape:?}: expected 1D encoded bytes or HxWx3 uint8 array"
        )));
    }

    // 4. PIL.Image.Image (duck-typed, no hard Pillow dependency)
    if obj.hasattr("convert")? && obj.hasattr("size")? && obj.hasattr("mode")? {
        let mode: String = obj.getattr("mode")?.extract()?;
        let rgb_obj = if mode == "RGB" {
            obj.clone()
        } else {
            obj.call_method1("convert", ("RGB",))?
        };
        let (w, h): (u32, u32) = rgb_obj.getattr("size")?.extract()?;
        let raw: Vec<u8> = rgb_obj.call_method0("tobytes")?.extract()?;
        return Ok(ImageInput::Rgb(raw_to_rgb(w, h, raw, false)?));
    }

    Err(PyValueError::new_err(
        "Unsupported image input: expected str, Path, bytes, numpy.ndarray (HxWx3 uint8), or PIL.Image",
    ))
}

fn raw_to_rgb(width: u32, height: u32, mut buf: Vec<u8>, bgr: bool) -> PyResult<RgbImage> {
    let expected = (width as usize) * (height as usize) * 3;
    if buf.len() != expected {
        return Err(PyValueError::new_err(format!(
            "Expected {expected} bytes for {width}x{height}x3 image, got {}",
            buf.len()
        )));
    }
    if bgr {
        for px in buf.as_chunks_mut::<3>().0 {
            px.swap(0, 2);
        }
    }
    RgbImage::from_raw(width, height, buf)
        .ok_or_else(|| PyValueError::new_err("Invalid image dimensions"))
}

// ---------------------------------------------------------------------------
// Typed Python result classes: TextLine, OcrTimings, OcrResult
// ---------------------------------------------------------------------------

#[pyclass(name = "TextLine", frozen)]
#[derive(Clone)]
struct PyTextLine {
    inner: CoreTextLine,
}

#[pymethods]
impl PyTextLine {
    #[getter]
    fn text(&self) -> &str {
        &self.inner.text
    }

    #[getter]
    fn confidence(&self) -> f32 {
        self.inner.confidence
    }

    /// Alias for `confidence`.
    #[getter]
    fn score(&self) -> f32 {
        self.inner.confidence
    }

    #[getter]
    fn det_score(&self) -> f32 {
        self.inner.det_score
    }

    #[getter]
    fn bbox(&self) -> [[f32; 2]; 4] {
        self.inner.bbox
    }

    /// Axis-aligned bounding rectangle `(x_min, y_min, x_max, y_max)`.
    #[getter]
    fn rect(&self) -> (f32, f32, f32, f32) {
        let mut x0 = f32::INFINITY;
        let mut y0 = f32::INFINITY;
        let mut x1 = f32::NEG_INFINITY;
        let mut y1 = f32::NEG_INFINITY;
        for &[x, y] in &self.inner.bbox {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
        (x0, y0, x1, y1)
    }

    #[getter]
    fn angle(&self) -> Option<i32> {
        self.inner.angle
    }

    #[getter]
    fn angle_score(&self) -> Option<f32> {
        self.inner.angle_score
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("text", &self.inner.text)?;
        d.set_item("confidence", self.inner.confidence)?;
        d.set_item("det_score", self.inner.det_score)?;
        d.set_item("bbox", self.inner.bbox)?;
        d.set_item("angle", self.inner.angle)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "TextLine(text={:?}, confidence={:.3})",
            self.inner.text, self.inner.confidence
        )
    }

    fn __str__(&self) -> &str {
        &self.inner.text
    }
}

#[pyclass(name = "OcrTimings", frozen)]
#[derive(Clone)]
struct PyOcrTimings {
    inner: CoreOcrTimings,
}

#[pymethods]
impl PyOcrTimings {
    #[getter]
    fn det_preprocess_ms(&self) -> f64 {
        self.inner.det_preprocess_ms
    }
    #[getter]
    fn det_infer_ms(&self) -> f64 {
        self.inner.det_infer_ms
    }
    #[getter]
    fn det_postprocess_ms(&self) -> f64 {
        self.inner.det_postprocess_ms
    }
    #[getter]
    fn crop_ms(&self) -> f64 {
        self.inner.crop_ms
    }
    #[getter]
    fn cls_ms(&self) -> f64 {
        self.inner.cls_ms
    }
    #[getter]
    fn rec_preprocess_ms(&self) -> f64 {
        self.inner.rec_preprocess_ms
    }
    #[getter]
    fn rec_infer_ms(&self) -> f64 {
        self.inner.rec_infer_ms
    }
    #[getter]
    fn rec_decode_ms(&self) -> f64 {
        self.inner.rec_decode_ms
    }
    #[getter]
    fn total_ms(&self) -> f64 {
        self.inner.total_ms
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("det_preprocess_ms", self.inner.det_preprocess_ms)?;
        d.set_item("det_infer_ms", self.inner.det_infer_ms)?;
        d.set_item("det_postprocess_ms", self.inner.det_postprocess_ms)?;
        d.set_item("crop_ms", self.inner.crop_ms)?;
        d.set_item("cls_ms", self.inner.cls_ms)?;
        d.set_item("rec_preprocess_ms", self.inner.rec_preprocess_ms)?;
        d.set_item("rec_infer_ms", self.inner.rec_infer_ms)?;
        d.set_item("rec_decode_ms", self.inner.rec_decode_ms)?;
        d.set_item("total_ms", self.inner.total_ms)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "OcrTimings(total_ms={:.2}, det_infer_ms={:.2}, rec_infer_ms={:.2})",
            self.inner.total_ms, self.inner.det_infer_ms, self.inner.rec_infer_ms
        )
    }
}

#[pyclass(name = "OcrResult", frozen)]
#[derive(Clone)]
struct PyOcrResult {
    inner: CoreOcrResult,
    default_mode: LayoutMode,
}

#[pymethods]
impl PyOcrResult {
    #[getter]
    fn lines(&self) -> Vec<PyTextLine> {
        self.inner
            .lines
            .iter()
            .cloned()
            .map(|inner| PyTextLine { inner })
            .collect()
    }

    #[getter]
    fn texts(&self) -> Vec<String> {
        self.inner.lines.iter().map(|l| l.text.clone()).collect()
    }

    #[getter]
    fn scores(&self) -> Vec<f32> {
        self.inner.lines.iter().map(|l| l.confidence).collect()
    }

    /// Formatted text using the mode selected during inference.
    #[getter]
    fn text(&self) -> String {
        self.inner.format_text(self.default_mode)
    }

    /// Reformat the already-recognized lines into `raw`, `line`, `para`, or `layout` with zero re-inference.
    #[pyo3(signature = (mode = "para"))]
    fn as_text(&self, mode: &str) -> PyResult<String> {
        Ok(self.inner.format_text(parse_mode(mode)?))
    }

    #[getter]
    fn image_width(&self) -> u32 {
        self.inner.image_width
    }

    #[getter]
    fn image_height(&self) -> u32 {
        self.inner.image_height
    }

    #[getter]
    fn timings(&self) -> PyOcrTimings {
        PyOcrTimings {
            inner: self.inner.timings.clone(),
        }
    }

    #[pyo3(signature = (mode = None))]
    fn to_dict<'py>(&self, py: Python<'py>, mode: Option<&str>) -> PyResult<Bound<'py, PyDict>> {
        let m = match mode {
            Some(s) => parse_mode(s)?,
            None => self.default_mode,
        };
        let d = PyDict::new(py);
        d.set_item("image_width", self.inner.image_width)?;
        d.set_item("image_height", self.inner.image_height)?;
        d.set_item("text", self.inner.format_text(m))?;
        let lines = PyList::empty(py);
        for l in &self.inner.lines {
            lines.append(PyTextLine { inner: l.clone() }.to_dict(py)?)?;
        }
        d.set_item("lines", lines)?;
        d.set_item(
            "timings",
            PyOcrTimings {
                inner: self.inner.timings.clone(),
            }
            .to_dict(py)?,
        )?;
        Ok(d)
    }

    #[pyo3(signature = (pretty = false))]
    fn to_json(&self, pretty: bool) -> PyResult<String> {
        let s = if pretty {
            serde_json::to_string_pretty(&self.inner)
        } else {
            serde_json::to_string(&self.inner)
        };
        s.map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// Convert into classic PaddleOCR / OnnxOCR nested list format: `[[[bbox, (text, score)], ...]]`.
    fn to_paddle_format<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let inner = PyList::empty(py);
        for line in &self.inner.lines {
            let pts = PyList::empty(py);
            for &[x, y] in &line.bbox {
                pts.append(PyList::new(py, [x, y])?)?;
            }
            let entry = PyList::empty(py);
            entry.append(pts)?;
            entry.append((line.text.as_str(), line.confidence))?;
            inner.append(entry)?;
        }
        let outer = PyList::empty(py);
        outer.append(inner)?;
        Ok(outer)
    }

    /// Draw detected bounding boxes onto `src_image` and write to `output_path`.
    #[pyo3(signature = (src_image, output_path, bgr = true))]
    fn save_vis(
        &self,
        py: Python<'_>,
        src_image: &Bound<'_, PyAny>,
        output_path: PathBuf,
        bgr: bool,
    ) -> PyResult<()> {
        let input = extract_image_input(py, src_image, bgr)?;
        let lines = self.inner.lines.clone();
        py.allow_threads(move || {
            let rgb = match input {
                ImageInput::Path(p) => image::ImageReader::open(&p)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                    .with_guessed_format()
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                    .decode()
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                    .into_rgb8(),
                ImageInput::Encoded(b) => image::load_from_memory(&b)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                    .into_rgb8(),
                ImageInput::Rgb(img) => img,
            };
            draw_ocr_boxes(&rgb, &lines)
                .save(&output_path)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
        })
    }

    fn __len__(&self) -> usize {
        self.inner.lines.len()
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let list = PyList::new(py, self.lines())?;
        list.call_method0("__iter__")
    }

    fn __str__(&self) -> String {
        self.text()
    }

    fn __repr__(&self) -> String {
        format!(
            "OcrResult(lines={}, size={}x{}, total_ms={:.1})",
            self.inner.lines.len(),
            self.inner.image_width,
            self.inner.image_height,
            self.inner.timings.total_ms
        )
    }
}

// ---------------------------------------------------------------------------
// Main OCR Engine class
// ---------------------------------------------------------------------------

#[pyclass(name = "OCR")]
struct PyOCR {
    pool: Arc<EnginePool>,
    preset: String,
}

#[pymethods]
impl PyOCR {
    #[new]
    #[pyo3(signature = (
        preset = "ppocrv6-small",
        use_cls = false,
        provider = "cpu",
        threads = None,
        workers = 1,
        enable_cpu_mem_arena = false,
        ort_lib = None,
        cache_dir = None,
        models_config = None,
        det_model = None,
        rec_model = None,
        cls_model = None,
        dict_path = None,
        use_hf = false,
        drop_score = None,
        det_limit_type = None,
        det_limit_side_len = None,
        det_use_dilation = None,
        det_mean = None,
        det_std = None,
        rec_batch_size = None,
        cpu_memory_mode = None,
        cudnn_conv_algo_search = None,
        cudnn_conv_use_max_workspace = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        preset: &str,
        use_cls: bool,
        provider: &str,
        threads: Option<usize>,
        workers: usize,
        enable_cpu_mem_arena: bool,
        ort_lib: Option<PathBuf>,
        cache_dir: Option<PathBuf>,
        models_config: Option<PathBuf>,
        det_model: Option<PathBuf>,
        rec_model: Option<PathBuf>,
        cls_model: Option<PathBuf>,
        dict_path: Option<PathBuf>,
        use_hf: bool,
        drop_score: Option<f32>,
        det_limit_type: Option<&str>,
        det_limit_side_len: Option<u32>,
        det_use_dilation: Option<bool>,
        det_mean: Option<Vec<f32>>,
        det_std: Option<Vec<f32>>,
        rec_batch_size: Option<usize>,
        cpu_memory_mode: Option<&str>,
        cudnn_conv_algo_search: Option<&str>,
        cudnn_conv_use_max_workspace: Option<bool>,
    ) -> PyResult<Self> {
        let provider_enum: ExecutionProvider = provider.parse().map_err(PyValueError::new_err)?;
        let resolved_ort_lib = ort_lib.or_else(|| detect_python_ort_dylib(py, provider_enum));
        let overrides = OcrOverrides {
            drop_score,
            det_limit_type,
            det_limit_side_len,
            det_use_dilation,
            det_mean,
            det_std,
            rec_batch_size,
            cpu_memory_mode,
            cudnn_conv_algo_search,
            cudnn_conv_use_max_workspace,
        };
        let cfg = build_ocr_config(
            preset,
            use_cls,
            provider_enum,
            threads,
            enable_cpu_mem_arena,
            resolved_ort_lib,
            cache_dir,
            models_config,
            det_model,
            rec_model,
            cls_model,
            dict_path,
            use_hf,
            overrides,
        )?;
        let pool = EnginePool::new(cfg, workers)?;
        Ok(Self {
            pool: Arc::new(pool),
            preset: preset.to_string(),
        })
    }

    /// Unified OCR entry point: accepts `str`, `Path`, `bytes`, `np.ndarray` (HxWx3), or `PIL.Image`.
    /// Releases the GIL during inference and returns a typed `OcrResult`.
    #[pyo3(signature = (image, mode = "raw", bgr = true))]
    fn __call__(
        &self,
        py: Python<'_>,
        image: &Bound<'_, PyAny>,
        mode: &str,
        bgr: bool,
    ) -> PyResult<PyOcrResult> {
        let default_mode = parse_mode(mode)?;
        let input = extract_image_input(py, image, bgr)?;
        let pool = Arc::clone(&self.pool);
        let inner = py.allow_threads(move || pool.run_input(input))?;
        Ok(PyOcrResult {
            inner,
            default_mode,
        })
    }

    /// Recognize a single pre-cropped text line directly, bypassing detection and classification (GIL released).
    #[pyo3(signature = (image, bgr = true, rotate_tall = true))]
    fn ocr_single_line(
        &self,
        py: Python<'_>,
        image: &Bound<'_, PyAny>,
        bgr: bool,
        rotate_tall: bool,
    ) -> PyResult<(String, f32)> {
        let input = extract_image_input(py, image, bgr)?;
        let pool = Arc::clone(&self.pool);
        py.allow_threads(move || pool.run_single_line(input, rotate_tall))
    }

    /// Recognize a batch of pre-cropped text lines directly, bypassing detection and classification (GIL released).
    #[pyo3(signature = (images, bgr = true, rotate_tall = true))]
    fn ocr_lines(
        &self,
        py: Python<'_>,
        images: Vec<Bound<'_, PyAny>>,
        bgr: bool,
        rotate_tall: bool,
    ) -> PyResult<Vec<(String, f32)>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let mut inputs = Vec::with_capacity(images.len());
        for obj in &images {
            inputs.push(extract_image_input(py, obj, bgr)?);
        }
        let pool = Arc::clone(&self.pool);
        py.allow_threads(move || pool.run_lines(inputs, rotate_tall))
    }

    /// Parallel batch OCR executed natively across the internal Rust worker pool (GIL released).
    #[pyo3(signature = (images, mode = "raw", bgr = true))]
    fn batch(
        &self,
        py: Python<'_>,
        images: Vec<Bound<'_, PyAny>>,
        mode: &str,
        bgr: bool,
    ) -> PyResult<Vec<PyOcrResult>> {
        let default_mode = parse_mode(mode)?;
        let mut inputs = Vec::with_capacity(images.len());
        for obj in &images {
            inputs.push(extract_image_input(py, obj, bgr)?);
        }

        let pool = Arc::clone(&self.pool);
        let results: PyResult<Vec<CoreOcrResult>> = py.allow_threads(move || {
            if pool.workers > 1 && inputs.len() > 1 {
                inputs
                    .into_par_iter()
                    .map(|inp| pool.run_input(inp))
                    .collect()
            } else {
                inputs.into_iter().map(|inp| pool.run_input(inp)).collect()
            }
        });

        Ok(results?
            .into_iter()
            .map(|inner| PyOcrResult {
                inner,
                default_mode,
            })
            .collect())
    }

    /// Drop-in compatibility method returning classic PaddleOCR / OnnxOCR nested list format:
    /// `[[[box_pts, (text, score)], ...]]`.
    #[pyo3(signature = (image, bgr = true))]
    fn ocr<'py>(
        &self,
        py: Python<'py>,
        image: &Bound<'py, PyAny>,
        bgr: bool,
    ) -> PyResult<Bound<'py, PyList>> {
        let res = self.__call__(py, image, "raw", bgr)?;
        res.to_paddle_format(py)
    }

    /// Return the actual active ONNX Runtime execution provider registered for each model
    /// (`{"det": ..., "rec": ..., "cls": ...}`; `"cls"` is omitted when disabled).
    fn active_providers(&self) -> HashMap<String, String> {
        self.pool.active_providers.clone()
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.pool.vocab_size
    }

    #[getter]
    fn workers(&self) -> usize {
        self.pool.workers
    }

    #[getter]
    fn preset(&self) -> &str {
        &self.preset
    }

    fn __repr__(&self) -> String {
        format!(
            "OCR(preset={:?}, workers={}, vocab_size={})",
            self.preset, self.pool.workers, self.pool.vocab_size
        )
    }
}

// ---------------------------------------------------------------------------
// Module-level one-liners with cached default engine per (preset, use_cls, provider)
// ---------------------------------------------------------------------------

type CacheKey = (String, bool, String);
static ENGINE_CACHE: OnceLock<Mutex<HashMap<CacheKey, Arc<EnginePool>>>> = OnceLock::new();

fn cached_pool(
    py: Python<'_>,
    preset: &str,
    use_cls: bool,
    provider: &str,
) -> PyResult<Arc<EnginePool>> {
    let provider_enum: ExecutionProvider = provider.parse().map_err(PyValueError::new_err)?;
    let map_lock = ENGINE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (
        preset.to_string(),
        use_cls,
        provider.trim().to_ascii_lowercase(),
    );

    if let Some(existing) = map_lock
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .cloned()
    {
        return Ok(existing);
    }

    let ort_lib = detect_python_ort_dylib(py, provider_enum);
    let cfg = build_ocr_config(
        preset,
        use_cls,
        provider_enum,
        None,
        false,
        ort_lib,
        None,
        None,
        None,
        None,
        None,
        None,
        false,
        OcrOverrides::default(),
    )?;
    let pool = Arc::new(EnginePool::new(cfg, 1)?);
    let mut guard = map_lock.lock().unwrap_or_else(|e| e.into_inner());
    Ok(Arc::clone(guard.entry(key).or_insert(pool)))
}

/// One-liner OCR returning structured `OcrResult` (reuses a cached engine).
#[pyfunction]
#[pyo3(signature = (image, preset = "ppocrv6-small", mode = "para", use_cls = false, bgr = true, provider = "cpu"))]
fn read(
    py: Python<'_>,
    image: &Bound<'_, PyAny>,
    preset: &str,
    mode: &str,
    use_cls: bool,
    bgr: bool,
    provider: &str,
) -> PyResult<PyOcrResult> {
    let default_mode = parse_mode(mode)?;
    let input = extract_image_input(py, image, bgr)?;
    let pool = cached_pool(py, preset, use_cls, provider)?;
    let inner = py.allow_threads(move || pool.run_input(input))?;
    Ok(PyOcrResult {
        inner,
        default_mode,
    })
}

/// One-liner text extraction returning formatted plain text directly.
#[pyfunction]
#[pyo3(signature = (image, preset = "ppocrv6-small", mode = "para", use_cls = false, bgr = true, provider = "cpu"))]
fn read_text(
    py: Python<'_>,
    image: &Bound<'_, PyAny>,
    preset: &str,
    mode: &str,
    use_cls: bool,
    bgr: bool,
    provider: &str,
) -> PyResult<String> {
    Ok(read(py, image, preset, mode, use_cls, bgr, provider)?.text())
}

// ---------------------------------------------------------------------------
// Auto-detect Python `onnxruntime` / `onnxruntime-gpu` shared library
// ---------------------------------------------------------------------------

#[cfg(feature = "load-dynamic")]
fn detect_python_ort_dylib(py: Python<'_>, provider: ExecutionProvider) -> Option<PathBuf> {
    static PYTHON_ORT_DYLIB: OnceLock<Option<PathBuf>> = OnceLock::new();
    static CUDA_DLLS_PRELOADED: OnceLock<()> = OnceLock::new();

    if std::env::var_os("ORT_DYLIB_PATH").is_some_and(|v| !v.is_empty()) {
        return None;
    }

    let ort_mod = py.import("onnxruntime").ok()?;
    let file_path: PathBuf = ort_mod.getattr("__file__").ok()?.extract().ok()?;
    let pkg_dir = file_path.parent()?;

    // Preload pip-managed CUDA/cuDNN DLLs (nvidia-*-cu12 / torch) once when GPU is requested.
    // System CUDA/cuDNN on PATH/LD_LIBRARY_PATH is loaded natively by ORT without preload_dlls().
    if provider != ExecutionProvider::Cpu && CUDA_DLLS_PRELOADED.get().is_none() {
        let site_packages = pkg_dir.parent();
        let has_nvidia_dir = site_packages.is_some_and(|site| site.join("nvidia").is_dir());
        let has_torch_dir = site_packages.is_some_and(|site| site.join("torch").is_dir());

        // On Windows, prepend site-packages/nvidia/**/bin (and any DLL dirs) to PATH
        // for older onnxruntime-gpu & cuDNN sub-DLL discovery.
        #[cfg(target_os = "windows")]
        if has_nvidia_dir && let Some(site) = site_packages {
            prepend_windows_nvidia_dll_dirs(py, &site.join("nvidia"));
        }

        let has_cuda_ep = ort_mod
            .call_method0("get_available_providers")
            .and_then(|v| v.extract::<Vec<String>>())
            .is_ok_and(|eps| {
                eps.iter()
                    .any(|p| p == "CUDAExecutionProvider" || p == "TensorrtExecutionProvider")
            });
        if has_cuda_ep
            && (has_nvidia_dir || has_torch_dir)
            && let Ok(preload) = ort_mod.getattr("preload_dlls")
        {
            let _ = preload.call0();
        }
        let _ = CUDA_DLLS_PRELOADED.set(());
    }

    PYTHON_ORT_DYLIB
        .get_or_init(|| {
            let capi_dir = pkg_dir.join("capi");
            #[cfg(target_os = "windows")]
            {
                let dll = capi_dir.join("onnxruntime.dll");
                if dll.exists() {
                    return Some(dll);
                }
            }
            #[cfg(target_os = "macos")]
            {
                for entry in std::fs::read_dir(&capi_dir).ok()?.flatten() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if name.starts_with("libonnxruntime") && name.ends_with(".dylib") {
                        return Some(entry.path());
                    }
                }
            }
            #[cfg(all(unix, not(target_os = "macos")))]
            {
                for entry in std::fs::read_dir(&capi_dir).ok()?.flatten() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if name.starts_with("libonnxruntime.so") {
                        return Some(entry.path());
                    }
                }
            }
            None
        })
        .clone()
}

#[cfg(all(feature = "load-dynamic", target_os = "windows"))]
fn prepend_windows_nvidia_dll_dirs(py: Python<'_>, nvidia_root: &std::path::Path) {
    fn collect_dll_dirs(dir: &std::path::Path, depth: usize, out: &mut Vec<PathBuf>) {
        if depth > 4 {
            return;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let is_bin_dir = dir
            .file_name()
            .is_some_and(|n| n.eq_ignore_ascii_case("bin"));
        let mut has_dll = false;
        let mut subdirs = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                subdirs.push(path);
            } else if !has_dll
                && path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("dll"))
            {
                has_dll = true;
            }
        }
        if is_bin_dir || has_dll {
            out.push(dir.to_path_buf());
        }
        for sub in subdirs {
            collect_dll_dirs(&sub, depth + 1, out);
        }
    }

    let mut dirs = Vec::new();
    collect_dll_dirs(nvidia_root, 0, &mut dirs);
    if dirs.is_empty() {
        return;
    }

    let Ok(os_mod) = py.import("os") else {
        return;
    };
    let Ok(environ) = os_mod.getattr("environ") else {
        return;
    };
    let existing_path: String = environ
        .call_method1("get", ("PATH", ""))
        .and_then(|v| v.extract())
        .unwrap_or_default();

    let existing_lower: Vec<String> = existing_path
        .split(';')
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_end_matches(['\\', '/']).to_ascii_lowercase())
        .collect();

    let mut to_prepend: Vec<String> = Vec::new();
    for dir in dirs {
        let s = dir.to_string_lossy().into_owned();
        let norm = s.trim_end_matches(['\\', '/']).to_ascii_lowercase();
        if !existing_lower.contains(&norm)
            && !to_prepend
                .iter()
                .any(|p| p.trim_end_matches(['\\', '/']).eq_ignore_ascii_case(&norm))
        {
            to_prepend.push(s);
        }
    }

    if !to_prepend.is_empty() {
        let new_path = if existing_path.is_empty() {
            to_prepend.join(";")
        } else {
            format!("{};{existing_path}", to_prepend.join(";"))
        };
        let _ = environ.set_item("PATH", new_path);
    }
}

#[cfg(not(feature = "load-dynamic"))]
fn detect_python_ort_dylib(_py: Python<'_>, _provider: ExecutionProvider) -> Option<PathBuf> {
    None
}

// ---------------------------------------------------------------------------
// Helpers & module registration
// ---------------------------------------------------------------------------

#[derive(Default)]
struct OcrOverrides<'a> {
    drop_score: Option<f32>,
    det_limit_type: Option<&'a str>,
    det_limit_side_len: Option<u32>,
    det_use_dilation: Option<bool>,
    det_mean: Option<Vec<f32>>,
    det_std: Option<Vec<f32>>,
    rec_batch_size: Option<usize>,
    cpu_memory_mode: Option<&'a str>,
    cudnn_conv_algo_search: Option<&'a str>,
    cudnn_conv_use_max_workspace: Option<bool>,
}

#[allow(clippy::too_many_arguments)]
fn build_ocr_config(
    preset: &str,
    use_cls: bool,
    provider: ExecutionProvider,
    threads: Option<usize>,
    enable_cpu_mem_arena: bool,
    ort_lib: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    models_config: Option<PathBuf>,
    det_model: Option<PathBuf>,
    rec_model: Option<PathBuf>,
    cls_model: Option<PathBuf>,
    dict_path: Option<PathBuf>,
    use_hf: bool,
    overrides: OcrOverrides<'_>,
) -> PyResult<OcrConfig> {
    let mut cfg = OcrConfig::default()
        .with_cls(use_cls || cls_model.is_some())
        .with_provider(provider)
        .with_cpu_arena(enable_cpu_mem_arena);
    if let Some(t) = threads {
        cfg = cfg.with_threads(t);
    }
    if let Some(lib) = ort_lib {
        cfg = cfg.with_ort_dylib(lib);
    }
    if let Some(dir) = cache_dir {
        cfg = cfg.with_cache_dir(dir);
    }
    cfg.runtime.use_huggingface_mirror = use_hf;

    let registry = CustomModelRegistry::load(models_config.as_deref(), &cfg.runtime)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    if !registry
        .apply_entry(preset, &mut cfg)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
    {
        cfg.preset = preset.parse().map_err(PyValueError::new_err)?;
    }

    if let Some(p) = det_model {
        cfg.det.model_path = Some(p);
    }
    if let Some(p) = rec_model {
        cfg.rec.model_path = Some(p);
    }
    if let Some(p) = cls_model {
        cfg.cls.model_path = Some(p);
        cfg.cls.enabled = true;
    }
    if let Some(p) = dict_path {
        cfg.rec.dict_path = Some(p);
    }

    if let Some(score) = overrides.drop_score {
        if !score.is_finite() || score < 0.0 {
            return Err(PyValueError::new_err(
                "drop_score must be a finite number >= 0.0",
            ));
        }
        cfg.rec.score_thresh = score;
    }
    if let Some(lt) = overrides.det_limit_type {
        cfg.det.limit_type = lt.parse::<LimitType>().map_err(PyValueError::new_err)?;
    }
    if let Some(side) = overrides.det_limit_side_len {
        if side == 0 {
            return Err(PyValueError::new_err("det_limit_side_len must be >= 1"));
        }
        cfg.det.limit_side_len = side;
    }
    if let Some(dil) = overrides.det_use_dilation {
        cfg.det.use_dilation = dil;
    }
    if let Some(mean) = overrides.det_mean {
        if mean.len() != 3 || mean.iter().any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err(
                "det_mean must be a sequence of 3 finite floats",
            ));
        }
        cfg.det.mean = [mean[0], mean[1], mean[2]];
    }
    if let Some(std) = overrides.det_std {
        if std.len() != 3 || std.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(PyValueError::new_err(
                "det_std must be a sequence of 3 finite floats > 0",
            ));
        }
        cfg.det.std = [std[0], std[1], std[2]];
    }
    if let Some(bs) = overrides.rec_batch_size {
        if bs < 1 {
            return Err(PyValueError::new_err("rec_batch_size must be >= 1"));
        }
        cfg.rec.batch_size = bs;
        cfg.rec.explicit_batch_size = true;
    }
    if let Some(mode) = overrides.cpu_memory_mode {
        cfg.runtime.cpu_memory_mode = Some(
            mode.parse::<CpuMemoryMode>()
                .map_err(PyValueError::new_err)?,
        );
    }
    if let Some(algo) = overrides.cudnn_conv_algo_search {
        cfg.runtime.cudnn_conv_algo_search = Some(
            algo.parse::<CudnnConvAlgoSearch>()
                .map_err(PyValueError::new_err)?,
        );
    }
    if let Some(max_ws) = overrides.cudnn_conv_use_max_workspace {
        cfg.runtime.cudnn_conv_use_max_workspace = Some(max_ws);
    }

    Ok(cfg)
}

fn parse_mode(mode: &str) -> PyResult<LayoutMode> {
    mode.parse().map_err(PyValueError::new_err)
}

#[pymodule]
fn glintocr(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyOCR>()?;
    m.add_class::<PyOcrResult>()?;
    m.add_class::<PyTextLine>()?;
    m.add_class::<PyOcrTimings>()?;
    m.add_function(wrap_pyfunction!(read, m)?)?;
    m.add_function(wrap_pyfunction!(read_text, m)?)?;
    Ok(())
}
