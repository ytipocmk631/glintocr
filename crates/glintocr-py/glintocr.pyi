from __future__ import annotations

import os
from typing import Any, Iterator, Literal, Sequence, Union

LayoutMode = Literal["raw", "line", "para", "layout"]
Provider = Literal["cpu", "auto", "directml", "cuda", "openvino", "coreml", "tensorrt"]
DetLimitType = Literal["max", "min"]
CpuMemoryMode = Literal["balanced", "low", "default"]
CudnnConvAlgoSearch = Literal["DEFAULT", "EXHAUSTIVE", "HEURISTIC"]
PathLike = Union[str, os.PathLike[str]]
# Supports file paths (str/Path), encoded bytes/bytearray/memoryview, HxWx3 uint8 numpy.ndarray, or PIL.Image.
ImageInput = Union[PathLike, bytes, bytearray, memoryview, Any]

class TextLine:
    """Single detected and recognized text line."""

    @property
    def text(self) -> str: ...
    @property
    def confidence(self) -> float: ...
    @property
    def score(self) -> float:
        """Alias for ``confidence``."""
        ...
    @property
    def det_score(self) -> float: ...
    @property
    def bbox(self) -> list[list[float]]:
        """Four clockwise polygon vertices: ``[[x0, y0], [x1, y1], [x2, y2], [x3, y3]]``."""
        ...
    @property
    def rect(self) -> tuple[float, float, float, float]:
        """Axis-aligned bounding rectangle ``(x_min, y_min, x_max, y_max)``."""
        ...
    @property
    def angle(self) -> int | None: ...
    @property
    def angle_score(self) -> float | None: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __repr__(self) -> str: ...
    def __str__(self) -> str: ...

class OcrTimings:
    """Per-stage latency breakdown in milliseconds."""

    @property
    def det_preprocess_ms(self) -> float: ...
    @property
    def det_infer_ms(self) -> float: ...
    @property
    def det_postprocess_ms(self) -> float: ...
    @property
    def crop_ms(self) -> float: ...
    @property
    def cls_ms(self) -> float: ...
    @property
    def rec_preprocess_ms(self) -> float: ...
    @property
    def rec_infer_ms(self) -> float: ...
    @property
    def rec_decode_ms(self) -> float: ...
    @property
    def total_ms(self) -> float: ...
    def to_dict(self) -> dict[str, float]: ...
    def __repr__(self) -> str: ...

class OcrResult:
    """Typed OCR result supporting instant layout reformatting without re-running inference."""

    @property
    def lines(self) -> list[TextLine]: ...
    @property
    def texts(self) -> list[str]: ...
    @property
    def scores(self) -> list[float]: ...
    @property
    def text(self) -> str:
        """Formatted text using the layout mode selected during inference."""
        ...
    @property
    def image_width(self) -> int: ...
    @property
    def image_height(self) -> int: ...
    @property
    def timings(self) -> OcrTimings: ...
    def as_text(self, mode: LayoutMode = "para") -> str:
        """Reformat recognized lines into ``raw``, ``line``, ``para``, or ``layout`` with zero re-inference."""
        ...
    def to_dict(self, mode: LayoutMode | None = None) -> dict[str, Any]: ...
    def to_json(self, pretty: bool = False) -> str: ...
    def to_paddle_format(self) -> list[list[list[Any]]]:
        """Return classic PaddleOCR/OnnxOCR nested list ``[[[bbox, (text, score)], ...]]``."""
        ...
    def save_vis(
        self,
        src_image: ImageInput,
        output_path: PathLike,
        bgr: bool = True,
    ) -> None:
        """Draw detected boxes onto ``src_image`` and save to ``output_path``."""
        ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[TextLine]: ...
    def __str__(self) -> str: ...
    def __repr__(self) -> str: ...

class OCR:
    """Thread-safe, GIL-releasing Rust OCR engine with optional internal worker pool.

    Loads ONNX Runtime dynamically from the installed ``onnxruntime`` or ``onnxruntime-gpu``
    package (or ``ort_lib`` / ``ORT_DYLIB_PATH``), enabling CUDA/TensorRT/DirectML switching
    without recompiling Rust.
    """

    def __init__(
        self,
        preset: str = "ppocrv6-small",
        use_cls: bool = False,
        provider: Provider = "cpu",
        threads: int | None = None,
        workers: int = 1,
        enable_cpu_mem_arena: bool = False,
        ort_lib: PathLike | None = None,
        cache_dir: PathLike | None = None,
        models_config: PathLike | None = None,
        det_model: PathLike | None = None,
        rec_model: PathLike | None = None,
        cls_model: PathLike | None = None,
        dict_path: PathLike | None = None,
        use_hf: bool = False,
        drop_score: float | None = None,
        det_limit_type: DetLimitType | None = None,
        det_limit_side_len: int | None = None,
        det_use_dilation: bool | None = None,
        det_mean: Sequence[float] | None = None,
        det_std: Sequence[float] | None = None,
        rec_batch_size: int | None = None,
        cpu_memory_mode: CpuMemoryMode | None = None,
        cudnn_conv_algo_search: CudnnConvAlgoSearch | None = None,
        cudnn_conv_use_max_workspace: bool | None = None,
    ) -> None: ...
    def __call__(
        self,
        image: ImageInput,
        mode: LayoutMode = "raw",
        bgr: bool = True,
    ) -> OcrResult:
        """Run OCR on a path, bytes, numpy ndarray, or PIL.Image (releases GIL)."""
        ...
    def ocr_single_line(
        self,
        image: ImageInput,
        bgr: bool = True,
        rotate_tall: bool = True,
    ) -> tuple[str, float]:
        """Recognize a single pre-cropped text line directly, skipping detection/cls (releases GIL)."""
        ...
    def ocr_lines(
        self,
        images: Sequence[ImageInput],
        bgr: bool = True,
        rotate_tall: bool = True,
    ) -> list[tuple[str, float]]:
        """Recognize a batch of pre-cropped text lines directly, skipping detection/cls (releases GIL)."""
        ...
    def batch(
        self,
        images: Sequence[ImageInput],
        mode: LayoutMode = "raw",
        bgr: bool = True,
    ) -> list[OcrResult]:
        """Run parallel batch OCR across the internal Rust worker pool (releases GIL)."""
        ...
    def ocr(
        self,
        image: ImageInput,
        bgr: bool = True,
    ) -> list[list[list[Any]]]:
        """Drop-in compatibility method returning classic PaddleOCR/OnnxOCR format."""
        ...
    def active_providers(self) -> dict[str, str]:
        """Return the actual active ONNX Runtime execution provider for each loaded model."""
        ...
    @property
    def vocab_size(self) -> int: ...
    @property
    def workers(self) -> int: ...
    @property
    def preset(self) -> str: ...
    def __repr__(self) -> str: ...

def read(
    image: ImageInput,
    preset: str = "ppocrv6-small",
    mode: LayoutMode = "para",
    use_cls: bool = False,
    bgr: bool = True,
    provider: Provider = "cpu",
) -> OcrResult:
    """One-liner OCR returning structured ``OcrResult`` (reuses a cached engine)."""
    ...

def read_text(
    image: ImageInput,
    preset: str = "ppocrv6-small",
    mode: LayoutMode = "para",
    use_cls: bool = False,
    bgr: bool = True,
    provider: Provider = "cpu",
) -> str:
    """One-liner text extraction returning formatted plain text."""
    ...
