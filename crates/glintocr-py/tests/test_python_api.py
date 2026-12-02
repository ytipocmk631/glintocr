"""End-to-end test suite for the glintocr Python bindings."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile

import cv2
from PIL import Image

import glintocr

SAMPLES = Path(__file__).resolve().parents[3] / "benchmarks" / "samples"
SIGN_ZH = SAMPLES / "sign_zh.jpg"
POSTER_JA = SAMPLES / "poster_ja.jpg"


def test_one_liners():
    txt = glintocr.read_text(SIGN_ZH, mode="raw")
    assert "华南农业大学东图" in txt
    res = glintocr.read(SIGN_ZH, mode="para")
    assert len(res) == 2
    assert res.as_text("raw") == txt
    assert res.timings.total_ms > 0
    print("[PASS] one-liners (read_text, read, cached engine)")


def test_all_input_types():
    engine = glintocr.OCR(preset="ppocrv6-small")
    ref = engine(str(SIGN_ZH)).text

    # 1. pathlib.Path
    r_path = engine(SIGN_ZH)
    assert r_path.text == ref

    # 2. Encoded bytes
    r_bytes = engine(SIGN_ZH.read_bytes())
    assert r_bytes.text == ref

    # 3. OpenCV BGR ndarray (C-contiguous zero-copy buffer path)
    bgr = cv2.imread(str(SIGN_ZH))
    assert bgr is not None and bgr.flags["C_CONTIGUOUS"]
    r_bgr = engine(bgr)
    assert r_bgr.text == ref

    # 4. Non-contiguous RGB ndarray (sliced view)
    rgb_view = bgr[:, :, ::-1]
    assert not rgb_view.flags["C_CONTIGUOUS"]
    r_rgb = engine(rgb_view, bgr=False)
    assert r_rgb.text == ref

    # 5. PIL.Image (RGB & RGBA)
    pil_rgb = Image.open(SIGN_ZH)
    assert engine(pil_rgb).text == ref
    assert engine(pil_rgb.convert("RGBA")).text == ref

    # 6. Typed OcrResult methods & PaddleOCR compat
    assert len(r_path) == 2
    lines = list(r_path)
    assert lines[0].score > 0.9
    x0, y0, x1, y1 = lines[0].rect
    assert x1 > x0 and y1 > y0
    assert r_path.to_dict()["image_width"] == r_path.image_width
    assert '"lines"' in r_path.to_json()

    paddle = engine.ocr(bgr)
    assert len(paddle) == 1 and len(paddle[0]) == 2
    assert paddle[0][1][1][0] == "华南农业大学东图"

    # 7. save_vis
    with tempfile.TemporaryDirectory() as td:
        vis_out = Path(td) / "vis.jpg"
        r_path.save_vis(SIGN_ZH, vis_out)
        assert vis_out.exists() and vis_out.stat().st_size > 10_000

    print("[PASS] all input types (str, Path, bytes, BGR/RGB ndarray, PIL RGB/RGBA, compat, save_vis)")


def test_instant_layout_reformat():
    engine = glintocr.OCR(preset="ppocrv6-small")
    res = engine(POSTER_JA)
    raw = res.as_text("raw")
    line = res.as_text("line")
    para = res.as_text("para")
    layout = res.as_text("layout")
    assert len(raw.splitlines()) == 56
    assert len(line.splitlines()) < len(raw.splitlines())
    assert len(para) > 0 and len(layout) > 0
    print(f"[PASS] instant layout reformat: raw={len(raw.splitlines())} lines -> line={len(line.splitlines())} lines")


def test_multi_worker_batch_and_threads():
    engine = glintocr.OCR(preset="ppocrv6-tiny", workers=2, threads=4)
    assert engine.workers == 2
    assert engine.vocab_size > 3000

    imgs = [SIGN_ZH, POSTER_JA, SIGN_ZH, POSTER_JA]
    batch_res = engine.batch(imgs, mode="line")
    assert len(batch_res) == 4
    assert "土地整治与土壤修复研究中心" in batch_res[0].text
    assert len(batch_res[1]) >= 40

    with ThreadPoolExecutor(max_workers=4) as ex:
        threaded = [f.result() for f in [ex.submit(engine, p) for p in imgs]]
    assert [r.text for r in threaded] == [r.as_text("raw") for r in batch_res]
    print("[PASS] multi-worker batch() and ThreadPoolExecutor concurrency")


def test_rec_only_single_and_batch():
    engine = glintocr.OCR(preset="ppocrv6-small")

    # 1. Real vertical crops from sign_zh.jpg (h/w >= 7.0 -> exercises rotate_tall=True/False)
    bgr_zh = cv2.imread(str(SIGN_ZH))
    assert bgr_zh is not None
    full_zh = engine(bgr_zh)
    assert len(full_zh) == 2

    vert_crops = []
    vert_expected = []
    for line in full_zh:
        x0, y0, x1, y1 = [int(round(v)) for v in line.rect]
        crop = bgr_zh[max(0, y0) : y1, max(0, x0) : x1].copy()
        assert crop.shape[0] / crop.shape[1] >= 1.5
        vert_crops.append(crop)
        vert_expected.append(line.text)

    # Empty batch returns empty list immediately
    assert engine.ocr_lines([]) == []

    # Single-line across ndarray (BGR/RGB), PIL.Image, and encoded PNG bytes
    text0, score0 = engine.ocr_single_line(vert_crops[0], rotate_tall=True)
    assert text0 == vert_expected[0] and score0 > 0.85

    text0_rgb, _ = engine.ocr_single_line(vert_crops[0][:, :, ::-1], bgr=False, rotate_tall=True)
    assert text0_rgb == vert_expected[0]

    pil_crop = Image.fromarray(vert_crops[1][:, :, ::-1])
    text1_pil, score1_pil = engine.ocr_single_line(pil_crop, rotate_tall=True)
    assert text1_pil == vert_expected[1] and score1_pil > 0.85

    ok, png_buf = cv2.imencode(".png", vert_crops[1])
    assert ok
    text1_bytes, _ = engine.ocr_single_line(png_buf.tobytes(), rotate_tall=True)
    assert text1_bytes == vert_expected[1]

    # Disabling rotate_tall must NOT rotate the vertical crop
    text_no_rot, _ = engine.ocr_single_line(vert_crops[1], rotate_tall=False)
    assert text_no_rot != vert_expected[1]

    # 2. Horizontal crop from poster_ja.jpg + 90 deg CW -> rotate_tall=True recovers text
    bgr_ja = cv2.imread(str(POSTER_JA))
    assert bgr_ja is not None
    full_ja = engine(bgr_ja)
    horiz_line = full_ja.lines[0]
    x0, y0, x1, y1 = [int(round(v)) for v in horiz_line.rect]
    horiz_crop = bgr_ja[max(0, y0) : y1, max(0, x0) : x1].copy()
    assert horiz_crop.shape[1] / horiz_crop.shape[0] >= 1.5

    t_horiz, s_horiz = engine.ocr_single_line(horiz_crop, rotate_tall=True)
    assert t_horiz == horiz_line.text and s_horiz > 0.85

    tall_ja = cv2.rotate(horiz_crop, cv2.ROTATE_90_CLOCKWISE)
    assert tall_ja.shape[0] / tall_ja.shape[1] >= 1.5
    t_rot, s_rot = engine.ocr_single_line(tall_ja, rotate_tall=True)
    assert t_rot == horiz_line.text and s_rot > 0.85

    # Batched rec-only lines preserve order and handle mixed horizontal + vertical crops
    batch_out = engine.ocr_lines([vert_crops[0], horiz_crop, tall_ja, vert_crops[1]], rotate_tall=True)
    assert len(batch_out) == 4
    assert [t for t, _ in batch_out] == [
        vert_expected[0],
        horiz_line.text,
        horiz_line.text,
        vert_expected[1],
    ]
    print("[PASS] rec-only ocr_single_line & ocr_lines (ndarray/PIL/bytes/tall rotation)")


def test_init_tuning_params_and_memory_modes():
    # Parameter validation
    invalid_cases = [
        {"det_mean": [0.5, 0.5]},
        {"det_std": [0.5, 0.0, 0.5]},
        {"det_std": [0.5, -1.0, 0.5]},
        {"rec_batch_size": 0},
        {"det_limit_side_len": 0},
        {"det_limit_type": "invalid"},
        {"cpu_memory_mode": "invalid"},
        {"cudnn_conv_algo_search": "INVALID"},
        {"drop_score": -0.1},
    ]
    for kwargs in invalid_cases:
        try:
            glintocr.OCR(preset="ppocrv6-tiny", **kwargs)
            raise AssertionError(f"Expected ValueError for {kwargs}")
        except ValueError:
            pass

    # Valid tuning overrides + drop_score=0.0 + all 3 CPU memory modes
    for mode in ("balanced", "low", "default"):
        eng = glintocr.OCR(
            preset="ppocrv6-tiny",
            drop_score=0.0,
            det_limit_type="max",
            det_limit_side_len=960,
            det_use_dilation=False,
            det_mean=[0.485, 0.456, 0.406],
            det_std=[0.229, 0.224, 0.225],
            rec_batch_size=4,
            cpu_memory_mode=mode,
        )
        res = eng(SIGN_ZH)
        assert len(res) >= 1
        assert eng.active_providers() == {
            "det": "CPUExecutionProvider",
            "rec": "CPUExecutionProvider",
        }

    print("[PASS] __init__ tuning params, validation, drop_score=0.0, and cpu_memory_mode")


def test_active_providers_and_cuda():
    import onnxruntime as ort

    # CPU without cls
    cpu_eng = glintocr.OCR(preset="ppocrv6-tiny", provider="cpu", use_cls=False)
    assert cpu_eng.active_providers() == {
        "det": "CPUExecutionProvider",
        "rec": "CPUExecutionProvider",
    }

    # CPU with cls enabled includes "cls"
    cls_eng = glintocr.OCR(preset="ppocrv6-tiny", provider="cpu", use_cls=True)
    assert cls_eng.active_providers() == {
        "det": "CPUExecutionProvider",
        "rec": "CPUExecutionProvider",
        "cls": "CPUExecutionProvider",
    }

    # Unavailable hardware EP must truthfully fall back and report CPUExecutionProvider
    fallback_eng = glintocr.OCR(preset="ppocrv6-tiny", provider="coreml")
    assert fallback_eng.active_providers() == {
        "det": "CPUExecutionProvider",
        "rec": "CPUExecutionProvider",
    }

    # Live CUDA check when onnxruntime-gpu + NVIDIA GPU are present
    if "CUDAExecutionProvider" in ort.get_available_providers():
        cuda_eng = glintocr.OCR(
            preset="ppocrv6-small",
            provider="cuda",
            rec_batch_size=6,
            cudnn_conv_algo_search="HEURISTIC",
            cudnn_conv_use_max_workspace=True,
        )
        provs = cuda_eng.active_providers()
        assert provs == {
            "det": "CUDAExecutionProvider",
            "rec": "CUDAExecutionProvider",
        }, f"Unexpected CUDA active_providers: {provs}"
        res = cuda_eng(SIGN_ZH)
        assert "华南农业大学东图" in res.text
        bgr = cv2.imread(str(SIGN_ZH))
        x0, y0, x1, y1 = [int(round(v)) for v in res.lines[1].rect]
        txt, sc = cuda_eng.ocr_single_line(bgr[y0:y1, x0:x1])
        assert txt == res.lines[1].text and sc > 0.85
        print(f"[PASS] active_providers & live CUDA ({provs})")
    else:
        print("[PASS] active_providers & fallback (no CUDA EP in this env)")


if __name__ == "__main__":
    test_one_liners()
    test_all_input_types()
    test_instant_layout_reformat()
    test_multi_worker_batch_and_threads()
    test_rec_only_single_and_batch()
    test_init_tuning_params_and_memory_modes()
    test_active_providers_and_cuda()
    print("\nALL PYTHON API TESTS PASSED!")
