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
    res = glintocr.ocr(SIGN_ZH, mode="para")
    assert len(res) == 2
    assert res.as_text("raw") == txt
    assert res.timings.total_ms > 0
    print("[PASS] one-liners (read_text, ocr, cached engine)")


def test_all_input_types():
    engine = glintocr.GlintOCR(preset="ppocrv6-small")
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
    engine = glintocr.GlintOCR(preset="ppocrv6-small")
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
    engine = glintocr.GlintOCR(preset="ppocrv6-tiny", workers=2, threads=4)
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


if __name__ == "__main__":
    test_one_liners()
    test_all_input_types()
    test_instant_layout_reformat()
    test_multi_worker_batch_and_threads()
    print("\nALL PYTHON API TESTS PASSED!")
