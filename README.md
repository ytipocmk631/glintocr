# GlintOCR

> 基于 **Rust + ONNX Runtime (`ort`)** 打造的高性能、零 Python 依赖、单文件分发 OCR 引擎，开箱支持最新 **PP-OCRv6（50 种语言统一模型）** 与 **PP-OCRv5**。

## 核心特性

- **最新一代模型**：内置 `PP-OCRv6`（`tiny` / `small` / `medium`）与 `PP-OCRv5`（`mobile` / `server`）预设，首次运行自动从 ModelScope（或 `--hf` HuggingFace 镜像）拉取并做 SHA256 校验。
- **零配置换模型**：支持 `--det-model` / `--rec-model` / `--cls-model` / `--dict` 直接挂载任意本地微调/量化 ONNX 模型（自动探测输入维度），也支持通过 `models.toml` 注册私有模型源。
- **极致性能与低内存**：SIMD 双线性缩放（`fast_image_resize`）、单遍融合 BGR 归一化、纯 Rust DBNet 几何后处理、Rayon 并行 + 8 路向量化 CTC 解码。
- **4 种智能排版输出**：推理一次即可瞬时切换 `raw`（原始框）/ `line`（同行合并）/ `para`（智能段落）/ `layout`（二维保栏文本）。
- **全形态开箱即用**：
  - **单文件 CLI**（`glintocr`）：~30 MB，零 Python 依赖；
  - **高并发 HTTP 服务 + Web Playground**（`glintocr serve`）：Axum + Tokio 多 Worker 无锁引擎池，兼容 OnnxOCR `/ocr` 接口并支持 `/ocr/batch`；
  - **Python 原生扩展**（`import glintocr`）：PyO3 编译、释放 GIL、Buffer 零拷贝读取 NumPy 数组、支持强类型 `OcrResult` 与多 Worker `batch()`、自带 `.pyi` 类型提示。

---

## 实测基准（Windows x86_64 CPU, 8 Threads）

在 8 张多语言测试图（中文招牌、72 行密集试卷、56 行日文海报、185 行英文医学论文、学术表格、法语/德语路牌、登机牌）上与原生 Python **OnnxOCR (`PP-OCRv5`)** 同机对比：

| 引擎与配置 | 8 图总耗时 | 相对加速 | 峰值内存 (Peak RSS) | 部署依赖 |
| :--- | :---: | :---: | :---: | :--- |
| **OnnxOCR** (`PP-OCRv5`, Python) | 5733.7 ms | 1.00x | 756.2 MB | Python + 34 个依赖包 |
| **GlintOCR** (`PP-OCRv6-small`, 极速 Arena) | **3518.1 ms** | **1.63x** | 872.3 MB | **单文件 30 MB / 零 Python** |
| **GlintOCR** (`PP-OCRv6-small`, 低内存默认) | 6211.9 ms | — | **484.4 MB (-36%)** | **单文件 30 MB / 零 Python** |
| **GlintOCR** (`PP-OCRv6-tiny`, 边缘极速) | **2156.0 ms** | **2.66x** | **344.8 MB (-54%)** | **单文件 30 MB / 零 Python** |

> 服务端并发内存：2 个完整 `PP-OCRv6-small` 并发 Worker + Axum HTTP 服务 + Web Playground 实测总峰值 RSS 仅 **278.6 MB**。

---

## 快速开始

### 1. 编译 CLI 与 HTTP 服务
```bash
# 方式 A（默认）：静态单文件内置 CPU 版 ONNX Runtime，拷走即跑
cargo build --release --bin glintocr

# 方式 B：动态加载模式（约 5 MB，免重编译直接切换 CUDA / TensorRT / DirectML / OpenVINO）
cargo build --release --bin glintocr --no-default-features --features load-dynamic
./target/release/glintocr ocr benchmarks/samples/sign_zh.jpg --provider cuda --ort-lib /path/to/onnxruntime.dll
```

### 2. 命令行识别
```bash
# 默认 PP-OCRv6-small（50 种语言统一模型）
./target/release/glintocr ocr benchmarks/samples/sign_zh.jpg

# 极速边缘档 + 可视化画框
./target/release/glintocr ocr benchmarks/samples/sign_zh.jpg --preset ppocrv6-tiny --vis out.jpg

# 4 种智能排版输出：raw / line / para / layout
./target/release/glintocr ocr benchmarks/samples/poster_ja.jpg --format text --mode line
./target/release/glintocr ocr benchmarks/samples/poster_ja.jpg --format text --mode layout

# 开启 0/180° 方向分类器 / 开启极速 Arena 模式 / 输出 JSON
./target/release/glintocr ocr benchmarks/samples/sign_zh.jpg --cls --arena --format json

# 直接挂载自定义本地 ONNX 模型（ocr / serve / bench 通用）
./target/release/glintocr ocr image.jpg --det-model my_det.onnx --rec-model my_rec.onnx --dict my_dict.txt

# 通过 models.toml 注册私有或多语种模型（模板见 models.example.toml）
./target/release/glintocr ocr image.jpg --models-config models.example.toml --preset ppocrv5-korean
```

### 3. 启动高并发 HTTP API 服务 + 浏览器 Web Playground
```bash
./target/release/glintocr serve --host 127.0.0.1 --port 5005 --workers 2 --preset ppocrv6-small
```
打开 `http://127.0.0.1:5005/` 即可拖拽或 `Ctrl+V` 粘贴图片实时画框识别并切换排版模式。

API 端点：
- `GET /health`：服务状态、当前模型与 Worker 数
- `POST /ocr?mode=para`：支持 `multipart/form-data`（`image=@file.jpg`）和 `application/json`（`{"image": "<base64>", "mode": "para"}`）
- `POST /ocr/batch`：多图并发批量识别（`{"images": ["<b64_1>", "<b64_2>"], "mode": "line"}`）

### 4. 模型管理与微基准测试
```bash
./target/release/glintocr models list
./target/release/glintocr models download --preset ppocrv6-medium --cls
./target/release/glintocr bench benchmarks/samples/sign_zh.jpg --preset ppocrv6-small --runs 20
```

### 5. Python 高性能绑定（PyO3，免重编译切换 CUDA/GPU）
```bash
cd crates/glintocr-py && maturin develop --release
# 默认自动复用环境里的 onnxruntime；想切 CUDA 只需 `pip install onnxruntime-gpu`，无需重编译 Rust！
```
```python
from pathlib import Path
import glintocr

# 1. 一行流提取文本 / 结构化结果（内置引擎缓存）
print(glintocr.read_text("benchmarks/samples/sign_zh.jpg", mode="para"))
res = glintocr.read("benchmarks/samples/sign_zh.jpg")

# 2. 强类型 OcrResult：自动兼容 str / Path / bytes / PIL.Image / OpenCV ndarray（零拷贝）
ocr = glintocr.OCR("ppocrv6-small", workers=2)            # CPU
# ocr = glintocr.OCR("ppocrv6-small", provider="cuda")    # 装完 onnxruntime-gpu 直接切 CUDA
res = ocr(Path("benchmarks/samples/poster_ja.jpg"))
print(res.as_text("line"))     # 一次推理，零重算瞬时切换 4 种排版
print(res.as_text("layout"))
for line in res:
    print(line.text, line.score, line.rect)
res.save_vis("benchmarks/samples/poster_ja.jpg", "vis.jpg")

# 3. Rust 原生多 Worker 并行批处理（全程释放 GIL）
batch = ocr.batch(["benchmarks/samples/sign_zh.jpg", "benchmarks/samples/poster_ja.jpg"])

# 4. PaddleOCR / OnnxOCR 兼容输出格式
compat = ocr.ocr("benchmarks/samples/sign_zh.jpg")
```

---

## 工作区结构

```text
glintocr/
├── Cargo.toml
├── LICENSE
├── models.example.toml
├── .github/workflows/ci.yml
├── crates/
│   ├── glintocr-core/   # 核心 Rust OCR 引擎（DBNet、方向分类、SVTR/PP-OCRv6、智能排版、模型中心）
│   ├── glintocr-cli/    # 单文件 CLI + Axum 多 Worker HTTP 服务 + 内置 Web Playground
│   └── glintocr-py/     # PyO3 Python 绑定（零拷贝 Buffer、强类型 OcrResult、glintocr.pyi 类型存根）
└── benchmarks/
    ├── bench.py         # 统一速度、Peak RSS 与字符级精度对齐评测脚本
    └── samples/         # 轻量公开多语言测试样例
```

## 致谢与开源协议

- 底层 OCR 模型权重与架构参考 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 与 [RapidOCR / RapidAI](https://github.com/RapidAI/RapidOCR) 开源社区。
- 本项目源码基于 **Apache-2.0 License** 开源（详见 [LICENSE](./LICENSE)）；各模型权重遵循其原开源协议。
