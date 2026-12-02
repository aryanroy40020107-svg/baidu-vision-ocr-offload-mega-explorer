#!/usr/bin/env python3
import difflib
import html
import json
import os
import pathlib
import re
import sys
from collections import defaultdict

VERSION_META = [
    # --- 1. BAIDU PADDLEPADDLE (5 Milestones: v0.10 -> v1.4 -> v2.0 -> v2.6 PIR/CINN -> Latest) ---
    {"tag": "paddle-v0.10", "era": "PaddlePaddle 1 (2017 Birth): C++ Matrix/Layer & CUDA Kernels", "notes": "Original Baidu Paddle C++ neural network layer abstraction and CUDA matrix kernels.", "repo_label": "PaddlePaddle/Paddle", "start_files": ["paddle/math/Matrix.h", "paddle/gserver/layers/Layer.h"]},
    {"tag": "paddle-v1.4", "era": "PaddlePaddle 2 (2019): Fluid ProgramDesc IR & Multi-Threaded Executor", "notes": "Introduced Fluid ProgramDesc/BlockDesc/OpDesc IR and multi-threaded C++ Executor.", "repo_label": "PaddlePaddle/Paddle", "start_files": ["paddle/fluid/framework/executor.cc", "paddle/fluid/framework/operator.h"]},
    {"tag": "paddle-v2.0", "era": "PaddlePaddle 3 (2021 Breakthrough): Imperative Dynamic Graph & Autograd", "notes": "Major 2.0 shift to PyTorch-like eager imperative execution (imperative/tracer.cc) + @to_static.", "repo_label": "PaddlePaddle/Paddle", "start_files": ["paddle/fluid/imperative/tracer.cc", "paddle/fluid/imperative/basic_engine.cc"]},
    {"tag": "paddle-v2.6", "era": "PaddlePaddle 4 (2024 Breakthrough): SSA PIR & CINN Neural Compiler", "notes": "Replaced protobuf ProgramDesc with SSA-based PIR (Paddle IR) and CINN auto-fusion compiler.", "repo_label": "PaddlePaddle/Paddle", "start_files": ["paddle/pir/include/core/program.h", "paddle/phi/core/dense_tensor.h"]},
    {"tag": "paddle-latest", "era": "PaddlePaddle 5 (Modern): Production PIR + CINN GPU Fusion & PHI Kernels", "notes": "Modern PaddlePaddle C++/CUDA runtime uniting PIR SSA passes, CINN codegen, and PHI kernels.", "repo_label": "PaddlePaddle/Paddle", "start_files": ["paddle/pir/include/core/program.h", "paddle/phi/core/dense_tensor.h"]},

    # --- 2. BAIDU PADDLEOCR (4 Milestones: 1.1 -> 2.5 SVTR -> 2.6 PP-OCRv4 -> Latest) ---
    {"tag": "paddleocr-1.1", "era": "PaddleOCR 1 (2020 Birth): Ultra-Lightweight DBNet + CRNN", "notes": "8.6MB OCR pipeline combining Differentiable Binarization (DBNet) detection with CRNN.", "repo_label": "PaddlePaddle/PaddleOCR", "start_files": ["tools/infer/predict_system.py", "ppocr/modeling/architectures/base_model.py"]},
    {"tag": "paddleocr-2.5", "era": "PaddleOCR 2 (2022): PP-OCRv3 SVTR & PP-Structure Layout/Table Engine", "notes": "Added Visual Transformer (SVTR) text recognition and PP-Structure document layout recovery.", "repo_label": "PaddlePaddle/PaddleOCR", "start_files": ["tools/infer/predict_system.py", "ppstructure/predict_system.py"]},
    {"tag": "paddleocr-2.6", "era": "PaddleOCR 3 (2023 Breakthrough): PP-OCRv4 PPLCNetV3 Industrial OCR", "notes": "Major PP-OCRv4 backbone/neck upgrade delivering high accuracy across 80+ languages.", "repo_label": "PaddlePaddle/PaddleOCR", "start_files": ["tools/infer/predict_system.py", "ppstructure/predict_system.py"]},
    {"tag": "paddleocr-latest", "era": "PaddleOCR 4 (Modern): Unified PP-OCRv4/v5 & PP-StructureV3 Engine", "notes": "Modern end-to-end OCR, layout analysis, table/formula recognition, and C++ deployment.", "repo_label": "PaddlePaddle/PaddleOCR", "start_files": ["tools/infer/predict_system.py", "ppstructure/predict_system.py"]},

    # --- 3. APACHE BRPC (BAIDU RPC — 4 Milestones: 0.9.0 -> 0.9.7 RDMA -> 1.6.0 io_uring -> Latest) ---
    {"tag": "brpc-0.9.0", "era": "brpc 1 (2017 Baidu Birth): bthread M:N Fibers & Zero-Copy IOBuf", "notes": "Baidu's C++ RPC framework featuring user-space M:N work-stealing bthreads and zero-copy IOBuf.", "repo_label": "apache/brpc", "start_files": ["src/bthread/bthread.h", "src/bthread/task_group.cpp", "src/brpc/server.cpp"]},
    {"tag": "brpc-0.9.7", "era": "brpc 2 (2020): RDMA Kernel-Bypass Transport & Lock-Free bvar", "notes": "Added kernel-bypass RDMA socket transport alongside lock-free thread-local bvar metrics.", "repo_label": "apache/brpc", "start_files": ["src/brpc/socket.cpp", "src/bthread/task_group.cpp"]},
    {"tag": "brpc-1.6.0", "era": "brpc 3 (2023): Linux io_uring Async I/O & Adaptive Concurrency", "notes": "Integrated Linux io_uring async I/O and TCP-Vegas-inspired adaptive concurrency limiters.", "repo_label": "apache/brpc", "start_files": ["src/brpc/socket.cpp", "src/brpc/channel.cpp"]},
    {"tag": "brpc-latest", "era": "brpc 4 (Modern): Industrial C++ RPC, bthread Work-Stealing & IOBuf", "notes": "Modern Apache brpc powering high-QPS search, ad-serving, and distributed storage systems.", "repo_label": "apache/brpc", "start_files": ["src/bthread/bthread.h", "src/bthread/task_group.cpp", "src/brpc/server.cpp", "src/brpc/socket.cpp"]},

    # --- 4. BAIDU APOLLO AUTONOMOUS DRIVING (4 Milestones: v1.0 -> v3.5 Cyber RT -> v7.0 -> Latest) ---
    {"tag": "apollo-v1.0", "era": "Apollo 1 (2017 Birth): GPS/IMU Localization & LQR Trajectory Control", "notes": "Initial open-source autonomous driving stack featuring RTK localization and LQR control.", "repo_label": "ApolloAuto/apollo", "start_files": ["modules/control/control.cc", "modules/canbus/canbus.cc"]},
    {"tag": "apollo-v3.5", "era": "Apollo 2 (2019 Breakthrough): Cyber RT Zero-Copy Robotics Middleware", "notes": "Replaced ROS with Baidu's custom shared-memory, lock-free, user-space coroutine Cyber RT.", "repo_label": "ApolloAuto/apollo", "start_files": ["cyber/cyber.h", "cyber/node/node.h", "cyber/scheduler/scheduler.cc", "cyber/transport/shm/shm_transmitter.h"]},
    {"tag": "apollo-v7.0", "era": "Apollo 3 (2021): Multi-Sensor Camera-LiDAR-Radar Fusion & PnC", "notes": "Probabilistic multi-sensor fusion and complex urban intersection planning & control.", "repo_label": "ApolloAuto/apollo", "start_files": ["cyber/node/node.h", "modules/planning/planning_component.cc"]},
    {"tag": "apollo-latest", "era": "Apollo 4 (Modern): Production Cyber RT, Perception, Prediction & Control", "notes": "Modern Baidu Apollo platform built on zero-copy Cyber RT shared-memory channels.", "repo_label": "ApolloAuto/apollo", "start_files": ["cyber/cyber.h", "cyber/scheduler/scheduler.cc", "cyber/transport/shm/shm_transmitter.h"]},

    # --- 5. MUPDF / PYMUPDF C PDF ENGINE (4 Milestones: 1.8 -> 1.16 -> 1.22 -> Latest) ---
    {"tag": "mupdf-1.8", "era": "MuPDF 1 (2015 Classic): C Display-List & PDF Xref/Stream Parser", "notes": "Ultra-fast C PDF parser, Flate/JBIG2/JPEG2000 stream decoders, and 2D anti-aliased renderer.", "repo_label": "ArtifexSoftware/mupdf", "start_files": ["source/pdf/pdf-xref.c", "source/pdf/pdf-parse.c", "source/fitz/context.c"]},
    {"tag": "mupdf-1.16", "era": "MuPDF 2 (2019 Breakthrough): FzContext Allocator & FZ_TRY/FZ_CATCH", "notes": "Hardened setjmp/longjmp exception handling, reference-counted fz_buffer, and PDF repair.", "repo_label": "ArtifexSoftware/mupdf", "start_files": ["source/fitz/context.c", "source/fitz/error.c", "source/pdf/pdf-xref.c"]},
    {"tag": "mupdf-1.22", "era": "MuPDF 3 (2023): Structured Text Extraction (stext) & PDF Redaction", "notes": "Advanced block/line/character layout extraction (stext-device) and true PDF redaction.", "repo_label": "ArtifexSoftware/mupdf", "start_files": ["source/fitz/stext-device.c", "source/pdf/pdf-xref.c", "source/pdf/pdf-page.c"]},
    {"tag": "mupdf-latest", "era": "MuPDF 4 (Modern): High-Speed C PDF/XPS/EPUB Engine Powering PyMuPDF", "notes": "Modern C document rendering, font subsetting, and structured text extraction kernel.", "repo_label": "ArtifexSoftware/mupdf", "start_files": ["source/fitz/context.c", "source/fitz/stext-device.c", "source/pdf/pdf-xref.c", "source/pdf/pdf-object.c"]},

    # --- 6. TESSERACT OCR (4 Milestones: 3.04 Classic -> 4.00 LSTM Neural -> 5.00 -> Latest) ---
    {"tag": "tesseract-3.04", "era": "Tesseract 1 (2015 Classic): Connected-Component & Feature-Matching OCR", "notes": "Pre-deep-learning polygonal approximation, blob chopper, and adaptive character classifier.", "repo_label": "tesseract-ocr/tesseract", "start_files": ["api/baseapi.cpp", "ccmain/tesseractclass.cpp", "classify/adaptmatch.cpp"]},
    {"tag": "tesseract-4.0", "era": "Tesseract 2 (2018 Breakthrough): LSTM Neural Line-Recognition Engine", "notes": "Introduced 1D/2D LSTM recurrent neural network sequence recognition (src/lstm/) alongside legacy.", "repo_label": "tesseract-ocr/tesseract", "start_files": ["src/api/baseapi.cpp", "src/lstm/lstmrecognizer.cpp", "src/lstm/network.cpp"]},
    {"tag": "tesseract-5.0", "era": "Tesseract 3 (2021): AVX2 / AVX-512 / ARM NEON Vectorized LSTM Kernels", "notes": "Replaced slow float loops with int8/float SIMD-accelerated LSTM matrix-vector dot products.", "repo_label": "tesseract-ocr/tesseract", "start_files": ["src/api/baseapi.cpp", "src/lstm/lstmrecognizer.cpp", "src/arch/dotproductavx.cpp"]},
    {"tag": "tesseract-latest", "era": "Tesseract 4 (Modern): Production SIMD LSTM + Leptonica Page Layout Engine", "notes": "Modern C++17 OCR engine combining page segmentation, SIMD LSTM recognition, and hOCR/PDF output.", "repo_label": "tesseract-ocr/tesseract", "start_files": ["src/api/baseapi.cpp", "src/lstm/lstmrecognizer.cpp", "src/arch/dotproductavx.cpp"]},

    # --- 7. ULTRALYTICS YOLO VISION (4 Milestones: v8.0 -> v8.1 OBB/Pose -> v8.3 YOLO11 -> Latest) ---
    {"tag": "yolo-v8.0", "era": "Ultralytics 1 (2023 Birth): Anchor-Free Decoupled C2f Head & TaskAlignedAssigner", "notes": "Unified PyTorch detection/segmentation architecture replacing anchor boxes with DFL + decoupled heads.", "repo_label": "ultralytics/ultralytics", "start_files": ["ultralytics/nn/tasks.py", "ultralytics/nn/modules/block.py", "ultralytics/nn/modules/head.py"]},
    {"tag": "yolo-v8.1", "era": "Ultralytics 2 (2024): Oriented Bounding Boxes (OBB), Pose & TensorRT Export", "notes": "Added rotated OBB angle regression, keypoint pose heads, and ONNX/TensorRT/OpenVINO exporters.", "repo_label": "ultralytics/ultralytics", "start_files": ["ultralytics/nn/tasks.py", "ultralytics/nn/modules/head.py", "ultralytics/engine/exporter.py"]},
    {"tag": "yolo-v8.3", "era": "Ultralytics 3 (2024 Breakthrough): YOLO11 C3k2 & C2PSA Spatial Attention", "notes": "Introduced YOLO11 C3k2 bottleneck blocks and Cross-Stage Partial Spatial Attention (C2PSA).", "repo_label": "ultralytics/ultralytics", "start_files": ["ultralytics/nn/tasks.py", "ultralytics/nn/modules/block.py", "ultralytics/engine/predictor.py"]},
    {"tag": "yolo-latest", "era": "Ultralytics 4 (Modern): Multi-Task Real-Time Detection, Segment, Pose & Track", "notes": "Modern unified YOLO vision engine supporting Detect, Segment, Pose, OBB, and BoT-SORT tracking.", "repo_label": "ultralytics/ultralytics", "start_files": ["ultralytics/nn/tasks.py", "ultralytics/nn/modules/block.py", "ultralytics/nn/modules/head.py", "ultralytics/engine/predictor.py"]},

    # --- 8. DISK-OFFLOAD / ZERO-RAM HEAVY AI MODEL STREAMERS (AirLLM + llama.cpp mmap) ---
    {"tag": "airllm-latest", "era": "Disk-Offload 1 (AirLLM): Layer-by-Layer NVMe Disk Streaming for 70B+ LLMs", "notes": "Splits massive transformer checkpoints into per-layer shards on disk and streams one layer at a time into GPU VRAM.", "repo_label": "lyogavin/airllm", "start_files": ["air_llm/airllm/airllm_base.py", "air_llm/airllm/persist/safetensor_model_persister.py"]},
    {"tag": "llamacpp-latest", "era": "Disk-Offload 2 (llama.cpp): Zero-Copy OS mmap() GGUF Disk Paging & Quantization", "notes": "Maps multi-gigabyte quantized GGUF weights directly from SSD via OS virtual memory mmap() without loading all into RAM.", "repo_label": "ggml-org/llama.cpp", "start_files": ["src/llama-mmap.cpp", "src/llama-model-loader.cpp", "src/llama-context.cpp"]},
]

MACHINE_HOTSPOTS = [
    ("paddle-latest", "paddle/pir/include/core/program.h", "PaddlePaddle SSA Intermediate Representation (PIR) Program & Block graph"),
    ("brpc-latest", "src/bthread/task_group.cpp", "M:N user-space fiber work-stealing scheduler & assembly context switch"),
    ("apollo-latest", "cyber/transport/shm/shm_transmitter.h", "Cyber RT zero-copy POSIX shared-memory lock-free sensor channel"),
    ("mupdf-latest", "source/pdf/pdf-xref.c", "C PDF cross-reference table, object stream & incremental update parser"),
    ("tesseract-latest", "src/arch/dotproductavx.cpp", "AVX2 SIMD-accelerated LSTM neural network matrix-vector kernel"),
    ("yolo-latest", "ultralytics/nn/modules/block.py", "YOLO C2f / C3k2 / C2PSA spatial attention PyTorch building blocks"),
    ("airllm-latest", "air_llm/airllm/airllm_base.py", "Layer-by-layer NVMe disk-to-GPU streaming loader for 70B+ models on 4GB VRAM"),
    ("llamacpp-latest", "src/llama-mmap.cpp", "OS mmap() zero-copy disk-backed tensor paging & mlock memory controller"),
]

VERSIONS = [v["tag"] for v in VERSION_META]
VALID_EXTS = (".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".py")
SKIP_DIRS = {".git", "test", "tests", "doc", "docs", "third_party", "benchmark", "testing"}

IGNORE_WORDS = {
    "if", "else", "elif", "for", "while", "do", "switch", "case", "default", "break",
    "continue", "return", "goto", "sizeof", "typedef", "struct", "union", "enum",
    "class", "namespace", "template", "typename", "using", "public", "private",
    "protected", "virtual", "override", "final", "static", "extern", "const",
    "constexpr", "volatile", "inline", "void", "char", "short", "int", "long",
    "float", "double", "bool", "auto", "signed", "unsigned", "NULL", "nullptr",
    "true", "false", "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int32_t",
    "int64_t", "size_t", "def", "import", "from", "as", "pass", "None", "True",
    "False", "self", "cls", "std", "paddle", "phi", "pir", "brpc", "bthread", "apollo"
}

CORE_PRIMITIVES = {
    "DenseTensor", "Program", "Executor", "Tracer", "TaskGroup", "Socket", "Server", "IOBuf",
    "Node", "Scheduler", "ShmTransmitter", "fz_context", "pdf_document", "TessBaseAPI",
    "LSTMRecognizer", "DetectionModel", "C2f", "C3k2", "AirLLMBaseModel", "llama_mmap"
}

MACRO_DEF_RE = re.compile(r"^\s*#\s*define\s+([a-zA-Z_]\w*)(.*)")
CPP_FUNC_RE = re.compile(r"^[a-zA-Z_][\w:<>\s\*&]*?\b([a-zA-Z_]\w*)\s*\([^;]*?\)\s*(?:const\s*)?(?:override\s*)?\{?\s*$")
PY_DEF_RE = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([a-zA-Z_]\w*)")
TYPE_DEF_RE = re.compile(r"^\s*(?:typedef\s+)?(?:struct|class|union|enum)\s+([a-zA-Z_]\w*)")
INCLUDE_RE = re.compile(r'^(\s*#\s*include\s*)(&quot;|&lt;)([^&]+)(&quot;|&gt;)')
ARCH_IFDEF_RE = re.compile(r"^\s*#\s*(?:if|ifdef|elif)\b.*(?:__CUDACC__|__AVX2__|__AVX512F__|__ARM_NEON|PADDLE_WITH_CUDA|BRPC_WITH_RDMA|_POSIX_MAPPED_FILES)")
def scan_dir(base_dir: pathlib.Path):
    files = {}
    if not base_dir.exists():
        return files
    for root, dirs, filenames in os.walk(base_dir):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for fname in filenames:
            if fname.endswith(VALID_EXTS) and not fname.startswith("test_"):
                full_path = pathlib.Path(root) / fname
                rel_path = full_path.relative_to(base_dir).as_posix()
                files[rel_path] = full_path.read_text(encoding="utf-8", errors="replace")
    return files


def index_version(files: dict):
    defs = defaultdict(list)
    tooltips = {}
    for path, text in files.items():
        for idx, line in enumerate(text.splitlines(), 1):
            for rx in (MACRO_DEF_RE, CPP_FUNC_RE, PY_DEF_RE, TYPE_DEF_RE):
                m = rx.match(line)
                if m and m.group(1) not in IGNORE_WORDS:
                    sym = m.group(1)
                    defs[sym].append([path, idx])
                    tooltips.setdefault(sym, line.strip()[:120])
                    break

    known = set(defs.keys())
    def_locs = {tuple(loc) for locs in defs.values() for loc in locs}
    refs = defaultdict(list)

    for path, text in files.items():
        for idx, line in enumerate(text.splitlines(), 1):
            code_part = line.split("//")[0].split("#")[0]
            for m in re.finditer(r"\b([a-zA-Z_]\w*)\b", code_part):
                w = m.group(1)
                if w in known and len(refs[w]) < 250 and (path, idx) not in def_locs:
                    refs[w].append([path, idx])

    xref = {sym: {"defs": defs[sym][:35], "refs": refs[sym]} for sym in known}
    return xref, tooltips


def resolve_include(inc_path: str, cur_path: str, all_paths: set):
    if inc_path in all_paths:
        return inc_path
    cur_dir = pathlib.PurePosixPath(cur_path).parent
    candidates = [
        str(cur_dir / inc_path),
        f"src/{inc_path}",
        f"include/{inc_path}",
        f"source/{inc_path}",
        f"src/api/{inc_path}",
        f"src/lstm/{inc_path}",
    ]
    for cand in candidates:
        norm = os.path.normpath(cand).replace("\\", "/")
        if norm in all_paths:
            return norm
    return None


def compute_added_lines(prev_text: str | None, cur_text: str) -> set:
    if not prev_text:
        return set()
    added = set()
    matcher = difflib.SequenceMatcher(None, prev_text.splitlines(), cur_text.splitlines(), autojunk=False)
    for tag, _, _, j1, j2 in matcher.get_opcodes():
        if tag in ("insert", "replace"):
            added.update(range(j1 + 1, j2 + 1))
    return added


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{tag} — {path}</title>
<style>
  body {{ margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: #0d1117; color: #c9d1d9; display: flex; flex-direction: column; height: 100vh; }}
  header {{ background: #161b22; padding: 10px 16px; border-bottom: 1px solid #30363d; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
  select, button, input {{ background: #21262d; color: #c9d1d9; border: 1px solid #30363d; border-radius: 6px; padding: 4px 10px; cursor: pointer; }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 6px; padding: 6px 16px; background: #161b22; border-bottom: 1px solid #30363d; }}
  .pill {{ background: #1f6feb22; color: #58a6ff; padding: 2px 8px; border-radius: 12px; font-size: 12px; text-decoration: none; }}
  .workspace {{ display: flex; flex: 1; overflow: hidden; }}
  .code-pane {{ flex: 1; overflow: auto; padding: 12px 0; }}
  .line {{ display: flex; padding: 0 16px; line-height: 1.45; font-size: 13px; white-space: pre; }}
  .line:target {{ background: #bb800933; }}
  .line.added {{ border-left: 3px solid #3fb950; background: #2ea04315; }}
  .line.arch-hw {{ border-left: 3px solid #d29922; background: #d2992218; }}
  .lno {{ width: 52px; color: #6e7681; text-decoration: none; user-select: none; flex-shrink: 0; }}
  .sym {{ color: #79c0ff; cursor: pointer; }}
  .sym:hover {{ text-decoration: underline; }}
  .ipc {{ color: #ff7b72; font-weight: bold; cursor: pointer; }}
  .inc {{ color: #a5d6ff; text-decoration: underline; }}
  #xref-modal {{ display: none; position: fixed; bottom: 16px; right: 24px; width: 460px; max-height: 55vh; overflow: auto; background: #161b22; border: 1px solid #58a6ff; border-radius: 8px; padding: 12px; z-index: 50; box-shadow: 0 8px 24px #000000aa; }}
  #notes-drawer {{ width: 360px; background: #161b22; border-left: 1px solid #30363d; padding: 12px; display: none; flex-direction: column; gap: 8px; overflow-y: auto; }}
  textarea {{ flex: 1; min-height: 140px; background: #0d1117; color: #c9d1d9; border: 1px solid #30363d; border-radius: 6px; padding: 8px; font-family: sans-serif; }}
  .drop-zone {{ border: 1px dashed #58a6ff; border-radius: 6px; padding: 10px; text-align: center; font-size: 12px; color: #8b949e; }}
</style>
</head>
<body>
<header>
  <a href="{root_rel}index.html" style="color:#58a6ff;text-decoration:none;font-weight:bold;">Baidu AI/Systems, Vision/OCR &amp; Disk-Offload Mega-Explorer</a>
  <select onchange="switchVersion(this.value)">{version_options}</select>
  <span>{path}</span>
  <button onclick="toggleNotes()">Notes &amp; Multi-PDF Vault</button>
</header>
<div class="pills">{pills_html}</div>
<div class="workspace">
  <div class="code-pane">{code_html}</div>
  <aside id="notes-drawer">
    <strong>Dual-Key Encrypted Notes &amp; Multi-PDF Vault</strong>
    <small style="color:#8b949e;">Default / Master Recovery Key: <code>GATE_CS_MASTER_2026</code></small>
    <input type="password" id="note-pass" value="GATE_CS_MASTER_2026" placeholder="Password (or Master Recovery Key)">
    <select id="note-scope">
      <option value="file:{path}">File: {path}</option>
      <option value="mod:{module_dir}">Module: {module_dir}/</option>
    </select>
    <textarea id="note-text" placeholder="Write PIR/CINN, bthread, Cyber RT, MuPDF, Tesseract LSTM, YOLO, or AirLLM/mmap notes here..."></textarea>
    <div class="drop-zone">
      Add / Append PDFs or Diagrams:
      <input type="file" id="note-file" accept=".pdf,image/*" multiple style="margin-top:6px;width:100%;">
    </div>
    <div style="display:flex;gap:6px;">
      <button onclick="saveVault(false)" style="border-color:#3fb950;color:#3fb950;">Save / Append PDFs</button>
      <button onclick="loadVault()">Load / Decrypt</button>
    </div>
    <div id="attachments-list"></div>
  </aside>
</div>
<div id="xref-modal"></div>
<script src="{root_rel}{tag}/xref_index.js"></script>
<script>
const ROOT_REL = "{root_rel}";
const CUR_TAG = "{tag}";
const CUR_PATH = "{path}";
const MASTER_KEY = "GATE_CS_MASTER_2026";
let currentVaultState = {{ text: "", attachments: [] }};

function switchVersion(newTag) {{
  window.location.href = ROOT_REL + newTag + "/" + CUR_PATH + ".html";
}}

function showXref(sym) {{
  const data = window.XREF_INDEX && window.XREF_INDEX[sym];
  if (!data) return;
  const box = document.getElementById("xref-modal");
  let html = `<div style="display:flex;justify-content:space-between;"><strong>${{sym}}</strong><button onclick="this.parentElement.parentElement.style.display='none'">✕</button></div>`;
  html += `<div style="color:#3fb950;margin-top:6px;">Definitions (${{data.defs.length}})</div>`;
  data.defs.forEach(([f, l]) => {{
    html += `<div><a style="color:#58a6ff" href="${{ROOT_REL}}${{CUR_TAG}}/${{f}}.html#L${{l}}">${{f}}:${{l}}</a></div>`;
  }});
  html += `<div style="color:#d29922;margin-top:6px;">References (${{data.refs.length}})</div>`;
  data.refs.forEach(([f, l]) => {{
    html += `<div><a style="color:#c9d1d9" href="${{ROOT_REL}}${{CUR_TAG}}/${{f}}.html#L${{l}}">${{f}}:${{l}}</a></div>`;
  }});
  box.innerHTML = html;
  box.style.display = "block";
}}

function toggleNotes() {{
  const d = document.getElementById("notes-drawer");
  d.style.display = d.style.display === "none" ? "flex" : "none";
}}
function openDB() {{
  return new Promise((res, rej) => {{
    const req = indexedDB.open("BaiduVisionOcrOffloadVault", 1);
    req.onupgradeneeded = () => req.result.createObjectStore("notes");
    req.onsuccess = () => res(req.result);
    req.onerror = () => rej(req.error);
  }});
}}

async function deriveKey(password, salt) {{
  const enc = new TextEncoder();
  const baseKey = await crypto.subtle.importKey("raw", enc.encode(password), "PBKDF2", false, ["deriveKey"]);
  return crypto.subtle.deriveKey(
    {{ name: "PBKDF2", salt, iterations: 100000, hash: "SHA-256" }},
    baseKey,
    {{ name: "AES-GCM", length: 256 }},
    false,
    ["encrypt", "decrypt"]
  );
}}

async function encryptWithPass(password, plainBytes) {{
  const salt = crypto.getRandomValues(new Uint8Array(16));
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const key = await deriveKey(password, salt);
  const cipher = await crypto.subtle.encrypt({{ name: "AES-GCM", iv }}, key, plainBytes);
  return {{ salt: Array.from(salt), iv: Array.from(iv), cipher: Array.from(new Uint8Array(cipher)) }};
}}

async function decryptWithPass(password, slot) {{
  const key = await deriveKey(password, new Uint8Array(slot.salt));
  return crypto.subtle.decrypt({{ name: "AES-GCM", iv: new Uint8Array(slot.iv) }}, key, new Uint8Array(slot.cipher));
}}

function renderAttachments() {{
  const list = document.getElementById("attachments-list");
  list.innerHTML = "";
  currentVaultState.attachments.forEach((att, idx) => {{
    const blob = new Blob([new Uint8Array(att.bytes)], {{ type: att.type || "application/pdf" }});
    const url = URL.createObjectURL(blob);
    list.innerHTML += `<div style="display:flex;justify-content:space-between;align-items:center;margin-top:6px;background:#0d1117;padding:4px 8px;border-radius:4px;border:1px solid #30363d;">` +
      `<a style="color:#58a6ff;font-size:12px;overflow:hidden;text-overflow:ellipsis;" href="${{url}}" download="${{att.name}}" target="_blank">${{att.name}}</a>` +
      `<button style="padding:1px 6px;color:#ff7b72;font-size:11px;" onclick="removeAttachment(${{idx}})">✕</button></div>`;
  }});
}}

async function removeAttachment(idx) {{
  currentVaultState.attachments.splice(idx, 1);
  renderAttachments();
  await saveVault(true);
}}

async function saveVault(skipFileInput = false) {{
  const pass = document.getElementById("note-pass").value.trim() || MASTER_KEY;
  const scope = document.getElementById("note-scope").value;
  currentVaultState.text = document.getElementById("note-text").value;

  if (!skipFileInput) {{
    const fileInput = document.getElementById("note-file");
    for (const f of fileInput.files) {{
      const buf = await f.arrayBuffer();
      currentVaultState.attachments.push({{ name: f.name, type: f.type, bytes: Array.from(new Uint8Array(buf)) }});
    }}
    fileInput.value = "";
  }}

  const plainBytes = new TextEncoder().encode(JSON.stringify(currentVaultState));
  const userSlot = await encryptWithPass(pass, plainBytes);
  const masterSlot = await encryptWithPass(MASTER_KEY, plainBytes);
  const db = await openDB();
  const tx = db.transaction("notes", "readwrite");
  tx.objectStore("notes").put({{ userSlot, masterSlot }}, scope);
  renderAttachments();
  alert("Encrypted & saved locally (recoverable via your password OR Master Key)!");
}}

async function loadVault() {{
  const pass = document.getElementById("note-pass").value.trim() || MASTER_KEY;
  const scope = document.getElementById("note-scope").value;
  const db = await openDB();
  const tx = db.transaction("notes", "readonly");
  const req = tx.objectStore("notes").get(scope);
  req.onsuccess = async () => {{
    if (!req.result) {{
      currentVaultState = {{ text: "", attachments: [] }};
      renderAttachments();
      return alert("No saved notes or PDFs for this scope yet.");
    }}
    try {{
      let plain;
      if (req.result.userSlot) {{
        try {{
          plain = await decryptWithPass(pass, req.result.userSlot);
        }} catch (_) {{
          plain = await decryptWithPass(pass, req.result.masterSlot);
        }}
      }} else {{
        plain = await decryptWithPass(pass, req.result);
      }}
      currentVaultState = JSON.parse(new TextDecoder().decode(plain));
      document.getElementById("note-text").value = currentVaultState.text || "";
      renderAttachments();
    }} catch (e) {{
      alert("Wrong password. Tip: enter Master Recovery Key GATE_CS_MASTER_2026.");
    }}
  }};
}}
</script>
</body>
</html>
"""


def main():
    repos_root = pathlib.Path(sys.argv[1])
    out_dir = pathlib.Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    version_files = {}
    for v in VERSION_META:
        tag = v["tag"]
        print(f"Scanning {tag}...")
        version_files[tag] = scan_dir(repos_root / tag)

    prev_files = {}
    prev_family = None
    for v in VERSION_META:
        tag = v["tag"]
        family = tag.split("-")[0]
        files = version_files[tag]
        if not files:
            continue
        print(f"Indexing & rendering {tag}...")
        all_paths = set(files.keys())
        xref, tooltips = index_version(files)
        known = set(xref.keys())

        tag_dir = out_dir / tag
        tag_dir.mkdir(parents=True, exist_ok=True)
        (tag_dir / "xref_index.js").write_text("window.XREF_INDEX = " + json.dumps(xref) + ";", encoding="utf-8")

        for path, text in files.items():
            prev_text = prev_files.get(path) if family == prev_family else None
            added_lines = compute_added_lines(prev_text if prev_text != text else None, text)

            depth = len(pathlib.PurePosixPath(path).parts)
            root_rel = "../" * depth
            pills = []
            code_rows = []

            for idx, raw_line in enumerate(text.splitlines(), 1):
                for rx in (CPP_FUNC_RE, PY_DEF_RE):
                    m = rx.match(raw_line)
                    if m and m.group(1) not in IGNORE_WORDS and len(pills) < 12:
                        pills.append(f'<a class="pill" href="#L{idx}">{html.escape(m.group(1))}</a>')
                        break

                esc = html.escape(raw_line)
                inc_m = INCLUDE_RE.match(esc)
                if inc_m:
                    target = resolve_include(inc_m.group(3), path, all_paths)
                    if target:
                        rel_href = os.path.relpath(f"{tag}/{target}.html", f"{tag}/{pathlib.PurePosixPath(path).parent}").replace("\\", "/")
                        rendered_line = f'{inc_m.group(1)}{inc_m.group(2)}<a class="inc" href="{rel_href}">{inc_m.group(3)}</a>{inc_m.group(4)}'
                    else:
                        rendered_line = esc
                else:
                    def repl(m):
                        w = m.group(1)
                        if w in CORE_PRIMITIVES:
                            return f'<span class="ipc" onclick="showXref(\'{w}\')">{w}</span>'
                        if w in known:
                            tip = html.escape(tooltips.get(w, ""), quote=True)
                            return f'<span class="sym" title="{tip}" onclick="showXref(\'{w}\')">{w}</span>'
                        return w
                    rendered_line = re.sub(r"\b([a-zA-Z_]\w*)\b", repl, esc)

                if ARCH_IFDEF_RE.match(raw_line):
                    cls = "line arch-hw"
                elif idx in added_lines:
                    cls = "line added"
                else:
                    cls = "line"
                code_rows.append(f'<div class="{cls}" id="L{idx}"><a class="lno" href="#L{idx}">{idx}</a><span>{rendered_line}</span></div>')

            ver_opts = "".join(f'<option value="{ver}" {"selected" if ver == tag else ""}>{ver}</option>' for ver in VERSIONS if version_files.get(ver))
            mod_dir = str(pathlib.PurePosixPath(path).parent)
            out_file = tag_dir / f"{path}.html"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(
                HTML_TEMPLATE.format(
                    tag=tag, path=path, root_rel=root_rel, version_options=ver_opts,
                    pills_html="".join(pills), code_html="\n".join(code_rows), module_dir=mod_dir
                ),
                encoding="utf-8"
            )
        prev_files = files
        prev_family = family

        quick_links = "".join(
            f'<li><a href="{sf}.html" style="color:#58a6ff;">{sf}</a></li>'
            for sf in v["start_files"] if sf in all_paths
        )
        file_list = "".join(f'<li><a href="{p}.html" style="color:#c9d1d9;">{p}</a></li>' for p in sorted(files))
        (out_dir / tag / "index.html").write_text(
            f'<body style="background:#0d1117;color:#c9d1d9;font-family:monospace;padding:20px;">'
            f'<p><a href="../index.html" style="color:#58a6ff;">&larr; All Baidu, Vision/OCR &amp; Disk-Offload Milestones</a></p>'
            f'<h2>{tag} — {v["era"]}</h2>'
            f'<p style="color:#8b949e;">{v["notes"]}</p>'
            f'<h3 style="color:#3fb950;">Start Here</h3><ul>{quick_links}</ul>'
            f'<h3>All Indexed Files ({len(files)})</h3><ul>{file_list}</ul></body>',
            encoding="utf-8"
        )

    rows = []
    for v in VERSION_META:
        tag = v["tag"]
        count = len(version_files[tag])
        if not count:
            continue
        start_html = "<br>".join(
            f'<a href="{tag}/{sf}.html" style="color:#79c0ff;font-size:12px;">{pathlib.PurePosixPath(sf).name}</a>'
            for sf in v["start_files"] if sf in version_files[tag]
        )
        rows.append(
            f'<tr style="border-bottom:1px solid #30363d;">'
            f'<td style="padding:12px;"><a href="{tag}/index.html" style="color:#58a6ff;font-weight:bold;">{tag}</a></td>'
            f'<td style="padding:12px;color:#3fb950;">{v["era"]}</td>'
            f'<td style="padding:12px;">{v["repo_label"]}</td>'
            f'<td style="padding:12px;">{count} files</td>'
            f'<td style="padding:12px;">{start_html}</td>'
            f'<td style="padding:12px;color:#8b949e;font-family:sans-serif;">{v["notes"]}</td>'
            f'</tr>'
        )

    hw_rows = "".join(
        f'<tr style="border-bottom:1px solid #30363d;">'
        f'<td style="padding:10px;"><a href="{htag}/{hp}.html" style="color:#ff7b72;">{htag}/{hp}</a></td>'
        f'<td style="padding:10px;color:#d29922;">{desc}</td>'
        f'</tr>'
        for htag, hp, desc in MACHINE_HOTSPOTS if hp in version_files.get(htag, {})
    )

    front_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Baidu AI/Systems, Vision/OCR &amp; Disk-Offload Mega-Explorer (30 Milestones)</title>
<style>
  body {{ background: #0d1117; color: #c9d1d9; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; padding: 32px; max-width: 1260px; margin: auto; }}
  h1, h2 {{ color: #f0f6fc; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 16px; background: #161b22; border: 1px solid #30363d; border-radius: 8px; overflow: hidden; }}
  th {{ text-align: left; padding: 12px; background: #21262d; color: #f0f6fc; border-bottom: 1px solid #30363d; }}
</style>
</head>
<body>
  <h1>Baidu AI/Systems, Vision/OCR &amp; Disk-Offload Mega-Explorer (30 Milestones)</h1>
  <p style="color:#8b949e;font-family:sans-serif;line-height:1.6;">
    Traces 8 engines across 30 incremental milestones: <strong>Baidu PaddlePaddle</strong>, <strong>PaddleOCR</strong>, <strong>Apache brpc</strong>, <strong>Baidu Apollo Cyber RT</strong>, <strong>MuPDF</strong>, <strong>Tesseract OCR</strong>, <strong>Ultralytics YOLO</strong>, and <strong>AirLLM / llama.cpp Disk-Offload Streaming</strong>.
  </p>
  <table>
    <thead>
      <tr>
        <th>Milestone</th>
        <th>Architectural Era</th>
        <th>Repository</th>
        <th>Indexed Files</th>
        <th>Start Here</th>
        <th>Key Breakthroughs</th>
      </tr>
    </thead>
    <tbody>{"".join(rows)}</tbody>
  </table>

  <h2 style="margin-top:32px;color:#ff7b72;">PIR/CINN, bthread Fibers, Cyber RT SHM, AVX2 LSTM &amp; Disk-Offload mmap Hotspots</h2>
  <table>
    <thead>
      <tr><th>Engine / Hardware Boundary File</th><th>Architectural Role</th></tr>
    </thead>
    <tbody>{hw_rows}</tbody>
  </table>
</body>
</html>"""
    (out_dir / "index.html").write_text(front_html, encoding="utf-8")


if __name__ == "__main__":
    main()
