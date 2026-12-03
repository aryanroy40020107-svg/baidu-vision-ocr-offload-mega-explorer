
#!/usr/bin/env python3
"""Build a cross-linked source-code exploration website."""

from __future__ import annotations

import difflib
import html
import json
import os
import pathlib
import re
import sys

from collections import defaultdict
from typing import Any

# --------------------------------------------------
# Configuration
# --------------------------------------------------

MAX_SITE_BYTES = 880 * 1024 * 1024

VALID_EXTS = {
    ".c",
    ".cc",
    ".cpp",
    ".cu",
    ".cuh",
    ".h",
    ".hpp",
    ".py",
}

SKIP_DIRS = {
    ".git",
    "test",
    "tests",
    "doc",
    "docs",
    "third_party",
    "benchmark",
    "testing",
    "__pycache__",
    "node_modules",
}

MAX_SOURCE_FILE_BYTES = 2 * 1024 * 1024

# --------------------------------------------------
# Language patterns
# --------------------------------------------------

IDENTIFIER_RE = re.compile(
    r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b"
)

CPP_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s*[<"]([^>"]+)[>"]',
    re.MULTILINE,
)

PYTHON_IMPORT_RE = re.compile(
    r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))",
    re.MULTILINE,
)

PYTHON_DEF_RE = re.compile(
    r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)",
    re.MULTILINE,
)

CLASS_DEF_RE = re.compile(
    r"^\s*class\s+([A-Za-z_]\w*)",
    re.MULTILINE,
)

CPP_DEF_RE = re.compile(
    r"""
    ^\s*
    (?:(?:inline|static|virtual|constexpr|extern)\s+)*
    (?:[\w:*&<>,~]+\s+)+
    ([A-Za-z_~]\w*)
    \s*\([^;{}]*\)
    \s*(?:const\s*)?
    (?:noexcept\s*)?
    \{
    """,
    re.MULTILINE | re.VERBOSE,
)

# --------------------------------------------------
# Architecture-specific conditions
# --------------------------------------------------

ARCH_IFDEF_RE = re.compile(
    r"""
    ^\s*#\s*
    (?:if|ifdef|elif)
    \b.*
    (?:
        CUDACC
        |AVX2
        |AVX512F
        |__ARM_NEON
        |PADDLE_WITH_CUDA
        |BRPC_WITH_RDMA
        |_POSIX_MAPPED_FILES
        |GGML_USE_CUDA
    )
    """,
    re.MULTILINE | re.VERBOSE,
)

# --------------------------------------------------
# Identifier filtering
# --------------------------------------------------

IGNORE_WORDS = {
    "if", "else", "elif", "for", "while", "do",
    "switch", "case", "default", "break",
    "continue", "return", "goto", "sizeof",
    "typedef", "struct", "union", "enum",
    "class", "namespace", "template", "typename",
    "using", "public", "private", "protected",
    "virtual", "override", "final", "static",
    "extern", "const", "constexpr", "volatile",
    "inline", "void", "char", "short", "int",
    "long", "float", "double", "bool", "auto",
    "signed", "unsigned", "NULL", "nullptr",
    "true", "false", "size_t",
    "def", "import", "from", "as", "pass",
    "None", "True", "False", "self", "cls",
    "std", "torch", "nn", "np",
}

CORE_PRIMITIVES = {
    "TransformerModel",
    "Attention",
    "Block",
    "GPT",
    "DenseTensor",
    "Program",
    "Executor",
    "Tracer",
    "TaskGroup",
    "Socket",
    "Server",
    "IOBuf",
    "Node",
    "Scheduler",
    "ShmTransmitter",
    "fz_context",
    "pdf_document",
    "TessBaseAPI",
    "LSTMRecognizer",
    "DetectionModel",
    "C2f",
    "C3k2",
    "AirLLMBaseModel",
    "llama_mmap",
    "DeepSpeedZeroOptimizer_Stage3",
    "AlignDevicesHook",
}

# --------------------------------------------------
# Shared project structures
# --------------------------------------------------

VERSION_META: list[dict[str, Any]] = []

MACHINE_HOTSPOTS: list[tuple[str, str, str]] = []

VERSIONS: list[str] = []

# Populated after milestone definitions are loaded.
def initialize_versions() -> None:
    """Validate and initialize milestone identifiers."""

    global VERSIONS

    VERSIONS = [
        item["tag"]
        for item in VERSION_META
    ]

    if len(VERSIONS) != len(set(VERSIONS)):
        raise ValueError("Duplicate milestone tags detected.")

    for item in VERSION_META:
        required = {
            "tag",
            "era",
            "notes",
            "repo_label",
            "start_files",
        }

        missing = required.difference(item)

        if missing:
            raise ValueError(
                f"Milestone {item.get('tag', '<unknown>')} "
                f"is missing fields: {sorted(missing)}"
            )

# ==================================================
# CHUNK 2: SOURCE SCANNING & CROSS-REFERENCE INDEX
# ==================================================

def scan_dir(base_dir: pathlib.Path) -> dict[str, str]:
    """Read supported source files safely."""

    files: dict[str, str] = {}

    if not base_dir.is_dir():
        return files

    for root, dirs, filenames in os.walk(base_dir):
        dirs[:] = sorted(
            d for d in dirs
            if d not in SKIP_DIRS
        )

        for filename in sorted(filenames):
            path = pathlib.Path(root) / filename

            if path.suffix.lower() not in VALID_EXTS:
                continue

            if filename.startswith("test_"):
                continue

            try:
                if path.stat().st_size > MAX_SOURCE_FILE_BYTES:
                    continue

                relative = path.relative_to(base_dir).as_posix()

                files[relative] = path.read_text(
                    encoding="utf-8",
                    errors="replace",
                )

            except (OSError, UnicodeError) as exc:
                print(f"Skipping {path}: {exc}", file=sys.stderr)

    return files


# ==================================================
# DEFINITION EXTRACTION
# ==================================================

def extract_definitions(text: str) -> list[tuple[str, int]]:
    """Extract Python and C/C++ symbol definitions."""

    results = []

    patterns = (
        PYTHON_DEF_RE,
        CLASS_DEF_RE,
        CPP_DEF_RE,
    )

    for pattern in patterns:
        for match in pattern.finditer(text):
            symbol = match.group(1)

            if symbol in IGNORE_WORDS:
                continue

            if len(symbol) < 3:
                continue

            line_number = text.count(
                "\n", 0, match.start()
            ) + 1

            results.append((symbol, line_number))

    return sorted(set(results), key=lambda item: item[1])


# ==================================================
# CROSS-REFERENCE INDEX
# ==================================================

def index_version(
    files: dict[str, str],
) -> tuple[dict, dict]:
    """Build symbol definitions, references and tooltips."""

    definitions = defaultdict(list)
    references = defaultdict(list)
    tooltips = {}

    for path, source in files.items():
        lines = source.splitlines()

        for symbol, line_number in extract_definitions(source):
            definitions[symbol].append(
                [path, line_number]
            )

            tooltips.setdefault(
                symbol,
                lines[line_number - 1].strip()[:160],
            )

    known_symbols = set(definitions)

    definition_locations = {
        (path, line)
        for locations in definitions.values()
        for path, line in locations
    }

    for path, source in files.items():
        for line_number, line in enumerate(
            source.splitlines(), 1
        ):
            # Basic comment filtering.
            code = line.split("//", 1)[0]

            for match in IDENTIFIER_RE.finditer(code):
                symbol = match.group()

                if symbol not in known_symbols:
                    continue

                if symbol in IGNORE_WORDS:
                    continue

                if (path, line_number) in definition_locations:
                    continue

                locations = references[symbol]

                if len(locations) < 400:
                    location = [path, line_number]

                    if location not in locations:
                        locations.append(location)

    xref = {}

    for symbol in sorted(known_symbols):
        xref[symbol] = {
            "defs": definitions[symbol][:50],
            "refs": references[symbol],
        }

    return xref, tooltips


# ==================================================
# VERSION DIFFERENCES
# ==================================================

def compute_added_lines(
    prev_text: str | None,
    cur_text: str,
) -> set[int]:
    """Identify lines introduced in the current version."""

    if prev_text is None:
        return set()

    added = set()

    matcher = difflib.SequenceMatcher(
        None,
        prev_text.splitlines(),
        cur_text.splitlines(),
        autojunk=True,
    )

    for tag, _, _, new_start, new_end in matcher.get_opcodes():
        if tag in ("insert", "replace"):
            added.update(
                range(new_start + 1, new_end + 1)
            )

    return added


# ==================================================
# HTML VIEWER TEMPLATE
# ==================================================

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">

<title>{tag} - {path}</title>

<style>
* { box-sizing: border-box; }

body {
    margin: 0;
    font-family: ui-monospace, monospace;
    background: #0d1117;
    color: #c9d1d9;
    display: flex;
    flex-direction: column;
    height: 100vh;
}

header {
    background: #161b22;
    padding: 10px 16px;
    border-bottom: 1px solid #30363d;
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
}

select, button, input {
    background: #21262d;
    color: #c9d1d9;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 5px 10px;
}

button { cursor: pointer; }

.pills {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    padding: 8px 16px;
    background: #161b22;
}

.pill {
    background: #1f6feb22;
    color: #58a6ff;
    padding: 3px 8px;
    border-radius: 12px;
    font-size: 12px;
    text-decoration: none;
}

.workspace {
    display: flex;
    flex: 1;
    min-height: 0;
    overflow: hidden;
}

.code-pane {
    flex: 1;
    overflow: auto;
    padding: 12px 0;
}

.line {
    display: flex;
    padding: 0 16px;
    line-height: 1.45;
    font-size: 13px;
    white-space: pre;
}

.line:target { background: #bb800933; }

.line.added {
    border-left: 3px solid #3fb950;
    background: #2ea04315;
}

.line.arch-hw {
    border-left: 3px solid #d29922;
    background: #d2992218;
}

.lno {
    width: 52px;
    color: #6e7681;
    text-decoration: none;
    user-select: none;
    flex-shrink: 0;
}

.sym {
    color: #79c0ff;
    cursor: pointer;
}

.sym:hover { text-decoration: underline; }

.inc {
    color: #a5d6ff;
    text-decoration: underline;
}

#xref-modal {
    display: none;
    position: fixed;
    bottom: 16px;
    right: 24px;
    width: min(460px, 90vw);
    max-height: 55vh;
    overflow: auto;
    background: #161b22;
    border: 1px solid #58a6ff;
    border-radius: 8px;
    padding: 12px;
    z-index: 50;
}

#notes-drawer {
    width: min(360px, 90vw);
    background: #161b22;
    border-left: 1px solid #30363d;
    padding: 12px;
    display: none;
    flex-direction: column;
    gap: 8px;
    overflow-y: auto;
}

textarea {
    min-height: 140px;
    background: #0d1117;
    color: #c9d1d9;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 8px;
    font-family: sans-serif;
}

.drop-zone {
    border: 1px dashed #58a6ff;
    border-radius: 6px;
    padding: 10px;
    text-align: center;
}

@media (max-width: 700px) {
    #notes-drawer { width: 100%; }
    .workspace { flex-direction: column; }
}
</style>
</head>

<body>

<header>
<a href="{root_rel}index.html"
   style="color:#58a6ff;text-decoration:none;font-weight:bold;">
GPT-1 / llm.c / FlashAttention / Baidu Vision OCR Explorer
</a>

<select onchange="switchVersion(this.value)">
{version_options}
</select>

<span>{path}</span>

<button onclick="toggleNotes()">
Notes &amp; PDF Vault
</button>
</header>

<div class="pills">{pills_html}</div>

<div class="workspace">

<div class="code-pane">
{code_html}
</div>

<aside id="notes-drawer">

<strong>Notes &amp; Multi-PDF Vault</strong>

<small style="color:#8b949e;">
Encrypted notes and attachments
</small>

<input
    type="password"
    id="note-pass"
    autocomplete="current-password"
    placeholder="Enter encryption password"
>

<select id="note-scope">
<option value="file:{path}">Current file</option>
<option value="mod:{module_dir}">Current module</option>
</select>

<textarea
    id="note-text"
    placeholder="Write your technical notes..."
></textarea>

<div class="drop-zone">
Add PDFs or diagrams

<input
    type="file"
    id="note-file"
    accept=".pdf,image/*"
    multiple
>
</div>

<div style="display:flex;gap:6px;">
<button onclick="saveVault(false)">Save / Append</button>
<button onclick="loadVault()">Load / Decrypt</button>
</div>

<div id="attachments-list"></div>

</aside>
</div>

<div id="xref-modal"></div>

<script src="{root_rel}{tag}/xref_index.js"></script>

<script>
const ROOT_REL = {root_json};
const CUR_TAG = {tag_json};
const CUR_PATH = {path_json};

let currentVaultState = {
    text: "",
    attachments: []
};

function switchVersion(newTag) {
    if (!/^[a-zA-Z0-9._-]+$/.test(newTag)) return;

    const target =
        ROOT_REL + newTag + "/" + CUR_PATH + ".html";

    window.location.href = target;
}

function showXref(sym) {
    const data = window.XREF_INDEX?.[sym];

    if (!data) return;

    const box = document.getElementById("xref-modal");
    box.replaceChildren();

    const heading = document.createElement("strong");
    heading.textContent = sym;
    box.appendChild(heading);

    const close = document.createElement("button");
    close.textContent = "Close";
    close.onclick = () => box.style.display = "none";
    box.appendChild(close);

    function addLocations(title, locations) {
        const section = document.createElement("div");
        section.textContent = title + " (" + locations.length + ")";
        box.appendChild(section);

        locations.forEach(([file, line]) => {
            const link = document.createElement("a");

            link.textContent = file + ":" + line;
            link.style.display = "block";
            link.style.color = "#58a6ff";

            link.href =
                ROOT_REL + CUR_TAG + "/" +
                file.split("/").map(encodeURIComponent).join("/") +
                ".html#L" + line;

            box.appendChild(link);
        });
    }

    addLocations("Definitions", data.defs || []);
    addLocations("References", data.refs || []);

    box.style.display = "block";
}

function toggleNotes() {
    const drawer = document.getElementById("notes-drawer");

    drawer.style.display =
        drawer.style.display === "none" ? "flex" : "none";
}


// ==================================================
// INDEXEDDB COMPATIBILITY
// ==================================================

const DB_NAME = "BaiduVisionOcrOffloadVault";
const DB_VERSION = 1;
const STORE_NAME = "notes";

function openDB() {
    return new Promise((resolve, reject) => {
        if (!window.indexedDB) {
            reject(new Error("IndexedDB is unavailable."));
            return;
        }

        const request = indexedDB.open(
            DB_NAME,
            DB_VERSION
        );

        request.onupgradeneeded = () => {
            const db = request.result;

            if (!db.objectStoreNames.contains(STORE_NAME)) {
                db.createObjectStore(STORE_NAME);
            }
        };

        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);

        request.onblocked = () => {
            reject(new Error("Database upgrade is blocked."));
        };
    });
}


// ==================================================
// ENCRYPTION
// ==================================================

async function deriveKey(password, salt) {
    if (!password) {
        throw new Error("Encryption password is required.");
    }

    const encoder = new TextEncoder();

    const baseKey = await crypto.subtle.importKey(
        "raw",
        encoder.encode(password),
        "PBKDF2",
        false,
        ["deriveKey"]
    );

    return crypto.subtle.deriveKey(
        {
            name: "PBKDF2",
            salt,
            iterations: 100000,
            hash: "SHA-256"
        },
        baseKey,
        {
            name: "AES-GCM",
            length: 256
        },
        false,
        ["encrypt", "decrypt"]
    );
}


async function encryptWithPass(password, plainBytes) {
    const salt = crypto.getRandomValues(
        new Uint8Array(16)
    );

    const iv = crypto.getRandomValues(
        new Uint8Array(12)
    );

    const key = await deriveKey(password, salt);

    const cipher = await crypto.subtle.encrypt(
        {
            name: "AES-GCM",
            iv
        },
        key,
        plainBytes
    );

    return {
        version: 1,
        salt: Array.from(salt),
        iv: Array.from(iv),
        cipher: Array.from(new Uint8Array(cipher))
    };
}


async function decryptWithPass(password, slot) {
    const key = await deriveKey(
        password,
        new Uint8Array(slot.salt)
    );

    return crypto.subtle.decrypt(
        {
            name: "AES-GCM",
            iv: new Uint8Array(slot.iv)
        },
        key,
        new Uint8Array(slot.cipher)
    );
}
</script>

</body>
</html>
"""

// ================================================
// PDF VAULT: SAVE, LOAD & ATTACHMENTS
// ================================================

function renderAttachments() {
    const list = document.getElementById("attachments-list");
    list.replaceChildren();

    currentVaultState.attachments.forEach((att, idx) => {
        const row = document.createElement("div");
        const link = document.createElement("a");
        const remove = document.createElement("button");

        const blob = new Blob(
            [new Uint8Array(att.bytes)],
            { type: att.type || "application/pdf" }
        );

        const url = URL.createObjectURL(blob);

        link.href = url;
        link.download = att.name;
        link.textContent = att.name;

        remove.textContent = "Remove";
        remove.onclick = () => removeAttachment(idx);

        row.append(link, remove);
        list.appendChild(row);
    });
}

async function removeAttachment(idx) {
    currentVaultState.attachments.splice(idx, 1);
    renderAttachments();
    await saveVault(true);
}

async function saveVault(skipFileInput = false) {
    const password =
        document.getElementById("note-pass").value.trim();

    if (!password) {
        alert("Enter your encryption password.");
        return;
    }

    const scope =
        document.getElementById("note-scope").value;

    currentVaultState.text =
        document.getElementById("note-text").value;

    if (!skipFileInput) {
        const input = document.getElementById("note-file");

        for (const file of input.files) {
            if (file.size > 25 * 1024 * 1024) {
                alert("Individual attachment exceeds 25 MB.");
                continue;
            }

            const buffer = await file.arrayBuffer();

            currentVaultState.attachments.push({
                name: file.name,
                type: file.type,
                addedAt: new Date().toISOString(),
                bytes: Array.from(new Uint8Array(buffer))
            });
        }

        input.value = "";
    }

    const encoded = new TextEncoder().encode(
        JSON.stringify(currentVaultState)
    );

    const userSlot = await encryptWithPass(
        password,
        encoded
    );

    const db = await openDB();

    try {
        await new Promise((resolve, reject) => {
            const tx = db.transaction("notes", "readwrite");

            tx.objectStore("notes").put(
                {
                    userSlot,
                    savedAt: new Date().toISOString()
                },
                scope
            );

            tx.oncomplete = resolve;
            tx.onerror = () => reject(tx.error);
            tx.onabort = () => reject(tx.error);
        });

        renderAttachments();
        alert("Encrypted vault saved locally.");
    } finally {
        db.close();
    }
}

async function loadVault() {
    const password =
        document.getElementById("note-pass").value.trim();

    if (!password) {
        alert("Enter your encryption password.");
        return;
    }

    const scope =
        document.getElementById("note-scope").value;

    const db = await openDB();

    try {
        const record = await new Promise((resolve, reject) => {
            const tx = db.transaction("notes", "readonly");
            const request = tx.objectStore("notes").get(scope);

            request.onsuccess = () => resolve(request.result);
            request.onerror = () => reject(request.error);
        });

        if (!record) {
            alert("No saved notes or PDFs found.");
            return;
        }

        // Supports both the newer userSlot format and
        // the original dual-slot format.
        const slot = record.userSlot || record;

        const plain = await decryptWithPass(
            password,
            slot
        );

        currentVaultState = JSON.parse(
            new TextDecoder().decode(plain)
        );

        document.getElementById("note-text").value =
            currentVaultState.text || "";

        renderAttachments();

    } catch (error) {
        alert("Unable to decrypt this vault record. Check your password and encryption format.");
    } finally {
        db.close();
    }
}
</script>
</body>
</html>

# ==================================================
# CHUNK 3: FINAL HTML BUILD ENGINE
# ==================================================

def safe_json(value):
    """Serialize values safely for JavaScript."""

    return json.dumps(
        value,
        ensure_ascii=True,
    ).replace("<", "\\u003c")


def write_limited(path, content, state):
    """Write complete files without exceeding the site cap."""

    size = len(content)

    if state["bytes"] + size > MAX_SITE_BYTES:
        return False

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_name(path.name + ".tmp")

    temporary.write_bytes(content)
    os.replace(temporary, path)

    state["bytes"] += size

    return True


def render_template(values):
    """Replace template placeholders without formatting JS braces."""

    result = HTML_TEMPLATE

    for key, value in values.items():
        result = result.replace(
            "{" + key + "}",
            str(value),
        )

    return result


def build_import_target(raw_module, all_paths):
    """Resolve a Python import or C/C++ include to a source file."""

    module = raw_module.strip()

    if not module:
        return None

    candidates = [
        module,
        module.replace(".", "/"),
    ]

    for candidate in candidates:
        for path in all_paths:
            stem = path.rsplit(".", 1)[0]

            if path == candidate:
                return path

            if stem == candidate:
                return path

            if stem.endswith("/" + candidate):
                return path

    return None


def render_code_line(
    raw_line,
    known_symbols,
    tooltips,
    added,
    architecture,
    line_number,
    tag,
    path,
    root_rel,
    all_paths,
):
    """Generate one safely escaped source-code line."""

    escaped = html.escape(raw_line)

    import_match = CPP_INCLUDE_RE.match(raw_line)

    if import_match is None:
        import_match = PYTHON_IMPORT_RE.match(raw_line)

        if import_match:
            raw_module = (
                import_match.group(1)
                or import_match.group(2)
            )
        else:
            raw_module = None
    else:
        raw_module = import_match.group(1)

    if raw_module:
        target = build_import_target(
            raw_module,
            all_paths,
        )

        if target:
            target_url = (
                root_rel
                + tag
                + "/"
                + "/".join(
                    encode_component
                    for encode_component in target.split("/")
                )
                + ".html"
            )

            escaped_module = html.escape(raw_module)

            link = (
                '<a class="inc" href="'
                + html.escape(target_url, quote=True)
                + '">'
                + escaped_module
                + "</a>"
            )

            escaped = escaped.replace(
                escaped_module,
                link,
                1,
            )

    else:
        def replace_symbol(match):
            symbol = match.group(1)

            if symbol not in known_symbols:
                return symbol

            css_class = (
                "ipc"
                if symbol in CORE_PRIMITIVES
                else "sym"
            )

            return (
                '<span class="'
                + css_class
                + '" data-symbol="'
                + html.escape(symbol, quote=True)
                + '" onclick="showXref(this.dataset.symbol)">'
                + symbol
                + "</span>"
            )

        escaped = re.sub(
            r"\b([A-Za-z_]\w{2,})\b",
            replace_symbol,
            escaped,
        )

    if architecture:
        css_class = "line arch-hw"
    elif added:
        css_class = "line added"
    else:
        css_class = "line"

    return (
        f'<div class="{css_class}" id="L{line_number}">'
        f'<a class="lno" href="#L{line_number}">'
        f'{line_number}</a>'
        f'<span>{escaped}</span>'
        f'</div>'
    )


def main():
    if len(sys.argv) != 3:
        raise SystemExit(
            "Usage: python build_html.py REPOS_ROOT OUTPUT_DIR"
        )

    repos_root = pathlib.Path(sys.argv[1]).resolve()
    out_dir = pathlib.Path(sys.argv[2]).resolve()

    if not repos_root.is_dir():
        raise SystemExit(
            f"Repository directory not found: {repos_root}"
        )

    initialize_versions()

    state = {"bytes": 0}

    prev_files = {}
    prev_family = None

    generated_versions = []

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for version in VERSION_META:
        tag = version["tag"]

        source_dir = repos_root / tag

        print(f"\nScanning {tag}...")

        files = scan_dir(source_dir)

        if not files:
            print(f"Skipping empty milestone: {tag}")
            continue

        family = tag.rsplit("-", 1)[0]

        print(
            f"Indexing {tag}: {len(files)} source files"
        )

        xref, tooltips = index_version(files)

        known_symbols = set(xref)

        tag_dir = out_dir / tag

        tag_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        xref_content = (
            "window.XREF_INDEX = "
            + json.dumps(
                xref,
                ensure_ascii=True,
            )
            + ";"
        ).encode("utf-8")

        if not write_limited(
            tag_dir / "xref_index.js",
            xref_content,
            state,
        ):
            print("Size cap reached.")
            break

        all_paths = set(files)

        version_options = "".join(
            (
                f'<option value="{html.escape(item["tag"], quote=True)}">'
                f'{html.escape(item["tag"])}</option>'
            )
            for item in VERSION_META
            if (repos_root / item["tag"]).is_dir()
        )

        rendered_count = 0
        current_files = {}

        for path, source in sorted(files.items()):
            output_file = tag_dir / (path + ".html")

            depth = len(
                pathlib.PurePosixPath(path).parts
            )

            root_rel = "../" * (depth + 1)

            previous = (
                prev_files.get(path)
                if family == prev_family
                else None
            )

            added_lines = compute_added_lines(
                previous,
                source,
            )

            lines = source.splitlines()

            pills = []

            for symbol, line_number in extract_definitions(source):
                if len(pills) >= 14:
                    break

                pills.append(
                    '<a class="pill" href="#L'
                    + str(line_number)
                    + '">'
                    + html.escape(symbol)
                    + '</a>'
                )

            rows = []

            for line_number, raw_line in enumerate(lines, 1):
                rendered = render_code_line(
                    raw_line=raw_line,
                    known_symbols=known_symbols,
                    tooltips=tooltips,
                    added=line_number in added_lines,
                    architecture=bool(
                        ARCH_IFDEF_RE.match(raw_line)
                    ),
                    line_number=line_number,
                    tag=tag,
                    path=path,
                    root_rel=root_rel,
                    all_paths=all_paths,
                )

                rows.append(rendered)

            module_dir = str(
                pathlib.PurePosixPath(path).parent
            )

            values = {
                "tag": html.escape(tag),
                "path": html.escape(path),
                "root_rel": root_rel,
                "version_options": version_options,
                "pills_html": "".join(pills),
                "code_html": "\n".join(rows),
                "module_dir": html.escape(module_dir),
                "root_json": safe_json(root_rel),
                "tag_json": safe_json(tag),
                "path_json": safe_json(path),
            }

            page = render_template(values).encode("utf-8")

            if not write_limited(
                output_file,
                page,
                state,
            ):
                print("Reached configured site-size limit.")
                break

            rendered_count += 1
            current_files[path] = source

        if rendered_count != len(files):
            print(
                f"Partial milestone {tag}: "
                f"{rendered_count}/{len(files)} pages."
            )

        generated_versions.append({
            "tag": tag,
            "era": version["era"],
            "notes": version["notes"],
            "repo_label": version["repo_label"],
            "files": rendered_count,
            "start_files": version["start_files"],
        })

        prev_files = files
        prev_family = family

        print(
            f"Generated {tag}: {rendered_count} pages"
        )

        if rendered_count != len(files):
            break

    # ----------------------------------------------
    # Main landing page
    # ----------------------------------------------

    rows = []

    for item in generated_versions:
        tag = html.escape(item["tag"])
        era = html.escape(item["era"])
        repo = html.escape(item["repo_label"])

        rows.append(
            "<tr>"
            f'<td><a href="{tag}/index.html">{tag}</a></td>'
            f"<td>{era}</td>"
            f"<td>{repo}</td>"
            f"<td>{item['files']}</td>"
            "</tr>"
        )

    front_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Baidu Vision OCR Offload Explorer</title>
<style>
body {{
    background: #0d1117;
    color: #c9d1d9;
    font-family: monospace;
    padding: 24px;
}}
a {{ color: #58a6ff; }}
table {{
    width: 100%;
    border-collapse: collapse;
}}
td, th {{
    padding: 10px;
    border-bottom: 1px solid #30363d;
    text-align: left;
}}
</style>
</head>
<body>
<h1>GPT / CUDA / Baidu Vision OCR Explorer</h1>
<p>Cross-linked source-code milestone explorer.</p>
<p>Generated milestones: {len(generated_versions)}</p>
<table>
<thead>
<tr>
<th>Milestone</th>
<th>Architecture</th>
<th>Repository</th>
<th>Files</th>
</tr>
</thead>
<tbody>
{"".join(rows)}
</tbody>
</table>
</body>
</html>
"""

    index_path = out_dir / "index.html"

    if not write_limited(
        index_path,
        front_html.encode("utf-8"),
        state,
    ):
        print("Warning: landing page exceeded size cap.")

    print(
        "\nBuild complete."
        f"\nMilestones: {len(generated_versions)}"
        f"\nOutput size: {state['bytes'] / (1024 * 1024):.2f} MB"
        f"\nOutput directory: {out_dir}"
    )


if __name__ == "__main__":
    main()
