import os
import re
import json
import logging
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple

from pdf2image import convert_from_path
from PIL import Image, ImageOps, ImageFilter
import pytesseract
import google.generativeai as genai
from openpyxl import load_workbook
from shutil import copyfile

# -----------------------------
# Configuration & Constants
# -----------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
INPUT_DIR = os.path.join(PROJECT_ROOT, "input")
RESULT_DIR = os.path.join(PROJECT_ROOT, "result")
SAMPLE_XLSX = os.path.join(PROJECT_ROOT, "sample", "Sample.xlsx")
PROMPT_TEMPLATE_PATH = os.path.join(PROJECT_ROOT, "prompt_template.txt")

# External tools configuration (optional)
POPPLER_PATH = os.getenv("POPPLER_PATH")  # e.g., C:\\poppler-24.02.0\\Library\\bin
TESSERACT_CMD = os.getenv("TESSERACT_CMD")  # e.g., C:\\Program Files\\Tesseract-OCR\\tesseract.exe

# Gemini model config
GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY")
# Use only a single model (default to gemini-2.5-pro) and retries
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-pro")
GEMINI_TIMEOUT = int(os.getenv("GEMINI_TIMEOUT", "120"))
GEMINI_CONCURRENCY = int(os.getenv("GEMINI_CONCURRENCY", "24"))  # parallel requests; adjust per quota
GEMINI_MAX_RETRIES = int(os.getenv("GEMINI_MAX_RETRIES", "2"))

# OCR config
OCR_DPI = int(os.getenv("OCR_DPI", "300"))
OCR_CONCURRENCY = int(os.getenv("OCR_CONCURRENCY", "8"))

# Test config: limit number of pages processed (0 = no limit)
TEST_PAGE_LIMIT = int(os.getenv("TEST_PAGE_LIMIT", "0"))

# Excel column order per requirements
QUESTION_SHEET = "Question"
EXCEL_COLUMNS = [
    "S No.",
    "CATEGORY CODE",
    "CHAPTER CODE",
    "QUESTION TYPE CODE",
    "QUESTION",
    "QUESTION IMG",
    "FIRST OPTION",
    "FIRST OPTION IMG",
    "SECOND OPTION",
    "SECOND OPTION IMG",
    "THIRD OPTION",
    "THIRD OPTION IMG",
    "FORTH OPTION",
    "FORTH OPTION IMG",
    "ANSWER",
    "ANSWER IMAGE",
    "STATUS",
    "QUESTION HEADER",
    "Activity type",
]

# Hindi/English keywords for filtering Activity sections
ACTIVITY_KEYWORDS = [
    "activity",  # english
    "गतिविधि",  # hindi singular
    "गतिविधियाँ",  # hindi plural
]


@dataclass
class PageResult:
    page_index: int
    rows: List[Dict[str, Any]]
    error: Optional[str] = None
    debug_text: Optional[str] = None


# -----------------------------
# Key normalization for model output -> Excel columns
# -----------------------------
CANONICAL_COLUMNS = set(EXCEL_COLUMNS)

def _norm_key(k: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(k).lower())

KEY_ALIASES = {
    "sno": "S No.", "snumber": "S No.", "serialno": "S No.",
    "categorycode": "CATEGORY CODE",
    "chaptercode": "CHAPTER CODE",
    "questiontypecode": "QUESTION TYPE CODE",
    "question": "QUESTION",
    "questionimg": "QUESTION IMG", "questionimage": "QUESTION IMG", "questionimageurl": "QUESTION IMG",
    "firstoption": "FIRST OPTION",
    "firstoptionimg": "FIRST OPTION IMG", "firstoptionimage": "FIRST OPTION IMG",
    "secondoption": "SECOND OPTION",
    "secondoptionimg": "SECOND OPTION IMG", "secondoptionimage": "SECOND OPTION IMG",
    "thirdoption": "THIRD OPTION",
    "thirdoptionimg": "THIRD OPTION IMG", "thirdoptionimage": "THIRD OPTION IMG",
    "fourthoption": "FORTH OPTION", "forthoption": "FORTH OPTION",
    "fourthoptionimg": "FORTH OPTION IMG", "forthoptionimg": "FORTH OPTION IMG",
    "answer": "ANSWER",
    "answerimg": "ANSWER IMAGE", "answerimage": "ANSWER IMAGE",
    "status": "STATUS",
    "questionheader": "QUESTION HEADER", "header": "QUESTION HEADER", "sectionheader": "QUESTION HEADER",
    "activitytype": "Activity type", "activity_type": "Activity type",
}

def map_item_to_excel_row(item: Dict[str, Any]) -> Dict[str, Any]:
    mapped: Dict[str, Any] = {col: "" for col in EXCEL_COLUMNS}
    for k, v in item.items():
        nk = _norm_key(k)
        target = KEY_ALIASES.get(nk)
        if not target:
            # try direct match on normalized excel columns
            for col in EXCEL_COLUMNS:
                if _norm_key(col) == nk:
                    target = col
                    break
        if target:
            mapped[target] = v
    # Ensure types/defaults
    if isinstance(mapped.get("STATUS"), str) and mapped["STATUS"].isdigit():
        mapped["STATUS"] = int(mapped["STATUS"])  # type: ignore
    if not isinstance(mapped.get("STATUS"), int):
        mapped["STATUS"] = 0
    return mapped


# -----------------------------
# Utilities
# -----------------------------

def setup_logging() -> str:
    # Ensure result directory exists for log file
    os.makedirs(RESULT_DIR, exist_ok=True)
    log_path = os.path.join(RESULT_DIR, f"run-{__import__('datetime').datetime.now().strftime('%Y%m%d-%H%M%S')}.log")

    # Configure root logger with both console and file handlers
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # Clear existing handlers to avoid duplicates if reconfigured
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    ch.setLevel(logging.INFO)

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(formatter)
    fh.setLevel(logging.INFO)

    logger.addHandler(ch)
    logger.addHandler(fh)

    return log_path


def ensure_dirs() -> None:
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)


def load_prompt_template() -> str:
    with open(PROMPT_TEMPLATE_PATH, "r", encoding="utf-8") as f:
        return f.read()


def preprocess_image_for_ocr(img: Image.Image) -> Image.Image:
    # Convert to grayscale, apply slight sharpening to help OCR
    gray = ImageOps.grayscale(img)
    # Slight unsharp mask to enhance text edges
    gray = gray.filter(ImageFilter.UnsharpMask(radius=1, percent=150, threshold=3))
    return gray


def ocr_image(img: Image.Image) -> str:
    if TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
    processed = preprocess_image_for_ocr(img)
    # Hindi OCR with possible English artifacts
    text = pytesseract.image_to_string(processed, lang="hin+eng", config="--psm 6")
    return text.strip()


def pdf_pages_to_ocr_texts(pdf_path: str, dpi: Optional[int] = None) -> List[Tuple[int, str]]:
    dpi = dpi or OCR_DPI

    # Build conversion kwargs to limit pages early when testing
    conv_kwargs = {"dpi": dpi}
    if POPPLER_PATH:
        conv_kwargs["poppler_path"] = POPPLER_PATH
    if TEST_PAGE_LIMIT and TEST_PAGE_LIMIT > 0:
        conv_kwargs["first_page"] = 1
        conv_kwargs["last_page"] = TEST_PAGE_LIMIT
        logging.info(f"TEST_PAGE_LIMIT active: converting first {TEST_PAGE_LIMIT} page(s)")

    pages = convert_from_path(pdf_path, **conv_kwargs)

    # OCR pages concurrently to speed up
    from concurrent.futures import ThreadPoolExecutor

    def _ocr(idx_img):
        idx, img = idx_img
        logging.info(f"OCR: Processing page {idx}/{len(pages)} for {os.path.basename(pdf_path)}")
        return idx, ocr_image(img)

    ocr_results: List[Tuple[int, str]] = []
    with ThreadPoolExecutor(max_workers=OCR_CONCURRENCY) as ex:
        for idx, text in ex.map(_ocr, list(enumerate(pages, start=1))):
            ocr_results.append((idx, text))

    ocr_results.sort(key=lambda t: t[0])
    return ocr_results


def extract_json_block(text: str) -> Optional[str]:
    # Try fenced code block first
    fenced = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced[0].strip()

    # Try to capture largest JSON array block
    # Balance parentheses roughly by greedy match and then JSON-parse check
    candidates = re.findall(r"\[.*?\]", text, flags=re.DOTALL)
    candidates.sort(key=len, reverse=True)
    for cand in candidates:
        s = cand.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                _ = json.loads(s)
                return s
            except Exception:
                continue

    # Plain response might be just JSON
    t = text.strip()
    if t.startswith("[") and t.endswith("]"):
        try:
            _ = json.loads(t)
            return t
        except Exception:
            pass

    return None


def _detect_header_and_type(ocr_text: str) -> Tuple[str, Optional[int]]:
    # Map common instruction headers to type codes
    header_types = [
        ("रिक्त स्थान", 5024),
        ("रिक्तस्थान", 5024),
        ("रिक्त स्थान भरिए", 5024),
        ("सही मिलान", 9185),
        ("विलोम शब्द", 6428),
        ("बहुविकल्प", 2689),
        ("बहुविकल्पी", 2689),
        ("वाक्य", 9371),
        ("बताइए", 9387),
        ("उत्तर दीजिए", 9387),
        ("प्रश्न", 9387),
        ("True and False", 6428),
        ("सही/गलत", 6428),
        ("सही गलत", 6428),
    ]
    lines = [ln.strip() for ln in ocr_text.splitlines() if ln.strip()]
    for ln in lines[:20]:
        low = ln.lower()
        for key, code in header_types:
            if key.replace(" ", "").lower() in low.replace(" ", ""):
                # Normalize header string
                hdr = re.sub(r"\s+", " ", ln).strip("-– .:")
                return hdr + ("-" if not hdr.endswith("-") else ""), code
    return "", None


def _split_items(ocr_text: str) -> List[str]:
    lines = [ln.rstrip() for ln in ocr_text.splitlines()]
    items: List[str] = []
    buf: List[str] = []
    started = False
    bullet_re = re.compile(r"^\s*(?:[0-9०-९]+[\.)]|[\(\[]?[कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह][\)\]]|[-•·])\s+")
    for ln in lines:
        if not started:
            if bullet_re.search(ln):
                started = True
                buf = [ln]
        else:
            if bullet_re.search(ln):
                # flush previous
                text = " ".join(s.strip() for s in buf).strip()
                if text:
                    items.append(text)
                buf = [ln]
            else:
                # continuation of previous item
                if ln.strip():
                    buf.append(ln)
    if buf:
        text = " ".join(s.strip() for s in buf).strip()
        if text:
            items.append(text)
    return items


def heuristic_extract_rows(ocr_text: str) -> List[Dict[str, Any]]:
    header, tcode = _detect_header_and_type(ocr_text)
    items = _split_items(ocr_text)
    rows: List[Dict[str, Any]] = []
    if not items:
        return rows
    if not header:
        header = "प्रश्न-"
    for i, it in enumerate(items, start=1):
        row = {col: "" for col in EXCEL_COLUMNS}
        row["S No."] = i
        row["QUESTION"] = re.sub(r"\s+", " ", it).strip()
        row["QUESTION HEADER"] = header
        # Detect FIB
        if re.search(r"_{3,}", row["QUESTION"]) or "____" in row["QUESTION"]:
            row["QUESTION TYPE CODE"] = 5024
            for k in ("FIRST OPTION","SECOND OPTION","THIRD OPTION","FORTH OPTION"):
                row[k] = ""
            if "रिक्त" not in header:
                row["QUESTION HEADER"] = "रिक्त स्थान भरिए-"
        elif tcode:
            row["QUESTION TYPE CODE"] = tcode
        rows.append(row)
    return rows


def call_gemini_for_page(ocr_text: str, prompt_template: str) -> PageResult:
    if not GEMINI_API_KEY:
        return PageResult(page_index=-1, rows=[], error="GOOGLE_API_KEY not set in environment")

    genai.configure(api_key=GEMINI_API_KEY)

    # Pre-detect chapter from OCR to bias the model and for fallback propagation
    ch = detect_chapter_heading(ocr_text)
    if ch:
        ch_code_hint = format_chapter_code(ch[0], ch[1])
        prompt_with_chapter = prompt_template.replace("<<<PAGE TEXT>>>", f"[CHAPTER HINT: {ch_code_hint}]\n\n" + ocr_text)
    else:
        prompt_with_chapter = prompt_template.replace("<<<PAGE TEXT>>>", ocr_text)

    system_prompt = prompt_with_chapter

    # Stronger instruction for JSON-only output
    user_prompt = (
        "Return ONLY valid JSON array per the schema. "
        "No prose. No comments. No markdown fences."
    )

    last_error: Optional[str] = None
    last_raw: Optional[str] = None

    model_name = GEMINI_MODEL
    for attempt in range(1, GEMINI_MAX_RETRIES + 2):  # initial try + retries
        try:
            model = genai.GenerativeModel(
                model_name=model_name,
                system_instruction=system_prompt,
            )

            response = model.generate_content(
                [user_prompt],
                generation_config={
                    "response_mime_type": "application/json",
                    "temperature": 0.1,
                    "top_p": 0.9,
                },
                request_options={"timeout": GEMINI_TIMEOUT},
            )
            raw_text = getattr(response, "text", None) or ""
            # Remove BOM/zero-width chars that can break JSON parsing
            raw_text = raw_text.replace("\ufeff", "").replace("\u200b", "").replace("\u200c", "").replace("\u200d", "")
            last_raw = raw_text
            json_str = extract_json_block(raw_text) or raw_text.strip()
            data = json.loads(json_str)
            if not isinstance(data, list):
                last_error = "Model JSON is not an array"
                continue

            rows: List[Dict[str, Any]] = []
            for item in data:
                if isinstance(item, dict):
                    mapped = map_item_to_excel_row(item)

                    # Force chapter code if detected from OCR and model omitted it
                    if ch and not str(mapped.get("CHAPTER CODE", "")).strip():
                        mapped["CHAPTER CODE"] = ch_code_hint

                    # FIB heuristic: if underscores or long blanks present, set type 5024 and ensure options are empty
                    q = str(mapped.get("QUESTION", ""))
                    if ("____" in q or "______" in q or re.search(r"_{3,}", q)):
                        mapped["QUESTION TYPE CODE"] = 5024
                        for opt in ("FIRST OPTION","SECOND OPTION","THIRD OPTION","FORTH OPTION"):
                            if opt in mapped and mapped[opt] is None:
                                mapped[opt] = ""

                    # Keep only if QUESTION or any option present (non-empty)
                    if any(str(mapped.get(k, "")).strip() for k in ["QUESTION","FIRST OPTION","SECOND OPTION","THIRD OPTION","FORTH OPTION"]):
                        rows.append(mapped)
            if rows:
                logging.info(f"Model {model_name} succeeded with {len(rows)} rows")
                return PageResult(page_index=-1, rows=rows, error=None, debug_text=last_raw)
            else:
                last_error = "Model returned empty/invalid rows"
        except Exception as e:
            last_error = f"{model_name}: Gemini parse error: {e}"

    # Fallback: heuristic extraction from OCR if model failed or returned empty
    h_rows = heuristic_extract_rows(ocr_text)
    if h_rows:
        logging.warning("FALLBACK heuristic extractor produced %d rows", len(h_rows))
        return PageResult(page_index=-1, rows=h_rows, error=None, debug_text=(last_raw or ""))

    return PageResult(page_index=-1, rows=[], error=last_error or "All attempts failed", debug_text=last_raw)


def is_activity_section(header_text: str) -> bool:
    if not header_text:
        return False
    ht = header_text.strip().lower()
    for kw in ACTIVITY_KEYWORDS:
        if kw.lower() in ht:
            return True
    return False

# -----------------------------
# Chapter detection from OCR text
# -----------------------------
HINDI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

def normalize_hindi_digits(s: str) -> str:
    return s.translate(HINDI_DIGITS)

def detect_chapter_heading(ocr_text: str) -> Optional[Tuple[int, str]]:
    # Prefer explicit 'अध्याय <num> - <name>' if present anywhere
    patterns = [
        r"अध्याय\s*([0-9०-९]+)\s*[–\-]\s*([^\n]+)",
        r"अध्याय\s*([0-9०-९]+)\b\s*([^\n]*)",
        r"अध्याय\s*([0-9०-९]+)\b",
    ]
    for pat in patterns:
        m = re.search(pat, ocr_text)
        if m:
            num_raw = normalize_hindi_digits(m.group(1))
            try:
                num = int(re.findall(r"\d+", num_raw)[0])
            except Exception:
                continue
            name = ""
            if len(m.groups()) >= 2:
                name = (m.group(2) or "").strip()
            name = re.sub(r"\s+", " ", name).strip("-– .")
            return num, name
    return None

# Heuristic: detect a plausible title in the first lines when explicit chapter is missing
TITLE_BLOCKLIST = [
    "let’s practise", "let's practise", "मौखिक", "लिखित", "सोच-समझकर", "रिक्त स्थान", "सही मिलान",
    "प्रश्न", "उत्तर", "activity", "क्रियाकलाप", "विलोम शब्द", "लिखिए", "बताइए", "निम्नलिखित",
]

# Imperative/instruction keywords to avoid as titles
TITLE_VERB_BLOCK = [
    "सुनाइए", "लिखिए", "बताइए", "भरिए", "कीजिए", "करिए", "करो", "बनाइए", "मिलाइए", "पूरी कीजिए",
]

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
DEVANAGARI_DIGITS_RE = re.compile(r"[\u0966-\u096F]")


def is_clean_title_line(ln: str) -> bool:
    low = ln.lower()
    if any(b in low for b in TITLE_BLOCKLIST):
        return False
    if any(v in ln for v in TITLE_VERB_BLOCK):
        return False
    # Lines starting with list markers (roman or digits)
    if re.match(r"^[IVXivx]+[\.,)]\s", ln):
        return False
    if re.match(r"^[0-9०-९]+[\.,)]\s", ln):
        return False
    # question-like or bullet options
    if "?" in ln or re.search(r"[\(\)]+\s*[कखगघङछज]\)?", ln):
        return False
    # Avoid full sentences with danda at end
    if ln.strip().endswith("।"):
        return False
    dev = len(DEVANAGARI_RE.findall(ln))
    if dev == 0:
        return False
    dev_digits = len(DEVANAGARI_DIGITS_RE.findall(ln))
    dev_letters = dev - dev_digits
    latin = len(re.findall(r"[A-Za-z]", ln))
    punct = len(re.findall(r"[\-–_~%^*|\\/=`'\"]", ln))
    # Require enough Devanagari letters and dominance over latin/punct noise
    if dev_letters < 3:
        return False
    total = max(1, len(ln))
    if dev_letters / total < 0.3:
        return False
    if latin > dev_letters:
        return False
    if punct > dev_letters * 2:
        return False
    return True


def polish_title(name: str) -> str:
    if not name:
        return name
    # Trim leading/trailing non-devanagari noise (keep spaces and dashes). Place dash at end of class to avoid range.
    name = re.sub(r"^[^\u0900-\u097F\s–-]+", "", name)
    name = re.sub(r"[^\u0900-\u097F\s–-]+$", "", name)
    # Common OCR corrections
    repl = [
        (r"\bसरज\b", "सूरज"),
        (r"\bसुरज\b", "सूरज"),
        (r"\bसरूज\b", "सूरज"),
    ]
    for pat, rep in repl:
        name = re.sub(pat, rep, name)
    # Canonical known titles if substrings match
    if "मेरा परिचय" in name:
        return "मेरा परिचय"
    if "ऐसे" in name and "सूरज" in name and "आता" in name:
        return "ऐसे सूरज आता है"
    # Collapse spaces
    name = re.sub(r"\s+", " ", name).strip(" -–")
    return name


def detect_title_candidate(ocr_text: str) -> Optional[str]:
    lines = [ln.strip() for ln in (ocr_text or '').splitlines() if ln.strip()]
    top = lines[:10]
    # Prefer the first clean Devanagari line
    for ln in top:
        if is_clean_title_line(ln):
            cand = re.sub(r"\s+", " ", ln)
            return polish_title(cand.strip("-– .|"))
    # Fallback: look for known titles within top lines
    for ln in top:
        if "मेरा परिचय" in ln:
            return "मेरा परिचय"
        if ("ऐसे" in ln and ("सूरज" in ln or re.search(r"सर[ूु]ज", ln)) and ("आता" in ln or "आता है" in ln)):
            return "ऐसे सूरज आता है"
    return None

def format_chapter_code(num: int, name: str) -> str:
    return f"Ch-{num} - {name}" if name else f"Ch-{num}"


def is_placeholder_chapter(s: Optional[str]) -> bool:
    if not s:
        return True
    t = str(s).strip().lower()
    return t in {"ch-unknown", "unknown", "n/a", "na", "none"}


CH_RE = re.compile(r"^\s*Ch-\s*(\d+)\s*(?:-\s*)?(.*)$", re.IGNORECASE)

def parse_chapter_code(code: str) -> Tuple[Optional[int], str]:
    if not code:
        return None, ""
    m = CH_RE.match(code.strip())
    if not m:
        return None, code.strip()
    try:
        num = int(m.group(1))
    except Exception:
        num = None
    name = (m.group(2) or "").strip()
    return num, name


def build_chapter_map(ocr_pages: List[Tuple[int, str]]) -> Dict[int, Tuple[int, str]]:
    mapping: Dict[int, Tuple[int, str]] = {}
    last_num: Optional[int] = None
    last_name: str = ""

    for page_index, (page_num, text) in enumerate(ocr_pages, start=1):
        det = detect_chapter_heading(text or "")
        if det:
            num, name = det
        else:
            # Try to infer a title from top lines if missing
            name = detect_title_candidate(text or "") or last_name
            # If chapter number not found, infer sequentially
            num = last_num + 1 if last_num is not None and page_index > 1 and name and name != last_name else (last_num or 1)

        # If this is the first detection and it's implausibly high early, anchor to 1/2
        if last_num is None and num >= 5 and page_num <= 4:
            num = 2
        if last_num is not None and num > last_num + 1:
            num = last_num + 1

        last_num = num
        last_name = name or last_name
        mapping[page_num] = (last_num, last_name)

    return mapping


def normalize_and_merge_rows(all_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    # Remove blatantly empty/invalid questions
    prefiltered: List[Dict[str, Any]] = []
    for r in all_rows:
        q = str(r.get("QUESTION", "")).strip()
        if not q:
            continue
        prefiltered.append(r)

    # Filter out rows that belong to Activity sections by their QUESTION HEADER
    filtered: List[Dict[str, Any]] = []
    for r in prefiltered:
        header = str(r.get("QUESTION HEADER", ""))
        if is_activity_section(header):
            continue
        filtered.append(r)

    # Persist chapter across rows until new chapter appears
    normalized: List[Dict[str, Any]] = []
    current_activity = 0
    prev_header: Optional[str] = None
    last_chapter: Optional[str] = None

    for r in filtered:
        # Chapter propagation: if empty or placeholder, reuse last; if present, update last
        ch = str(r.get("CHAPTER CODE", "")).strip()
        if ch and not is_placeholder_chapter(ch):
            last_chapter = ch
        elif last_chapter:
            r["CHAPTER CODE"] = last_chapter
        else:
            # No known chapter yet → skip until first chapter appears
            continue

        # Ensure fixed fields (do not overwrite if model provided values)
        r.setdefault("CATEGORY CODE", "")
        r.setdefault("QUESTION IMG", "")
        r.setdefault("FIRST OPTION IMG", "")
        r.setdefault("SECOND OPTION IMG", "")
        r.setdefault("THIRD OPTION IMG", "")
        r.setdefault("FORTH OPTION IMG", "")
        r.setdefault("ANSWER", "")
        r.setdefault("ANSWER IMAGE", "")
        r.setdefault("STATUS", 0)

        # Activity recompute
        header = str(r.get("QUESTION HEADER", "")).strip()
        # Standardize FIB header if question contains blanks but header is not an instruction
        q_text = str(r.get("QUESTION", ""))
        if ("____" in q_text or re.search(r"_{3,}", q_text)) and not any(k in header for k in ["रिक्त", "fill", "blank"]):
            header = "रिक्त स्थान भरिए-"
            r["QUESTION TYPE CODE"] = 5024
        if header != prev_header:
            current_activity += 1
            prev_header = header
        r["QUESTION HEADER"] = header
        r["Activity type"] = current_activity

        normalized.append(r)

    # Re-sequence S No.
    for i, r in enumerate(normalized, start=1):
        r["S No."] = i

    return normalized


def ensure_question_sheet_headers(ws) -> None:
    # Trust template, but if empty, write headers
    if ws.max_row == 1:
        headers = [cell.value for cell in ws[1]]
        if not any(headers):
            ws.append(EXCEL_COLUMNS)


def write_rows_to_excel(template_path: str, out_path: str, rows: List[Dict[str, Any]]) -> None:
    # Copy template file first to ensure we never modify the original
    copyfile(template_path, out_path)

    wb = load_workbook(out_path)
    if QUESTION_SHEET not in wb.sheetnames:
        ws = wb.create_sheet(QUESTION_SHEET)
        ws.append(EXCEL_COLUMNS)
    else:
        ws = wb[QUESTION_SHEET]
        ensure_question_sheet_headers(ws)
        # Clear existing data rows (keep header at row 1)
        if ws.max_row > 1:
            ws.delete_rows(2, ws.max_row - 1)

    # Build each row in the exact column order
    wrote = 0
    for r in rows:
        row_values = [r.get(col, "") for col in EXCEL_COLUMNS]
        ws.append(row_values)
        wrote += 1

    wb.save(out_path)
    logging.info(f"Excel write complete: {out_path}, rows written: {wrote}")


# -----------------------------
# Main workflow
# -----------------------------

def process_pdf(pdf_path: str, prompt_template: str) -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
    out_xlsx = os.path.join(RESULT_DIR, f"{pdf_name}_result.xlsx")

    logging.info(f"Processing PDF: {os.path.basename(pdf_path)}")
    ocr_pages = pdf_pages_to_ocr_texts(pdf_path, dpi=300)

    # Build chapter map per page from OCR to correct misreads
    chapter_map = build_chapter_map(ocr_pages)

    # Parallel Gemini calls
    results: Dict[int, PageResult] = {}
    with ThreadPoolExecutor(max_workers=GEMINI_CONCURRENCY) as executor:
        futures = {}
        for page_num, ocr_text in ocr_pages:
            logging.info(f"Gemini enqueue: page {page_num}")
            fut = executor.submit(call_gemini_for_page, ocr_text, prompt_template)
            futures[fut] = page_num

        for fut in as_completed(futures):
            page_num = futures[fut]
            try:
                res = fut.result()
                # Enforce chapter from map on this page's rows
                num_name = chapter_map.get(page_num)
                if num_name:
                    num, name = num_name
                    polished = polish_title(name)
                    ch_code = format_chapter_code(num, polished)
                    for row in res.rows:
                        row["CHAPTER CODE"] = ch_code
                results[page_num] = res
                if res.error:
                    logging.error(f"Gemini page {page_num}: {res.error}")
                    # Only save debug raw if there is non-empty text
                    if res.debug_text and res.debug_text.strip():
                        debug_path = os.path.join(RESULT_DIR, f"{pdf_name}_page{page_num:03d}_raw.txt")
                        with open(debug_path, "w", encoding="utf-8") as df:
                            df.write(res.debug_text)
                        logging.info(f"Saved debug raw: {debug_path}")
                else:
                    logging.info(f"Gemini page {page_num}: {len(res.rows)} rows")
            except Exception as e:
                logging.exception(f"Gemini page {page_num} failed: {e}")

    all_rows: List[Dict[str, Any]] = []
    for page_num in sorted(results.keys()):
        res = results[page_num]
        if not res.error:
            all_rows.extend(res.rows)

    if not all_rows:
        logging.warning(f"No rows parsed for {os.path.basename(pdf_path)}. Skipping Excel write.")
        return

    merged_rows = normalize_and_merge_rows(all_rows)

    write_rows_to_excel(SAMPLE_XLSX, out_xlsx, merged_rows)
    logging.info(f"Saved result: {out_xlsx}")


def main() -> None:
    log_path = setup_logging()
    ensure_dirs()

    logging.info(f"Log file: {log_path}")

    if not os.path.isfile(SAMPLE_XLSX):
        logging.error(f"Template not found at {SAMPLE_XLSX}")
        return

    if not os.path.isfile(PROMPT_TEMPLATE_PATH):
        logging.error(f"Prompt template not found at {PROMPT_TEMPLATE_PATH}")
        return

    prompt_template = load_prompt_template()

    pdf_files = [
        os.path.join(INPUT_DIR, f)
        for f in os.listdir(INPUT_DIR)
        if f.lower().endswith(".pdf")
    ]

    if not pdf_files:
        logging.info(f"No PDF files found in {INPUT_DIR}. Place PDFs and run again.")
        return

    for pdf_path in pdf_files:
        try:
            process_pdf(pdf_path, prompt_template)
        except Exception as e:
            logging.exception(f"Failed to process {os.path.basename(pdf_path)}: {e}")


if __name__ == "__main__":
    main()