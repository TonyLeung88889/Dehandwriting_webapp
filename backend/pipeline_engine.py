"""
Reusable Vision-to-Code Dehandwriting Engine (v9_fixed) for FastAPI Web App.
Features:
- Lazy-loaded, thread-safe cached DocLayout-YOLO + optional ResNet34-UNet (MPS / CUDA / CPU).
- Exact aspect-ratio-preserving 300-DPI diagram cropping (never squished vertically!).
- Adaptive line-art vs grayscale-photograph enhancement + yellow-paper-safe red/blue pen cleanup.
- Parallel DeepSeek-V4.1-Flash bilingual (Traditional Chinese / English) HTML reconstruction.
- Optional Pass 2 Side-by-Side Visual QA Critic with per-page progress callbacks.
- Instant HTML -> Vector PDF re-rendering for live in-browser editing.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import html as html_lib
import io
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image
import pymupdf

try:
    import google.auth
    import google.auth.transport.requests
    from openai import OpenAI
except ImportError:
    google = None
    OpenAI = None

try:
    import weasyprint
except ImportError:
    weasyprint = None

try:
    import torch
    import segmentation_models_pytorch as smp
    from huggingface_hub import hf_hub_download
    from doclayout_yolo import YOLOv10
except ImportError:
    torch = None
    smp = None
    hf_hub_download = None
    YOLOv10 = None


ProgressCallback = Callable[[str, int, int, str], None]


# ---------------------------------------------------------------------------
# 1. Singleton Model Cache (fast subsequent uploads)
# ---------------------------------------------------------------------------

class ModelRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.yolo_model: Any = None
        self.yolo_device: str = "cpu"
        self.unet_model: Any = None
        self.unet_device: Any = None
        self.unet_path: str = ""

    def detect_device_name(self) -> str:
        if torch is None:
            return "cpu (no torch)"
        if torch.cuda.is_available():
            return f"cuda ({torch.cuda.get_device_name(0)})"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps (Apple Silicon)"
        return "cpu"

    def get_yolo(self) -> tuple[Any, str]:
        with self._lock:
            if self.yolo_model is not None:
                return self.yolo_model, self.yolo_device
            if YOLOv10 is None or hf_hub_download is None:
                raise ImportError("Please install: pip install doclayout-yolo huggingface_hub")
            weights = hf_hub_download(
                repo_id="juliozhao/DocLayout-YOLO-DocStructBench",
                filename="doclayout_yolo_docstructbench_imgsz1024.pt",
            )
            self.yolo_device = "cuda:0" if (torch is not None and torch.cuda.is_available()) else "cpu"
            self.yolo_model = YOLOv10(weights)
            return self.yolo_model, self.yolo_device

    def get_unet(self, checkpoint_path: Path | None) -> tuple[Any, Any]:
        if checkpoint_path is None or not checkpoint_path.exists() or torch is None or smp is None:
            return None, None
        with self._lock:
            ckpt_str = str(checkpoint_path.resolve())
            if self.unet_model is not None and self.unet_path == ckpt_str:
                return self.unet_model, self.unet_device
            dev = torch.device(
                "cuda"
                if torch.cuda.is_available()
                else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
            )
            model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1).to(dev)
            state = torch.load(checkpoint_path, map_location=dev)
            model.load_state_dict(state)
            model.eval()
            self.unet_model = model
            self.unet_device = dev
            self.unet_path = ckpt_str
            return self.unet_model, self.unet_device


MODELS = ModelRegistry()


# ---------------------------------------------------------------------------
# 2. UNet Diagram Cleaner + DocLayout-YOLO + Adaptive Image Enhancement
# ---------------------------------------------------------------------------

def clean_page_with_unet(model: Any, img_rgb: np.ndarray, device: Any, thresh: float = 0.32) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    use_amp = device.type == "cuda"

    def run_patch(patch_rgb: np.ndarray, size: int) -> np.ndarray:
        resized = cv2.resize(patch_rgb, (size, size), interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            if use_amp:
                with torch.amp.autocast("cuda"):
                    prob = torch.sigmoid(model(t))[0, 0].float().cpu().numpy()
            else:
                prob = torch.sigmoid(model(t))[0, 0].float().cpu().numpy()
        return cv2.resize(prob, (patch_rgb.shape[1], patch_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

    prob_global = run_patch(img_rgb, 1024)
    prob_local = np.zeros((h, w), dtype=np.float32)
    weight_map = np.zeros((h, w), dtype=np.float32)
    pad = 128
    mh, mw = h // 2, w // 2
    for x1, y1, x2, y2 in [
        (0, 0, mw + pad, mh + pad),
        (mw - pad, 0, w, mh + pad),
        (0, mh - pad, mw + pad, h),
        (mw - pad, mh - pad, w, h),
    ]:
        p = run_patch(img_rgb[y1:y2, x1:x2], 768)
        prob_local[y1:y2, x1:x2] += p
        weight_map[y1:y2, x1:x2] += 1.0
    prob_local /= np.maximum(weight_map, 1.0)
    prob = 0.45 * prob_global + 0.55 * prob_local

    mask_bin = (prob > thresh).astype(np.uint8) * 255
    mask_dil = cv2.dilate(mask_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    cleaned_bgr = cv2.inpaint(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), mask_dil, inpaintRadius=4, flags=cv2.INPAINT_TELEA)
    return cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB)


def snap_box_to_connected_ink(img_rgb: np.ndarray, box_xyxy: list[int], max_expand_px: int = 24) -> list[int]:
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = [max(0, int(v)) for v in box_xyxy]
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 20 or y2 - y1 < 20:
        return [int(x1), int(y1), int(x2), int(y2)]

    sx1, sy1 = max(0, x1 - max_expand_px), max(0, y1 - max_expand_px)
    sx2, sy2 = min(w, x2 + max_expand_px), min(h, y2 + max_expand_px)
    roi = img_rgb[sy1:sy2, sx1:sx2]
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    paper_lvl = float(np.percentile(gray, 85))
    dark = (gray < max(80.0, paper_lvl - 45.0)).astype(np.uint8)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    ix1, iy1, ix2, iy2 = x1 - sx1, y1 - sy1, x2 - sx1, y2 - sy1
    nx1, ny1, nx2, ny2 = ix1, iy1, ix2, iy2

    for lbl in range(1, num_labels):
        cx, cy, cw, ch, area = stats[lbl]
        if area < 8:
            continue
        cx2, cy2 = cx + cw, cy + ch
        if cx < ix2 and cx2 > ix1 and cy < iy2 and cy2 > iy1:
            if cw <= (ix2 - ix1) + max_expand_px * 2 and ch <= (iy2 - iy1) + max_expand_px * 2:
                nx1 = min(nx1, cx)
                ny1 = min(ny1, cy)
                nx2 = max(nx2, cx2)
                ny2 = max(ny2, cy2)

    pad = 4
    return [
        int(max(0, sx1 + nx1 - pad)),
        int(max(0, sy1 + ny1 - pad)),
        int(min(w, sx1 + nx2 + pad)),
        int(min(h, sy1 + ny2 + pad)),
    ]


def deduplicate_nested_boxes(raw_figs: list[tuple[float, list[int]]]) -> list[tuple[float, list[int]]]:
    if len(raw_figs) <= 1:
        return raw_figs

    def area_of(b: list[int]) -> float:
        return float(max(0, b[2] - b[0]) * max(0, b[3] - b[1]))

    def inter_area(a: list[int], b: list[int]) -> float:
        return float(max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])))

    ordered = sorted(raw_figs, key=lambda x: area_of(x[1]), reverse=True)
    kept: list[tuple[float, list[int]]] = []
    for conf, box in ordered:
        b_area = max(1.0, area_of(box))
        if any(inter_area(box, kbox) / b_area >= 0.60 for _, kbox in kept):
            continue
        kept.append((conf, box))
    return kept


def detect_figure_candidates(yolo_model: Any, device: str, img_rgb: np.ndarray, conf_thresh: float = 0.20) -> list[dict[str, Any]]:
    h, w = img_rgb.shape[:2]
    det_res = yolo_model.predict(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), imgsz=1024, conf=conf_thresh, device=device, verbose=False)
    if not det_res:
        return []
    r0 = det_res[0]
    names = r0.names
    raw_figs: list[tuple[float, list[int]]] = []
    for box in r0.boxes:
        cls_name = str(names.get(int(box.cls[0].item()), "")).lower()
        if cls_name not in {"figure", "picture", "image"}:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if cy > h * 0.86 and cx > w * 0.50:
            continue
        if (x2 - x1) < int(w * 0.04) or (y2 - y1) < int(h * 0.03):
            continue
        raw_figs.append((float(box.conf[0].item()), snap_box_to_connected_ink(img_rgb, [x1, y1, x2, y2], 24)))
    deduped = deduplicate_nested_boxes(raw_figs)
    deduped.sort(key=lambda item: (item[1][1] // max(1, h // 20), item[1][0]))
    return [{"id": f"F{i}", "xyxy": xyxy, "conf": round(conf, 3)} for i, (conf, xyxy) in enumerate(deduped, 1)]


def remove_colored_pen_ink_safe(crop_rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    is_red = ((h_ch <= 12) | (h_ch >= 165)) & (s_ch > 65) & (v_ch < 245)
    is_blue = (h_ch >= 95) & (h_ch <= 138) & (s_ch > 60) & (v_ch < 245)
    color_mask = (is_red | is_blue).astype(np.uint8) * 255
    if int((color_mask > 0).sum()) < 25:
        return crop_rgb
    color_mask = cv2.dilate(color_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    cleaned_bgr = cv2.inpaint(cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR), color_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    return cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB)


def enhance_diagram_adaptive(crop_rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    paper_lvl = float(np.percentile(gray, 90))
    dark_ratio = float((gray < max(90.0, paper_lvl - 60.0)).mean())
    if dark_ratio >= 0.22:
        hi = max(210.0, float(np.percentile(gray, 96)))
        lo = min(20.0, float(np.percentile(gray, 2)))
        norm = np.clip((gray - lo) * (255.0 / max(1.0, hi - lo)), 0, 255).astype(np.uint8)
        return cv2.cvtColor(norm, cv2.COLOR_GRAY2RGB)
    hi = max(180.0, float(np.percentile(gray, 88)))
    norm = np.clip(gray / hi, 0.0, 1.0)
    darkened = np.power(norm, 1.70) * 255.0
    blur = cv2.GaussianBlur(darkened, (0, 0), sigmaX=0.9)
    sharp = np.clip(darkened * 1.30 - blur * 0.30, 0, 255).astype(np.uint8)
    sharp[gray >= hi - 8.0] = 255
    return cv2.cvtColor(sharp, cv2.COLOR_GRAY2RGB)


def trim_outer_whitespace(img_rgb: np.ndarray, pad: int = 6) -> np.ndarray:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    ys, xs = np.where(gray < 235)
    if len(xs) == 0 or len(ys) == 0:
        return img_rgb
    h, w = img_rgb.shape[:2]
    return img_rgb[max(0, int(ys.min()) - pad) : min(h, int(ys.max()) + 1 + pad), max(0, int(xs.min()) - pad) : min(w, int(xs.max()) + 1 + pad)]


def crop_xyxy_to_data_uri(img_rgb: np.ndarray, xyxy: list[int], dpi: int = 300) -> tuple[str, float, float] | None:
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in xyxy]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 20 or y2 - y1 < 20:
        return None
    raw_crop = img_rgb[y1:y2, x1:x2]
    clean_crop = trim_outer_whitespace(enhance_diagram_adaptive(remove_colored_pen_ink_safe(raw_crop)), pad=6)
    raw_w_mm = (clean_crop.shape[1] / float(dpi)) * 25.4
    raw_h_mm = (clean_crop.shape[0] / float(dpi)) * 25.4
    scale_fit = min(1.0, 168.0 / max(1.0, raw_w_mm), 165.0 / max(1.0, raw_h_mm))
    buf = io.BytesIO()
    Image.fromarray(clean_crop).save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}", raw_w_mm * scale_fit, raw_h_mm * scale_fit


# ---------------------------------------------------------------------------
# 3. Vertex AI DeepSeek-V4.1-Flash Client & Prompts
# ---------------------------------------------------------------------------

class VertexDeepSeekClient:
    def __init__(self, project_id: str, location: str = "global") -> None:
        if google is None or OpenAI is None:
            raise ImportError("Please install: pip install openai google-auth")
        self.creds, detected_project = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        self.project_id = project_id or detected_project
        if not self.project_id:
            raise ValueError("GCP Project ID is required (set GCP_PROJECT_ID or pass in UI)")
        self.base_url = (
            f"https://aiplatform.googleapis.com/v1/projects/{self.project_id}/locations/global/endpoints/openapi"
            if location == "global"
            else f"https://{location}-aiplatform.googleapis.com/v1/projects/{self.project_id}/locations/{location}/endpoints/openapi"
        )
        self._refresh()

    def _refresh(self) -> str:
        if not self.creds.valid or self.creds.expired:
            self.creds.refresh(google.auth.transport.requests.Request())
        return self.creds.token

    def get_openai_client(self) -> OpenAI:
        return OpenAI(base_url=self.base_url, api_key=self._refresh())


VISION_TO_CODE_PROMPT = """You are an expert Hong Kong school exam & worksheet typesetter (fluent in Traditional Chinese / 繁體中文 and English).
Convert ANY scanned school worksheet page into a CLEAN, BLANK, PRINT-READY semantic HTML fragment matching the EXACT original layout, wording, and spacing — with ALL student handwriting and teacher grading marks completely removed!

PRE-DETECTED FIGURE BOXES (GREEN BOXES LABELED [F1], [F2], ...):
1. ONLY select `[Fk]` if it contains a GENUINE COMPUTER-PRINTED ILLUSTRATION, PHOTOGRAPH, COVER ARTWORK, OR SCIENTIFIC DIAGRAM.
2. NEVER select `[Fk]` if it is a pure text table, student handwriting, student hand-drawn answer under "Draw...", teacher stamp, or Quark Scanner watermark.
3. Place `<div class="diagram-slot" data-diagram="Fk"></div>` at the exact spot in `page_html` and list `"Fk"` in `"selected_figure_ids"`. NEVER write literal `[F1]`/`[F2]` text into the HTML!

STRICT CONTENT & CLEANUP RULES:
1. REMOVE ALL HANDWRITING & GRADING MARKS: student names, class/numbers, dates, handwritten answers, handwritten scores, red ticks/crosses/stamps, circles around options, and Quark Scanner watermarks/QR codes.
2. 100% VERBATIM TRADITIONAL CHINESE / ENGLISH FIDELITY: keep Traditional Chinese verbatim (NEVER convert to Simplified), keep all printed tables/numbers/distractor formulas verbatim, use `<span class="blank-line"></span>` for blanks, `<div class="q-block">` for generous question spacing, `<div class="mc-options">` (NEVER `<ol>`) for A/B/C/D options, `&times;` for ×, `&#10003;` for ✓, proper `<sub>`/`<sup>`, and fit neatly on ONE A4 page.

Return VALID JSON ONLY:
{"page_html": "<div class=\"exam-page\">...</div>", "selected_figure_ids": ["F1"], "fallback_diagrams": [], "ignored_handwriting_summary": "..."}
"""


VISUAL_CRITIC_PROMPT = """You are a STRICT Bilingual (Traditional Chinese & English) Exam Paper Visual QA Auditor.
Compare LEFT (Original scanned worksheet WITH student handwriting) vs RIGHT (Reconstructed blank digital worksheet).
- NEVER restore student names, dates, handwritten answers, scores, circled options, red ticks/stamps, or student hand-drawn answers.
- CATCH & FIX: missing/shifted table columns or printed numbers, altered printed wording, accidentally kept handwriting, or broken layout/overflow.
If RIGHT is accurate and clean, return `{"passed": true, "issues": [], "fixed_page_html": "", "selected_figure_ids": [...]}`.
Otherwise return `{"passed": false, "issues": [...], "fixed_page_html": "<div class=\"exam-page\">...</div>", "selected_figure_ids": [...]}`.
Return VALID JSON ONLY.
"""


def draw_som_and_ruler(img_rgb: np.ndarray, fig_candidates: list[dict[str, Any]], max_side: int = 1600) -> str:
    h0, w0 = img_rgb.shape[:2]
    scale = min(1.0, float(max_side) / max(h0, w0))
    img_s = cv2.resize(img_rgb, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else img_rgb.copy()
    h, w = img_s.shape[:2]
    overlay = img_s.copy()
    for step in range(100, 1000, 100):
        y, x = int(round(step / 1000.0 * h)), int(round(step / 1000.0 * w))
        cv2.line(overlay, (0, y), (w, y), (0, 180, 220), 1, cv2.LINE_AA)
        cv2.line(overlay, (x, 0), (x, h), (0, 180, 220), 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.25, img_s, 0.75, 0, img_s)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for fc in fig_candidates:
        x1, y1, x2, y2 = [int(round(v * scale)) for v in fc["xyxy"]]
        cv2.rectangle(img_s, (x1, y1), (x2, y2), (0, 170, 50), 3)
        tag = f"[{fc['id']}]"
        (tw, th), _ = cv2.getTextSize(tag, font, 0.72, 2)
        ty = max(th + 8, y1 - 4)
        cv2.rectangle(img_s, (x1, ty - th - 6), (x1 + tw + 8, ty + 2), (0, 170, 50), -1)
        cv2.putText(img_s, tag, (x1 + 4, ty - 2), font, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    buf = io.BytesIO()
    Image.fromarray(img_s).save(buf, format="JPEG", quality=91, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def parse_json_response(raw: str) -> dict[str, Any]:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s, strict=False)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0), strict=False)
        raise


def sanitize_html_and_guard(page_html: str, selected_ids: list[str]) -> tuple[str, list[str]]:
    out = page_html.replace("✗", "&times;").replace("✘", "&times;").replace("✕", "&times;")
    out = out.replace("☐", '<span class="cb-box"></span>')
    out = re.sub(r"\[QR\s*Code\]|夸克扫描王|极速扫描[，,]?就是高效", "", out, flags=re.IGNORECASE)
    out = re.sub(r"\[F\d+\]\s*", "", out)
    out = re.sub(
        r'<span\s+class=["\']nuclide["\']>\s*<sup>(.*?)</sup>\s*<sub>(.*?)</sub>\s*</span>',
        r'<span class="nuclide"><span class="n-top">\1</span><span class="n-bot">\2</span></span>',
        out,
        flags=re.IGNORECASE | re.DOTALL,
    )
    removed_ids: set[str] = set()
    draw_re = re.compile(r"(draw\s+(an?\s+|the\s+)?(electron\s+|electronic\s+)?(diagram|structure))", flags=re.IGNORECASE)
    slot_re = re.compile(r'<div[^>]*data-diagram=["\']([^"\']+)["\'][^>]*>\s*</div>', flags=re.IGNORECASE)

    def _guard(m: re.Match[str]) -> str:
        did = m.group(1)
        preceding = re.sub(r"<[^>]+>", " ", out[max(0, m.start() - 320) : m.start()])
        if draw_re.search(preceding):
            removed_ids.add(did)
            return '<div class="answer-space" style="height: 44mm;"></div>'
        return m.group(0)

    out = slot_re.sub(_guard, out)
    return out, [fid for fid in selected_ids if fid not in removed_ids]


def inject_diagrams(page_html: str, diagram_items: dict[str, tuple[str, float, float, str]]) -> str:
    out = page_html
    for diag_id, (uri, w_mm, h_mm, desc) in diagram_items.items():
        img_tag = f'<figure class="diagram-box"><img src="{uri}" alt="{html_lib.escape(desc or diag_id)}" style="width: {w_mm:.1f}mm; height: {h_mm:.1f}mm;" /></figure>'
        pat = re.compile(rf'<div[^>]*data-diagram=["\']{re.escape(diag_id)}["\'][^>]*>\s*</div>', flags=re.IGNORECASE)
        out = pat.sub(img_tag, out, count=1) if pat.search(out) else out.replace(f"{{{{{diag_id}}}}}", img_tag)
    return out


EXAM_CSS = """
@page { size: A4 portrait; margin: 14mm 16mm 14mm 16mm; }
* { box-sizing: border-box; }
body {
    margin: 0; padding: 0;
    font-family: "Noto Serif CJK TC", "PingFang TC", "Noto Sans CJK TC", "Liberation Serif", "Times New Roman", serif;
    font-size: 10.8pt; line-height: 1.50; color: #111111; background: #ffffff;
}
.exam-page { position: relative; width: 100%; height: 266mm; padding-bottom: 16mm; page-break-after: always; }
.exam-page:last-child { page-break-after: auto; }
.cover-page { text-align: center; padding-top: 10mm; }
.cover-title { font-size: 22pt; font-weight: 700; margin: 8pt 0; letter-spacing: 2pt; }
.cover-subtitle { font-size: 18pt; font-weight: 700; margin: 8pt 0; }
.cover-unit { font-size: 16pt; font-weight: 700; margin: 10pt 0 14pt 0; }
.school-header { text-align: center; margin-bottom: 14pt; }
.school-title { text-align: center; font-size: 12pt; font-weight: 700; margin: 0 0 2pt 0; }
.school-subtitle, .worksheet-subtitle { text-align: center; font-size: 11pt; font-weight: 700; margin: 0 0 2pt 0; }
.worksheet-code { text-align: center; font-size: 10.8pt; font-weight: 700; margin: 0 0 10pt 0; }
.meta-row { display: flex; justify-content: space-between; align-items: baseline; font-size: 10.2pt; margin: 4pt 0; text-align: left; }
.meta-blank, .blank-line { display: inline-block; border-bottom: 0.75pt solid #111; min-width: 72pt; margin: 0 3pt; }
.meta-blank.short, .blank-line.short { min-width: 36pt; }
.meta-blank.tiny, .blank-line.tiny { min-width: 20pt; }
.double-rule { border-top: 1.5pt solid #111; border-bottom: 0.6pt solid #111; height: 3pt; margin: 6pt 0 8pt 0; }
.section-row, .section-title { font-size: 10.8pt; font-weight: 700; margin: 10pt 0 12pt 0; display: flex; justify-content: space-between; align-items: baseline; }
.q-block { margin-bottom: 16pt; }
.q-stem { display: flex; align-items: flex-start; gap: 8pt; margin-bottom: 5pt; }
.q-num { min-width: 18pt; flex-shrink: 0; }
.q-body { flex: 1; }
.sub-q { margin: 10pt 0 12pt 16pt; }
.marks-right, .q-marks { float: right; text-align: right; font-size: 10pt; white-space: nowrap; }
.mc-options { margin: 6pt 0 4pt 18pt; }
.mc-options.two-col { display: flex; flex-wrap: wrap; }
.mc-options.two-col .mc-opt { width: 50%; }
.mc-opt { display: flex; align-items: flex-start; gap: 8pt; margin-bottom: 4pt; }
.opt-key { min-width: 16pt; flex-shrink: 0; }
table.exam-table, table { border-collapse: collapse; margin: 8pt auto 10pt auto; width: 100%; font-size: 10pt; }
table.exam-table th, table.exam-table td, table th, table td { border: 0.75pt solid #111111; padding: 5pt 8pt; text-align: center; vertical-align: middle; }
table.exam-table th, table th { font-weight: 700; background: #f7f7f7; }
table.left-align td, td.left { text-align: left; }
.nuclide { display: inline-block; vertical-align: middle; line-height: 0.9; font-size: 0.72em; text-align: right; margin-right: 1pt; }
.nuclide .n-top, .nuclide .n-bot { display: block; line-height: 0.95; }
sup { font-size: 0.74em; vertical-align: super; line-height: 0; }
sub { font-size: 0.74em; vertical-align: sub; line-height: 0; }
.answer-space { width: 100%; min-height: 14mm; clear: both; }
.cb-box { display: inline-block; width: 9pt; height: 9pt; border: 0.8pt solid #111; vertical-align: -1pt; margin-right: 3pt; }
.diagram-box { margin: 6pt auto 8pt auto; text-align: center; }
.mc-opt .diagram-box { margin: 0; text-align: left; }
.diagram-box img { display: inline-block; }
.end-marker { text-align: center; font-weight: 700; letter-spacing: 1.5pt; margin-top: 16pt; clear: both; }
.page-footer { position: absolute; bottom: 0; left: 0; right: 0; display: flex; justify-content: space-between; align-items: baseline; font-size: 9pt; color: #222; }
"""


def assemble_full_html(page_fragments: list[str], title: str) -> str:
    body_html = "\n\n".join(page_fragments)
    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8" />
<title>{html_lib.escape(title)}</title>
<style>
{EXAM_CSS}
</style>
</head>
<body>
{body_html}
</body>
</html>
"""


def rerender_html_to_pdf(full_html: str, out_pdf: Path) -> None:
    if weasyprint is None:
        raise ImportError("WeasyPrint is not installed")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    weasyprint.HTML(string=full_html).write_pdf(str(out_pdf))


def parse_page_selection(spec: str | None, total_pages: int) -> list[int]:
    if not spec or not spec.strip():
        return list(range(1, total_pages + 1))
    selected: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            selected.update(range(max(1, int(a)), min(total_pages, int(b)) + 1))
        else:
            p = int(part)
            if 1 <= p <= total_pages:
                selected.add(p)
    return sorted(selected)


def load_input_pages(input_path: Path, page_spec: str, dpi: int) -> tuple[list[tuple[int, np.ndarray]], int]:
    if input_path.suffix.lower() == ".pdf":
        doc = pymupdf.open(str(input_path))
        total = len(doc)
        nums = parse_page_selection(page_spec, total)
        mat = pymupdf.Matrix(dpi / 72.0, dpi / 72.0)
        pages = []
        for pno in nums:
            pix = doc[pno - 1].get_pixmap(matrix=mat, alpha=False)
            rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
            pages.append((pno, rgb))
        doc.close()
        return pages, total
    rgb = cv2.cvtColor(cv2.imread(str(input_path)), cv2.COLOR_BGR2RGB)
    return [(1, rgb)], 1


def run_dehandwriting_job(
    input_path: Path,
    out_pdf: Path,
    out_html: Path,
    out_audit: Path,
    gcp_project: str,
    gcp_location: str = "global",
    deepseek_model: str = "deepseek-ai/deepseek-v4.1-flash-1017-maas",
    checkpoint_path: Path | None = None,
    use_unet: bool = True,
    use_critic: bool = True,
    dpi: int = 300,
    pages_spec: str = "",
    workers: int = 4,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    def emit(stage: str, done: int, total: int, msg: str) -> None:
        if progress_cb:
            progress_cb(stage, done, total, msg)

    emit("loading", 0, 100, "正在載入文件頁面...")
    pages, total_doc_pages = load_input_pages(input_path, pages_spec, dpi=dpi)
    n_pages = len(pages)
    img_by_page = {pno: rgb for pno, rgb in pages}
    selected_nums = [pno for pno, _ in pages]

    emit("yolo", 5, 100, f"載入 DocLayout-YOLO 並偵測 {n_pages} 頁版面圖表...")
    yolo_model, yolo_dev = MODELS.get_yolo()
    figs_by_page: dict[int, list[dict[str, Any]]] = {}
    for idx, (pno, rgb) in enumerate(pages, 1):
        figs_by_page[pno] = detect_figure_candidates(yolo_model, yolo_dev, rgb, conf_thresh=0.20)
        emit("yolo", 5 + int(15 * idx / max(1, n_pages)), 100, f"[YOLO] 第 {pno} 頁偵測到 {len(figs_by_page[pno])} 個候選圖表框")

    unet_model, unet_dev = MODELS.get_unet(checkpoint_path) if use_unet else (None, None)
    client_wrapper = VertexDeepSeekClient(gcp_project, gcp_location)

    # Pass 1: Parallel DeepSeek Reconstruction
    emit("generate", 20, 100, f"啟動 DeepSeek-V4.1-Flash 語意重構（{workers} 執行緒並行）...")
    gen_by_page: dict[int, dict[str, Any]] = {}

    def _gen_one(pno: int, rgb: np.ndarray) -> dict[str, Any]:
        img_b64 = draw_som_and_ruler(rgb, figs_by_page[pno], max_side=1600)
        ids_str = ", ".join(fc["id"] for fc in figs_by_page[pno]) if figs_by_page[pno] else "NONE"
        last_err: Exception | None = None
        for attempt in range(1, 4):
            try:
                client = client_wrapper.get_openai_client()
                resp = client.chat.completions.create(
                    model=deepseek_model,
                    temperature=0.0,
                    max_tokens=8192,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": VISION_TO_CODE_PROMPT},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                                {"type": "text", "text": f"Reconstruct Page {pno} cleanly in its exact original language. Pre-detected figure boxes: [{ids_str}]."},
                            ],
                        },
                    ],
                )
                data = parse_json_response(resp.choices[0].message.content)
                raw_html = str(data.get("page_html", "")).strip()
                if not raw_html:
                    raise ValueError("Empty page_html")
                if "exam-page" not in raw_html[:80]:
                    raw_html = f'<div class="exam-page">{raw_html}</div>'
                page_html, clean_ids = sanitize_html_and_guard(raw_html, [str(x).strip() for x in (data.get("selected_figure_ids") or [])])
                return {"page": pno, "page_html": page_html, "selected_figure_ids": clean_ids, "fallback_diagrams": data.get("fallback_diagrams") or [], "status": "ok"}
            except Exception as exc:
                last_err = exc
                time.sleep(min(6.0, 1.5 * attempt))
        return {"page": pno, "page_html": f'<div class="exam-page"><p style="color:#b00;">[Page {pno} error: {html_lib.escape(str(last_err))}]</p></div>', "selected_figure_ids": [], "fallback_diagrams": [], "status": "error"}

    completed_p1 = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(_gen_one, pno, rgb): pno for pno, rgb in pages}
        for fut in as_completed(futs):
            pno = futs[fut]
            gen_by_page[pno] = fut.result()
            completed_p1 += 1
            emit("generate", 20 + int(35 * completed_p1 / max(1, n_pages)), 100, f"[Pass 1] 完成第 {pno} 頁重構 ({completed_p1}/{n_pages})")

    # Diagram UNet cleaning & injection
    cleaned_src_by_page: dict[int, np.ndarray] = {}
    injected_pass1_by_page: dict[int, str] = {}
    preview_by_page: dict[int, np.ndarray] = {}

    def _build_diags(src_rgb: np.ndarray, pno: int, sel_ids: list[str], fb: list[dict[str, Any]]) -> dict[str, tuple[str, float, float, str]]:
        h, w = src_rgb.shape[:2]
        cmap = {c["id"]: c["xyxy"] for c in figs_by_page[pno]}
        out: dict[str, tuple[str, float, float, str]] = {}
        for fid in sel_ids:
            if fid in cmap:
                c = crop_xyxy_to_data_uri(src_rgb, cmap[fid], dpi=dpi)
                if c:
                    out[fid] = (c[0], c[1], c[2], fid)
        for fd in fb:
            did, bbox = str(fd.get("id", "")).strip(), fd.get("bbox_1000")
            if did and isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                ymin, xmin, ymax, xmax = [float(v) for v in bbox]
                c = crop_xyxy_to_data_uri(src_rgb, [int(xmin / 1000 * w), int(ymin / 1000 * h), int(xmax / 1000 * w), int(ymax / 1000 * h)], dpi=dpi)
                if c:
                    out[did] = (c[0], c[1], c[2], str(fd.get("description", did)))
        return out

    for pno in selected_nums:
        res = gen_by_page[pno]
        src_rgb = img_by_page[pno]
        has_figs = bool(res["selected_figure_ids"] or res["fallback_diagrams"])
        if has_figs and unet_model is not None:
            emit("unet", 58, 100, f"[UNet] 正在清除第 {pno} 頁印刷圖表內的手寫筆跡...")
            src_rgb = clean_page_with_unet(unet_model, src_rgb, unet_dev, thresh=0.32)
        cleaned_src_by_page[pno] = src_rgb
        dmap = _build_diags(src_rgb, pno, res["selected_figure_ids"], res["fallback_diagrams"])
        inj = inject_diagrams(res["page_html"], dmap) if dmap else res["page_html"]
        injected_pass1_by_page[pno] = inj
        if use_critic and res["status"] == "ok":
            pdf_b = weasyprint.HTML(string=assemble_full_html([inj], "p")).write_pdf()
            d = pymupdf.open(stream=pdf_b, filetype="pdf")
            px = d[0].get_pixmap(matrix=pymupdf.Matrix(120 / 72.0, 120 / 72.0), alpha=False)
            preview_by_page[pno] = np.frombuffer(px.samples, dtype=np.uint8).reshape(px.height, px.width, 3).copy()
            d.close()

    # Pass 2: Parallel Side-by-Side Visual Critic
    critic_by_page: dict[int, dict[str, Any]] = {}
    if use_critic and preview_by_page:
        emit("critic", 62, 100, "啟動 Pass 2 左右視覺校對 Critic...")

        def _critic_one(pno: int) -> dict[str, Any]:
            left, right = img_by_page[pno], preview_by_page[pno]
            th = 1300
            l_r = cv2.resize(left, (max(1, int(left.shape[1] * th / left.shape[0])), th), interpolation=cv2.INTER_AREA)
            r_r = cv2.resize(right, (max(1, int(right.shape[1] * th / right.shape[0])), th), interpolation=cv2.INTER_AREA)
            comb = np.hstack([l_r, np.full((th, 10, 3), (220, 60, 60), dtype=np.uint8), r_r])
            buf = io.BytesIO()
            Image.fromarray(comb).save(buf, format="JPEG", quality=86, optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            try:
                client = client_wrapper.get_openai_client()
                resp = client.chat.completions.create(
                    model=deepseek_model,
                    temperature=0.0,
                    max_tokens=8192,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": VISUAL_CRITIC_PROMPT},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                {"type": "text", "text": f"Audit Page {pno}. Selected figs: {gen_by_page[pno]['selected_figure_ids']}.\nHTML:\n{gen_by_page[pno]['page_html']}"},
                            ],
                        },
                    ],
                )
                data = parse_json_response(resp.choices[0].message.content)
                passed = bool(data.get("passed", True))
                issues = data.get("issues") or []
                fixed_raw = str(data.get("fixed_page_html", "")).strip()
                new_ids = data.get("selected_figure_ids")
                new_ids = gen_by_page[pno]["selected_figure_ids"] if new_ids is None else [str(x).strip() for x in new_ids]
                if not passed and fixed_raw:
                    if "exam-page" not in fixed_raw[:80]:
                        fixed_raw = f'<div class="exam-page">{fixed_raw}</div>'
                    fh, cids = sanitize_html_and_guard(fixed_raw, new_ids)
                    return {"passed": False, "issues": issues, "fixed_page_html": fh, "selected_figure_ids": cids}
                return {"passed": True, "issues": issues, "fixed_page_html": "", "selected_figure_ids": gen_by_page[pno]["selected_figure_ids"]}
            except Exception as exc:
                return {"passed": True, "issues": [f"critic_error: {exc}"], "fixed_page_html": "", "selected_figure_ids": gen_by_page[pno]["selected_figure_ids"]}

        done_c = 0
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = {pool.submit(_critic_one, pno): pno for pno in preview_by_page}
            for fut in as_completed(futs):
                pno = futs[fut]
                critic_by_page[pno] = fut.result()
                done_c += 1
                verdict = "PASS" if critic_by_page[pno]["passed"] else f"自動修正 {len(critic_by_page[pno]['issues'])} 項"
                emit("critic", 62 + int(28 * done_c / max(1, len(preview_by_page))), 100, f"[Critic] 第 {pno} 頁：{verdict}")

    # Assemble & render final Vector PDF
    emit("render", 92, 100, "正在透過 WeasyPrint 渲染最終向量 A4 PDF...")
    final_fragments: list[str] = []
    audit_records: list[dict[str, Any]] = []
    for pno in selected_nums:
        res = gen_by_page[pno]
        cres = critic_by_page.get(pno)
        if cres and (not cres["passed"]) and cres["fixed_page_html"]:
            dmap = _build_diags(cleaned_src_by_page[pno], pno, cres["selected_figure_ids"], res["fallback_diagrams"])
            fhtml = inject_diagrams(cres["fixed_page_html"], dmap) if dmap else cres["fixed_page_html"]
            fids = cres["selected_figure_ids"]
        else:
            fhtml = injected_pass1_by_page[pno]
            fids = res["selected_figure_ids"]
        final_fragments.append(fhtml)
        audit_records.append({
            "page": pno,
            "status": res["status"],
            "final_figure_ids": fids,
            "critic_passed": cres["passed"] if cres else None,
            "critic_issues": cres["issues"] if cres else [],
        })

    full_html = assemble_full_html(final_fragments, title=input_path.stem)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(full_html, encoding="utf-8")
    out_audit.write_text(json.dumps(audit_records, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    rerender_html_to_pdf(full_html, out_pdf)

    fixed_cnt = sum(1 for r in audit_records if r["critic_passed"] is False)
    emit("done", 100, 100, f"全部完成！共處理 {n_pages} 頁（Visual Critic 自動修訂 {fixed_cnt} 頁）。")
    return {"pages_processed": n_pages, "total_doc_pages": total_doc_pages, "critic_fixed": fixed_cnt, "audit": audit_records}
