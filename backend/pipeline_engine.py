import asyncio
import base64
import html
import io
import json
import math
import os
import re
import threading
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv
from openai import AsyncOpenAI
from PIL import Image

load_dotenv()

client = AsyncOpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

VLM_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
LOCAL_ONLY_THRESHOLD = float(os.getenv("LOCAL_ONLY_THRESHOLD", "0.0"))

BASE_CSS = """
@page { size: A4; margin: 18mm 20mm; background: #ffffff; }
*, *::before, *::after { box-sizing: border-box; }
html, body {
  margin: 0; padding: 0; background: #ffffff; color: #111111;
  font-family: 'Liberation Serif', 'Noto Serif CJK HK', 'Noto Serif CJK TC', serif;
  font-size: 11pt; line-height: 1.5;
}
.exam-page { break-after: page; page-break-after: always; width: 100%; position: relative; }
.exam-page:last-child { break-after: auto; page-break-after: auto; }
.exam-page img { max-height: 290px; width: auto; max-width: 95%; object-fit: contain; display: block; margin: 6px auto; }
.exam-page.clean-scan-page img { max-height: none; width: 100%; }
.exam-header { text-align: center; line-height: 1.6; margin-bottom: 14px; font-size: 12pt; font-weight: 700; }
.meta-row { display: flex; justify-content: space-between; margin: 8px 0 14px 0; line-height: 1.85; }
.sec-title { font-weight: 700; margin: 12px 0 6px 0; font-size: 11pt; }
.q-block { margin-bottom: 9px; }
.q-row { display: flex; justify-content: space-between; align-items: flex-end; gap: 12px; }
.q-stem { display: flex; gap: 8px; flex: 1; }
.q-num { min-width: 30px; flex-shrink: 0; }
.opts-1col { margin: 4px 0 0 28px; }
.opts-1col div { margin-bottom: 2px; }
.opts-2col { display: grid; grid-template-columns: 1fr 1fr; gap: 2px 18px; margin: 4px 0 0 28px; }
.blank { display: inline-block; border-bottom: 1px solid #111; min-width: 72px; height: 1em; vertical-align: -2px; }
.write-line { border-bottom: 1px solid #333; width: 100%; height: 26px; }
.ans-box { width: 34px; height: 30px; border: 1.2px solid #111; flex-shrink: 0; }
.source-box { border: 1px solid #111; padding: 8px 12px; margin: 8px 0 10px 0; }
.pie-title { text-align: center; font-weight: 700; font-size: 10pt; margin-bottom: 4px; }
.end-paper { text-align: center; margin: 18px 0 8px 0; letter-spacing: 0.08em; }
.page-num { text-align: center; font-size: 10pt; margin-top: 12px; }
table.exam-tbl { width: 100%; border-collapse: collapse; margin: 8px 0 10px 0; }
table.exam-tbl th, table.exam-tbl td {
  border: 1px solid #111; padding: 6px 8px; height: 30px;
  font-size: 10.5pt; vertical-align: top;
}
table.exam-tbl th { background: #f3f4f6; font-weight: 700; text-align: center; }
.mm-wrap { margin: 10px 0; text-align: center; }
.mm-center { display: inline-block; border: 1.5px solid #111; padding: 6px 18px; font-weight: 700; }
.mm-branch { display: inline-block; border: 1.2px solid #111; padding: 4px 14px; font-weight: 700; margin: 8px 0 6px 0; }
.mm-stem { width: 1.5px; height: 14px; background: #111; margin: 0 auto; }
.mm-nodes { display: flex; gap: 10px; justify-content: center; margin-top: 4px; }
.mm-node { border: 1.2px solid #111; padding: 7px 10px; flex: 1; text-align: center; font-size: 10.5pt; }
"""

COMPACT_SYSTEM_PROMPT = """You are an expert exam paper digitizer. Extract ONLY printed content from the scanned page into a compact JSON document.

STRICT RULES:
1. Treat ALL of the following as non-printed marks and DELETE them completely:
   - Black pen handwriting, pencil writing / calculations
   - Blue / red ink, teacher ticks, crosses, scores, comments
   - Stamps, stickers, highlighter, QR codes, scanner watermarks
2. If a blank line or "___" has handwriting on it, output ONLY "___". NEVER transcribe handwritten answers.
3. PRESERVE original language verbatim (Hong Kong Traditional Chinese zh-Hant-HK and/or English), question numbers, marks, underlines (use `___` for fill-in blanks), and blank answer spaces.
4. If the page has ONLY handwriting (blank continuation sheet with no printed questions/tables), return `{"skip": true}`.
5. FIGURES vs STRUCTURED CONTENT:
   - ONLY output `{"t":"fig","fig_id":"FIG_x"}` for genuine illustrations, cover art, photos, or scientific/anatomy diagrams.
   - If a green `[FIG_x]` box mistakenly wraps text, a table, a mindmap/concept map, `姓名/班別` fields, or handwritten answers (e.g., `1. B`), IGNORE that `[FIG_x]` box and reconstruct the content using `tbl`, `mindmap`, `meta`, `cer`, or `mcq` instead.
   - If a genuine printed illustration has NO `[FIG_x]` tag, output `{"t":"fig","bbox":[x0,y0,x1,y1]}` with normalized 0.0-1.0 coordinates.
   - NEVER replace genuine illustrations or picture options (like pan flutes or jar diagrams) with text descriptions.
   - Ignore the green `[FIG_x]` overlay borders/labels themselves when transcribing text.
6. NEVER output HTML tags or SVG code. Use ONLY these compact block types:
   - {"t":"hdr","lines":["School Name","Exam Title"]}
   - {"t":"meta","left":["Class: ___","Name: ___"],"right":["Marks: 50","Date: ___"]}
   - {"t":"sec","text":"Section title"}
   - {"t":"p","text":"Paragraph text (use ___ for blanks)"}
   - {"t":"mcq","n":"1.","q":"Question stem","o":["A. ...","B. ...","C. ...","D. ..."],"cols":2,"box":false}
   - {"t":"lines","label":"(a) Question...","n":3,"marks":"(3 marks)"}
   - {"t":"box","title":"Source A","text":"Boxed text...","fig_id":"FIG_0"}
   - {"t":"tbl","hdr":["Col1","Col2"],"rows":[["a","b"],["",""]]}
   - {"t":"mindmap","center":"微生物","groups":[{"branch":"好處","nodes":["降解 1. ___","2. ___ 食物"]},{"branch":"壞處","nodes":["引致 4. ___"]}]}
   - {"t":"pie","title":"Chart Title","slices":[["Black",75],["Silver",64],["Others","x"]]}
   - {"t":"fig","fig_id":"FIG_0","caption":"optional caption"}
   - {"t":"pda","stage":"P","title":"提問和規劃","text":"..."}
   - {"t":"cer","claim":"...","evidence":"...","reasoning":"..."}
   - {"t":"end","text":"- End of paper -"}
   - {"t":"pg","text":"2"}

Output ONLY valid JSON:
{"skip": false, "blocks": [ ... ]}"""


# =====================================================================
# 1. 執行緒安全模型載入：DocLayout-YOLO + ResNet34-UNet
# =====================================================================

_YOLO_LOCK = threading.Lock()
_UNET_LOCK = threading.Lock()
_YOLO_MODEL = None
_YOLO_ATTEMPTED = False
_UNET_MODEL = None
_UNET_ATTEMPTED = False


def _get_yolo_model():
    global _YOLO_MODEL, _YOLO_ATTEMPTED
    with _YOLO_LOCK:
        if _YOLO_ATTEMPTED:
            return _YOLO_MODEL
        try:
            from doclayout_yolo import YOLOv10
            from huggingface_hub import hf_hub_download

            weights = hf_hub_download(
                repo_id="juliozhao/DocLayout-YOLO-DocStructBench",
                filename="doclayout_yolo_docstructbench_imgsz1024.pt",
            )
            _YOLO_MODEL = YOLOv10(weights)
            print("[INFO] DocLayout-YOLO loaded successfully.")
        except Exception as e:
            print(f"[WARN] DocLayout-YOLO unavailable: {e}")
            _YOLO_MODEL = None
        finally:
            _YOLO_ATTEMPTED = True
        return _YOLO_MODEL


def _get_unet_model():
    global _UNET_MODEL, _UNET_ATTEMPTED
    with _UNET_LOCK:
        if _UNET_ATTEMPTED:
            return _UNET_MODEL
        ckpt = os.getenv("UNET_CHECKPOINT", "")
        if not ckpt or not os.path.isfile(ckpt):
            print(f"[WARN] UNET_CHECKPOINT not found ({ckpt!r}); running without UNet.")
            _UNET_ATTEMPTED = True
            return None
        try:
            import torch
            import segmentation_models_pytorch as smp

            model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
            state = torch.load(ckpt, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            model.load_state_dict(state, strict=False)
            model.eval()
            _UNET_MODEL = model
            print(f"[INFO] ResNet34-UNet loaded from {ckpt}.")
        except Exception as e:
            print(f"[WARN] Failed to load UNet: {e}")
            _UNET_MODEL = None
        finally:
            _UNET_ATTEMPTED = True
        return _UNET_MODEL


def detect_figures_with_yolo(rgb_arr: np.ndarray) -> dict[str, tuple[int, int, int, int]]:
    model = _get_yolo_model()
    if model is None:
        return {}

    h, w = rgb_arr.shape[:2]
    page_area = float(h * w)
    bgr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
    with _YOLO_LOCK:
        results = model.predict(bgr, imgsz=1024, conf=0.25, verbose=False)
    if not results:
        return {}

    candidates = []
    names = results[0].names
    for box in results[0].boxes:
        cls_name = str(names[int(box.cls[0])]).lower()
        if cls_name not in ("figure", "picture"):
            continue
        x0, y0, x1, y1 = [int(v) for v in box.xyxy[0].tolist()]
        bw, bh = x1 - x0, y1 - y0
        area = bw * bh
        if bw < w * 0.08 or bh < h * 0.05 or area > page_area * 0.75:
            continue
        if y0 > h * 0.85 and x0 > w * 0.50:
            continue
        conf = float(box.conf[0])
        candidates.append((conf, (max(0, x0), max(0, y0), min(w, x1), min(h, y1))))

    candidates.sort(key=lambda x: x[0], reverse=True)
    kept: list[tuple[int, int, int, int]] = []
    for _, b in candidates:
        ax0, ay0, ax1, ay1 = b
        a_area = (ax1 - ax0) * (ay1 - ay0)
        dup = False
        for kb in kept:
            ix0, iy0 = max(ax0, kb[0]), max(ay0, kb[1])
            ix1, iy1 = min(ax1, kb[2]), min(ay1, kb[3])
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                k_area = (kb[2] - kb[0]) * (kb[3] - kb[1])
                if inter / min(a_area, k_area) > 0.55:
                    dup = True
                    break
        if not dup:
            kept.append(b)

    kept.sort(key=lambda b: (b[1], b[0]))
    fig_map = {f"FIG_{i}": box for i, box in enumerate(kept)}
    print(f"[YOLO] kept={list(fig_map.keys())}")
    return fig_map


def draw_fig_overlays(rgb_arr: np.ndarray, fig_map: dict[str, tuple[int, int, int, int]]) -> np.ndarray:
    if not fig_map:
        return rgb_arr
    vis = rgb_arr.copy()
    for fid, (x0, y0, x1, y1) in fig_map.items():
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 170, 0), 3)
        tag = f"[{fid}]"
        ty = max(26, y0 + 24)
        box_w = 28 + 22 * len(tag)
        cv2.rectangle(vis, (x0, ty - 22), (x0 + box_w, ty + 6), (0, 170, 0), -1)
        cv2.putText(vis, tag, (x0 + 6, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return vis


def _extract_printed_straight_lines(rgb_arr: np.ndarray) -> np.ndarray:
    """抽出電腦打印的完美水平／垂直直線（底線、表格框線），保護它們不被誤擦。"""
    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)
    inv = (gray < 180).astype(np.uint8) * 255
    h, w = gray.shape
    h_len = max(25, w // 25)
    v_len = max(25, h // 25)

    h_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1)))
    v_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len)))
    lines = cv2.bitwise_or(h_lines, v_lines)
    return cv2.dilate(lines, np.ones((3, 3), np.uint8), iterations=1)


def predict_unet_mask(rgb_arr: np.ndarray, size: int = 768) -> np.ndarray | None:
    """UNet 推論 + 雙門檻連通域（整字連貫） + 印刷直線保護盾。"""
    model = _get_unet_model()
    if model is None:
        return None
    import torch

    h, w = rgb_arr.shape[:2]
    resized = cv2.resize(rgb_arr, (size, size), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with _UNET_LOCK, torch.no_grad():
        prob_small = torch.sigmoid(model(tensor))[0, 0].numpy()

    prob = cv2.resize(prob_small, (w, h), interpolation=cv2.INTER_LINEAR)

    # 1. 雙門檻連通域：以高信心種子 (0.70) 往外拉回整字連貫筆劃 (0.20)
    strong = (prob > 0.70).astype(np.uint8)
    weak = (prob > 0.20).astype(np.uint8)
    _, labels = cv2.connectedComponents(weak, connectivity=8)
    keep_labels = np.unique(labels[strong > 0])
    keep_labels = keep_labels[keep_labels > 0]
    coherent_mask = np.isin(labels, keep_labels).astype(np.uint8) * 255
    coherent_mask = cv2.dilate(coherent_mask, np.ones((3, 3), np.uint8), iterations=1)

    # 2. 扣除電腦打印的絕對直線（底線、表格線）
    line_shield = _extract_printed_straight_lines(rgb_arr)
    return cv2.bitwise_and(coherent_mask, cv2.bitwise_not(line_shield))


# =====================================================================
# 2. 0-Token 影像清理（去彩筆、去浮水印、縮緊白邊、局部修補）
# =====================================================================

def remove_color_ink_and_watermark(img: Image.Image) -> np.ndarray:
    arr = np.array(img.convert("RGB"))
    r = arr[:, :, 0].astype(np.int16)
    g = arr[:, :, 1].astype(np.int16)
    b = arr[:, :, 2].astype(np.int16)

    red_mask = (r - g > 28) & (r - b > 28)
    blue_mask = (b - r > 28) & (b - g > 18)
    yellow_hl = (r > 195) & (g > 195) & (b < 155)
    arr[red_mask | blue_mask | yellow_hl] = [255, 255, 255]

    h, w = arr.shape[:2]
    roi_y, roi_x = int(h * 0.85), int(w * 0.50)
    try:
        qr = cv2.QRCodeDetector()
        ok, pts = qr.detect(arr[roi_y:h, roi_x:w])
        if ok and pts is not None:
            arr[roi_y:h, roi_x:w] = [255, 255, 255]
    except Exception:
        pass
    return arr


def snap_bbox_to_ink(rgb_arr: np.ndarray, box: tuple[int, int, int, int], pad_px: int = 4) -> tuple[int, int, int, int]:
    h, w = rgb_arr.shape[:2]
    x0, y0, x1, y1 = box
    if x1 <= x0 or y1 <= y0:
        return (0, 0, 0, 0)
    roi_gray = cv2.cvtColor(rgb_arr[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    ys, xs = np.where(roi_gray < 235)
    if len(xs) == 0:
        return box
    return (
        max(0, x0 + int(xs.min()) - pad_px),
        max(0, y0 + int(ys.min()) - pad_px),
        min(w, x0 + int(xs.max()) + pad_px),
        min(h, y0 + int(ys.max()) + pad_px),
    )


def clean_cropped_figure(cleaned_arr: np.ndarray, box: tuple[int, int, int, int]) -> str:
    sx0, sy0, sx1, sy1 = snap_bbox_to_ink(cleaned_arr, box)
    if sx1 <= sx0 or sy1 <= sy0:
        return ""
    crop = cleaned_arr[sy0:sy1, sx0:sx1].copy()

    mask = predict_unet_mask(crop, size=512)
    if mask is not None and mask.sum() > 0:
        bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
        inpainted = cv2.inpaint(bgr, mask, 3, cv2.INPAINT_TELEA)
        crop = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)

    buf = io.BytesIO()
    Image.fromarray(crop).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def render_clean_scan_to_html(arr: np.ndarray) -> str:
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    enhanced = np.clip((gray.astype(np.float32) - 18.0) * 1.15, 0, 255).astype(np.uint8)
    enhanced[enhanced > 225] = 255
    buf = io.BytesIO()
    Image.fromarray(enhanced).save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f'<section class="exam-page clean-scan-page"><img src="data:image/jpeg;base64,{b64}"></section>'


# =====================================================================
# 3. 0-Token Python 排版與向量 SVG 渲染器
# =====================================================================

def _esc(text: Any) -> str:
    s = html.escape(str(text or ""))
    return re.sub(r"_{3,}", '<span class="blank"></span>', s)


def _esc_raw(text: Any) -> str:
    return html.escape(str(text or ""))


def build_pie_svg(title: str, slices: list[list[Any]]) -> str:
    parsed: list[tuple[str, float | None, str]] = []
    numeric_sum, unknown_cnt = 0.0, 0
    for item in slices:
        lbl, val = str(item[0]), item[1]
        if isinstance(val, (int, float)):
            numeric_sum += float(val)
            parsed.append((lbl, float(val), f"{val:g}°"))
        else:
            unknown_cnt += 1
            parsed.append((lbl, None, str(val)))

    if numeric_sum > 360.0:
        scale = 360.0 / numeric_sum
        parsed = [(lbl, (v * scale if v is not None else None), d) for lbl, v, d in parsed]
        numeric_sum = 360.0

    rem = max(10.0, 360.0 - numeric_sum) / max(1, unknown_cnt)
    cx, cy, r, cur = 105, 105, 76, -90.0
    paths, texts = [], []
    for lbl, deg, disp in parsed:
        ang = deg if deg is not None else rem
        a1, a2 = math.radians(cur), math.radians(cur + ang)
        x1, y1 = cx + r * math.cos(a1), cy + r * math.sin(a1)
        x2, y2 = cx + r * math.cos(a2), cy + r * math.sin(a2)
        large = 1 if ang > 180 else 0
        paths.append(
            f'<path d="M {cx} {cy} L {x1:.1f} {y1:.1f} A {r} {r} 0 {large} 1 {x2:.1f} {y2:.1f} Z" '
            f'fill="#ffffff" stroke="#111111" stroke-width="1.1"/>'
        )
        mid = math.radians(cur + ang / 2.0)
        lx, ly = cx + r * 0.58 * math.cos(mid), cy + r * 0.58 * math.sin(mid)
        texts.append(
            f'<text x="{lx:.1f}" y="{ly - 6:.1f}" text-anchor="middle" font-size="10" fill="#111">{html.escape(lbl)}</text>'
            f'<text x="{lx:.1f}" y="{ly + 8:.1f}" text-anchor="middle" font-size="10" fill="#111">{html.escape(disp)}</text>'
        )
        cur += ang

    title_html = f'<div class="pie-title">{html.escape(title)}</div>' if title else ""
    return (
        f'<div style="margin:8px auto;width:210px;">{title_html}'
        f'<svg viewBox="0 0 210 210" width="190" height="190" style="display:block;margin:0 auto;">'
        f'{"".join(paths)}{"".join(texts)}</svg></div>'
    )


def _resolve_fig_img(
    cleaned_arr: np.ndarray,
    fig_map: dict[str, tuple[int, int, int, int]],
    fig_id: str | None = None,
    bbox: list[float] | None = None,
) -> str:
    box = None
    if fig_id is not None:
        norm = str(fig_id).strip().strip("[]").upper()
        if norm.isdigit():
            norm = f"FIG_{norm}"
        if norm in fig_map:
            box = fig_map[norm]
    if box is None and bbox and len(bbox) == 4:
        h, w = cleaned_arr.shape[:2]
        box = (
            max(0, int(bbox[0] * w)),
            max(0, int(bbox[1] * h)),
            min(w, int(bbox[2] * w)),
            min(h, int(bbox[3] * h)),
        )
    if not box:
        return ""
    uri = clean_cropped_figure(cleaned_arr, box)
    return f'<img src="{uri}">' if uri else ""


def render_compact_json_to_html(
    data: dict[str, Any],
    cleaned_arr: np.ndarray,
    fig_map: dict[str, tuple[int, int, int, int]],
) -> str:
    parts = ['<section class="exam-page">']

    for b in data.get("blocks", []):
        t = b.get("t")
        if t == "hdr":
            lines = "<br>".join(_esc(x) for x in b.get("lines", []))
            parts.append(f'<div class="exam-header">{lines}</div>')

        elif t == "meta":
            left = "<br>".join(_esc(x) for x in b.get("left", []))
            right = "<br>".join(_esc(x) for x in b.get("right", []))
            parts.append(f'<div class="meta-row"><div>{left}</div><div>{right}</div></div>')

        elif t == "sec":
            parts.append(f'<div class="sec-title">{_esc(b.get("text"))}</div>')

        elif t == "p":
            parts.append(f'<div class="q-block">{_esc(b.get("text"))}</div>')

        elif t == "mcq":
            cls = "opts-2col" if b.get("cols") == 2 else "opts-1col"
            opts = "".join(f"<div>{_esc(o)}</div>" for o in b.get("o", []))
            box_html = '<div class="ans-box"></div>' if b.get("box") else ""
            parts.append(
                f'<div class="q-block q-row"><div style="flex:1;">'
                f'<div class="q-stem"><span class="q-num">{_esc(b.get("n"))}</span>'
                f'<div>{_esc(b.get("q"))}</div></div>'
                f'<div class="{cls}">{opts}</div></div>{box_html}</div>'
            )

        elif t == "lines":
            n_lines = max(1, int(b.get("n", 2)))
            marks = f'<span style="white-space:nowrap;">{_esc(b.get("marks"))}</span>' if b.get("marks") else ""
            lines_html = "".join('<div class="write-line"></div>' for _ in range(n_lines))
            parts.append(
                f'<div class="q-block">'
                f'<div style="display:flex;justify-content:space-between;gap:8px;">'
                f'<div>{_esc(b.get("label", ""))}</div>{marks}</div>{lines_html}</div>'
            )

        elif t == "box":
            title_h = (
                f'<div style="font-weight:700;margin-bottom:4px;">{_esc(b.get("title"))}</div>'
                if b.get("title") else ""
            )
            fig_h = _resolve_fig_img(
                cleaned_arr, fig_map, b.get("fig_id") or b.get("id"), b.get("fig_bbox") or b.get("bbox")
            )
            txt_h = f'<div>{_esc(b.get("text"))}</div>' if b.get("text") else ""
            parts.append(f'<div class="source-box">{title_h}{fig_h}{txt_h}</div>')

        elif t == "tbl":
            hdr_list = b.get("hdr", [])
            hdr_row = (
                "<tr>" + "".join(f"<th>{_esc_raw(c)}</th>" for c in hdr_list) + "</tr>"
                if any(str(c).strip() for c in hdr_list)
                else ""
            )
            rows_h = [
                "<tr>" + "".join(f"<td>{_esc_raw(c)}</td>" for c in row) + "</tr>"
                for row in b.get("rows", [])
            ]
            parts.append(f'<table class="exam-tbl">{hdr_row}{"".join(rows_h)}</table>')

        elif t == "mindmap":
            center = _esc(b.get("center", ""))
            groups_html = []
            for g in b.get("groups", []):
                br = (
                    f'<div class="mm-stem"></div><div class="mm-branch">{_esc(g.get("branch",""))}</div>'
                    if g.get("branch") else ""
                )
                nodes = "".join(f'<div class="mm-node">{_esc(n)}</div>' for n in g.get("nodes", []))
                groups_html.append(
                    f'<div>{br}<div class="mm-stem"></div><div class="mm-nodes">{nodes}</div></div>'
                )
            parts.append(
                f'<div class="mm-wrap"><div class="mm-center">{center}</div>{"".join(groups_html)}</div>'
            )

        elif t == "pie":
            parts.append(build_pie_svg(b.get("title", ""), b.get("slices", [])))

        elif t == "fig":
            img_tag = _resolve_fig_img(
                cleaned_arr, fig_map, b.get("fig_id") or b.get("id"), b.get("bbox")
            )
            if img_tag:
                cap = (
                    f'<div style="text-align:center;font-size:9.5pt;">{_esc(b.get("caption"))}</div>'
                    if b.get("caption") else ""
                )
                parts.append(f'<div class="q-block">{img_tag}{cap}</div>')

        elif t == "pda":
            stage = _esc(b.get("stage", ""))
            title = _esc(b.get("title", ""))
            text = _esc(b.get("text", ""))
            parts.append(
                f'<div class="source-box">'
                f'<div style="font-weight:700;margin-bottom:4px;">{stage} {title}</div>'
                f'<div>{text}</div>'
                f'</div>'
            )

        elif t == "cer":
            claim = _esc(b.get("claim", ""))
            evidence = _esc(b.get("evidence", ""))
            reasoning = _esc(b.get("reasoning", ""))
            parts.append(
                f'<table class="exam-tbl">'
                f'<tr><th style="width:30%;">Claim（主張）</th><td>{claim}</td></tr>'
                f'<tr><th>Evidence（證據）</th><td>{evidence}</td></tr>'
                f'<tr><th>Reasoning（推理）</th><td>{reasoning}</td></tr>'
                f'</table>'
            )

        elif t == "end":
            parts.append(f'<div class="end-paper">{_esc(b.get("text"))}</div>')

        elif t == "pg":
            parts.append(f'<div class="page-num">{_esc(b.get("text"))}</div>')

    parts.append("</section>")
    return "\n".join(parts)


# =====================================================================
# 4. 單頁智能分流與 DeepSeek 呼叫入口
# =====================================================================

def _encode_for_vlm(rgb_arr: np.ndarray, max_side: int = 1250) -> str:
    im = Image.fromarray(rgb_arr.copy())
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _safe_parse_json(raw: str | None) -> dict[str, Any]:
    if not raw or not raw.strip():
        raise ValueError("Empty model response")
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON from model: {e}; head={text[:120]!r}")


async def process_single_page(
    sem: asyncio.Semaphore, page_idx: int, hi_res_img: Image.Image
) -> tuple[int, str | None]:
    async with sem:
        try:
            cleaned_arr = await asyncio.to_thread(remove_color_ink_and_watermark, hi_res_img)
        except Exception as e:
            print(f"[WARN] Page {page_idx} preprocess failed: {e}")
            return page_idx, None

        if LOCAL_ONLY_THRESHOLD > 0:
            mask = await asyncio.to_thread(predict_unet_mask, cleaned_arr)
            if mask is not None and float((mask > 0).mean()) < LOCAL_ONLY_THRESHOLD:
                print(f"[FASTLANE] Page {page_idx} skipped VLM (clean).")
                return page_idx, render_clean_scan_to_html(cleaned_arr)

        try:
            fig_map = await asyncio.to_thread(detect_figures_with_yolo, cleaned_arr)
            annotated = await asyncio.to_thread(draw_fig_overlays, cleaned_arr, fig_map)
        except Exception as e:
            print(f"[WARN] Page {page_idx} YOLO failed, continuing without figures: {e}")
            fig_map = {}
            annotated = cleaned_arr

        vlm_b64 = _encode_for_vlm(annotated)
        fig_hint = f" Detected figures: {', '.join(fig_map.keys())}." if fig_map else ""

        last_err: Exception | None = None
        for attempt in range(2):
            try:
                resp = await client.chat.completions.create(
                    model=VLM_MODEL,
                    response_format={"type": "json_object"},
                    temperature=0.1,
                    max_tokens=8192,
                    messages=[
                        {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": f"Extract page {page_idx} into compact exam JSON.{fig_hint}",
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{vlm_b64}",
                                        "detail": "high",
                                    },
                                },
                            ],
                        },
                    ],
                )
                data = _safe_parse_json(resp.choices[0].message.content)
                if data.get("skip"):
                    print(f"[SKIP] Page {page_idx} flagged as handwriting-only.")
                    return page_idx, None
                html_str = await asyncio.to_thread(
                    render_compact_json_to_html, data, cleaned_arr, fig_map
                )
                return page_idx, html_str
            except Exception as e:
                last_err = e
                print(f"[WARN] Page {page_idx} attempt {attempt + 1} failed: {e}")

        print(f"[FALLBACK] Page {page_idx} → local clean scan ({last_err})")
        return page_idx, render_clean_scan_to_html(cleaned_arr)