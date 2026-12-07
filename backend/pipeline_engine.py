import asyncio
import base64
import html
import io
import json
import math
import os
import re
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

# 若頁面去彩筆後的黑筆手寫比例低於此門檻，直接走 0-Token 本地增強輸出
# 設為 0.0 可強制全部走語意重構
LOCAL_ONLY_THRESHOLD = float(os.getenv("LOCAL_ONLY_THRESHOLD", "0.003"))

BASE_CSS = """
@page { size: A4; margin: 15mm 16mm; background: #ffffff; }
*, *::before, *::after { box-sizing: border-box; }
html, body {
  margin: 0; padding: 0; background: #ffffff; color: #111111;
  font-family: 'Liberation Serif', 'Noto Serif CJK HK', 'Noto Serif CJK TC', serif;
  font-size: 11pt; line-height: 1.5;
}
.exam-page { break-after: page; page-break-after: always; width: 100%; position: relative; }
.exam-page:last-child { break-after: auto; page-break-after: auto; }
.exam-header { text-align: center; line-height: 1.6; margin-bottom: 14px; font-size: 12pt; font-weight: 700; }
.meta-row { display: flex; justify-content: space-between; margin: 10px 0 18px 0; line-height: 1.9; }
.sec-title { font-weight: 700; margin: 14px 0 8px 0; font-size: 11pt; }
.q-block { margin-bottom: 10px; }
.q-row { display: flex; justify-content: space-between; align-items: flex-end; gap: 12px; }
.q-stem { display: flex; gap: 8px; flex: 1; }
.q-num { min-width: 24px; flex-shrink: 0; }
.opts-1col { margin: 4px 0 0 28px; }
.opts-1col div { margin-bottom: 2px; }
.opts-2col { display: grid; grid-template-columns: 1fr 1fr; gap: 2px 18px; margin: 4px 0 0 28px; }
.blank { display: inline-block; border-bottom: 1px solid #111; min-width: 72px; height: 1em; vertical-align: -2px; }
.write-line { border-bottom: 1px solid #333; width: 100%; height: 28px; }
.ans-box { width: 34px; height: 30px; border: 1.2px solid #111; flex-shrink: 0; }
.source-box { border: 1px solid #111; padding: 8px 12px; margin: 8px 0 12px 0; }
.pie-title { text-align: center; font-weight: 700; font-size: 10pt; margin-bottom: 4px; }
.end-paper { text-align: center; margin: 20px 0 10px 0; letter-spacing: 0.08em; }
.page-num { text-align: center; font-size: 10pt; margin-top: 16px; }
.clean-scan-page img { width: 100%; height: auto; display: block; margin: 0 auto; }
table.exam-tbl { width: 100%; border-collapse: collapse; margin: 8px 0 12px 0; }
table.exam-tbl th, table.exam-tbl td { border: 1px solid #111; padding: 6px 8px; font-size: 10.5pt; vertical-align: top; }
table.exam-tbl th { background: #f3f4f6; font-weight: 700; text-align: center; }
"""

# 英文極簡 JSON DSL 提示詞：禁止模型吐 HTML 與 SVG，節省 60%~75% Output Tokens
COMPACT_SYSTEM_PROMPT = """You are an expert exam paper digitizer. Extract ONLY printed content from the scanned page into a compact JSON document.

STRICT RULES:
1. REMOVE ALL non-printed marks: student handwriting, pencil calculations, teacher red/blue ink ticks/crosses/scores, highlights, stickers/stamps, and scanner watermarks/QR codes.
2. PRESERVE original language verbatim (Hong Kong Traditional Chinese zh-Hant-HK and/or English), question numbers, marks, underlines (use `___` for fill-in blanks), and blank answer spaces.
3. If the page has ONLY handwriting (e.g., blank continuation sheet with no printed text/tables), return `{"skip": true}`.
4. NEVER output HTML tags or SVG code. Use ONLY the compact block types below:
   - {"t":"hdr","lines":["School Name","Exam Title"]}
   - {"t":"meta","left":["Class: ___","Name: ___"],"right":["Marks: 50","Date: ..."]}
   - {"t":"sec","text":"Section title"}
   - {"t":"p","text":"Paragraph text (use ___ for blanks)"}
   - {"t":"mcq","n":"1.","q":"Question stem","o":["A. ...","B. ...","C. ...","D. ..."],"cols":2,"box":false}
   - {"t":"lines","label":"(a) Question...","n":3,"marks":"(3 marks)"}
   - {"t":"box","title":"Source A","text":"Boxed text...","fig_bbox":[0.15,0.35,0.83,0.62]}
   - {"t":"tbl","hdr":["Col1","Col2"],"rows":[["a","b"],["",""]]}
   - {"t":"pie","title":"Chart Title","slices":[["Black",75],["Silver",64],["Others","x"]]}
   - {"t":"fig","bbox":[0.15,0.35,0.83,0.62],"w":85,"caption":"Fig a"}
   - {"t":"end","text":"- End of paper -"}
   - {"t":"pg","text":"2"}

Output ONLY valid JSON:
{"skip": false, "blocks": [ ... ]}"""


# =====================================================================
# 1. 本地 0-Token 影像前處理（去彩筆、去浮水印、選用 UNet 偵測/修補）
# =====================================================================

_UNET_MODEL = None
_UNET_LOAD_ATTEMPTED = False


def _get_unet_model():
    """延遲載入既有的 ResNet34-UNet（若存在則啟用，無則優雅降級）。"""
    global _UNET_MODEL, _UNET_LOAD_ATTEMPTED
    if _UNET_LOAD_ATTEMPTED:
        return _UNET_MODEL
    _UNET_LOAD_ATTEMPTED = True

    ckpt = os.getenv("UNET_CHECKPOINT", "")
    if not ckpt or not os.path.isfile(ckpt):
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
    except Exception:
        _UNET_MODEL = None
    return _UNET_MODEL


def predict_unet_mask(rgb_arr: np.ndarray, size: int = 768) -> np.ndarray | None:
    """回傳與輸入同尺寸的二值手寫遮罩 (uint8: 0/255)；未載入模型則回傳 None。"""
    model = _get_unet_model()
    if model is None:
        return None
    import torch

    h, w = rgb_arr.shape[:2]
    resized = cv2.resize(rgb_arr, (size, size), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        prob = torch.sigmoid(logits)[0, 0].numpy()
    mask_small = (prob > 0.5).astype(np.uint8) * 255
    return cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)


def remove_color_ink_and_watermark(img: Image.Image) -> np.ndarray:
    """0-Token：濾除紅筆、藍筆、螢光筆與右下角掃描軟體 QR 浮水印。"""
    arr = np.array(img.convert("RGB"))
    r = arr[:, :, 0].astype(np.int16)
    g = arr[:, :, 1].astype(np.int16)
    b = arr[:, :, 2].astype(np.int16)

    # 紅筆批改、藍筆手寫、黃色螢光筆
    red_mask = (r - g > 28) & (r - b > 28)
    blue_mask = (b - r > 28) & (b - g > 18)
    yellow_hl = (r > 195) & (g > 195) & (b < 155)
    arr[red_mask | blue_mask | yellow_hl] = [255, 255, 255]

    # 偵測右下角掃描浮水印 QR Code（如夸克掃描王）並整塊清除
    h, w = arr.shape[:2]
    roi_y, roi_x = int(h * 0.85), int(w * 0.50)
    roi = arr[roi_y:h, roi_x:w]
    qr = cv2.QRCodeDetector()
    ok, pts = qr.detect(roi)
    if ok and pts is not None:
        arr[roi_y:h, roi_x:w] = [255, 255, 255]

    return arr


def clean_cropped_figure(crop_img: Image.Image) -> str:
    """裁切出的實物插圖：去彩筆 + 若有 UNet 則修補黑筆手寫，回傳 PNG Data URI。"""
    arr = remove_color_ink_and_watermark(crop_img)
    mask = predict_unet_mask(arr, size=512)
    if mask is not None and mask.sum() > 0:
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        inpainted = cv2.inpaint(bgr, mask, 3, cv2.INPAINT_TELEA)
        arr = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def render_clean_scan_to_html(arr: np.ndarray) -> str:
    """0-Token 乾淨頁快車道：去灰底漂白銳化後直接嵌入 A4 頁面。"""
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    enhanced = np.clip((gray.astype(np.float32) - 18.0) * 1.15, 0, 255).astype(np.uint8)
    enhanced[enhanced > 225] = 255
    buf = io.BytesIO()
    Image.fromarray(enhanced).save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f'<section class="exam-page clean-scan-page"><img src="data:image/jpeg;base64,{b64}"></section>'


# =====================================================================
# 2. 本地 Python 向量 SVG 與極簡 JSON → HTML 渲染器（0-Token 排版）
# =====================================================================

def _esc(text: Any) -> str:
    """跳脫 HTML 並把 `___` 轉成標準底線空格。"""
    s = html.escape(str(text or ""))
    return re.sub(r"_{3,}", '<span class="blank"></span>', s)


def build_pie_svg(title: str, slices: list[list[Any]]) -> str:
    """用 Python 程式生成純淨黑白向量圓形圖（不耗費任何 VLM SVG Token）。"""
    parsed = []
    numeric_sum = 0.0
    unknown_cnt = 0
    for item in slices:
        lbl = str(item[0])
        val = item[1]
        if isinstance(val, (int, float)):
            numeric_sum += float(val)
            parsed.append((lbl, float(val), f"{val:g}°"))
        else:
            unknown_cnt += 1
            parsed.append((lbl, None, str(val)))

    rem = max(10.0, 360.0 - numeric_sum) / max(1, unknown_cnt)
    cx, cy, r = 105, 105, 76
    cur = -90.0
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
        f'<svg viewBox="0 0 210 210" width="195" height="195" style="display:block;margin:0 auto;">'
        f'{"".join(paths)}{"".join(texts)}</svg></div>'
    )


def _crop_bbox_to_img_tag(hi_res_img: Image.Image, bbox: list[float], width_pct: int = 92) -> str:
    w, h = hi_res_img.size
    x0, y0, x1, y1 = bbox
    box = (max(0, int(x0 * w)), max(0, int(y0 * h)), min(w, int(x1 * w)), min(h, int(y1 * h)))
    if box[2] <= box[0] or box[3] <= box[1]:
        return ""
    uri = clean_cropped_figure(hi_res_img.crop(box))
    return f'<img src="{uri}" style="max-width:{width_pct}%;height:auto;display:block;margin:6px auto;">'


def render_compact_json_to_html(data: dict[str, Any], hi_res_img: Image.Image) -> str:
    """將極簡 JSON DSL 轉換為 1:1 印刷級 HTML 頁面。"""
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
            n_lines = int(b.get("n", 2))
            marks = f'<span style="white-space:nowrap;">{_esc(b.get("marks"))}</span>' if b.get("marks") else ""
            lbl = b.get("label", "")
            lines_html = "".join('<div class="write-line"></div>' for _ in range(max(1, n_lines)))
            parts.append(
                f'<div class="q-block">'
                f'<div style="display:flex;justify-content:space-between;gap:8px;">'
                f'<div>{_esc(lbl)}</div>{marks}</div>{lines_html}</div>'
            )

        elif t == "box":
            title_h = f'<div style="font-weight:700;margin-bottom:4px;">{_esc(b.get("title"))}</div>' if b.get("title") else ""
            fig_h = _crop_bbox_to_img_tag(hi_res_img, b["fig_bbox"]) if b.get("fig_bbox") else ""
            txt_h = f'<div>{_esc(b.get("text"))}</div>' if b.get("text") else ""
            parts.append(f'<div class="source-box">{title_h}{fig_h}{txt_h}</div>')

        elif t == "tbl":
            hdr = "".join(f"<th>{_esc(c)}</th>" for c in b.get("hdr", []))
            hdr_row = f"<tr>{hdr}</tr>" if hdr else ""
            rows_h = []
            for row in b.get("rows", []):
                tds = "".join(f'<td style="min-height:28px;">{_esc(c)}</td>' for c in row)
                rows_h.append(f"<tr>{tds}</tr>")
            parts.append(f'<table class="exam-tbl">{hdr_row}{"".join(rows_h)}</table>')

        elif t == "pie":
            parts.append(build_pie_svg(b.get("title", ""), b.get("slices", [])))

        elif t == "fig" and b.get("bbox"):
            img_tag = _crop_bbox_to_img_tag(hi_res_img, b["bbox"], int(b.get("w", 85)))
            cap = f'<div style="text-align:center;font-size:9.5pt;">{_esc(b.get("caption"))}</div>' if b.get("caption") else ""
            parts.append(f'<div class="q-block">{img_tag}{cap}</div>')

        elif t == "end":
            parts.append(f'<div class="end-paper">{_esc(b.get("text"))}</div>')

        elif t == "pg":
            parts.append(f'<div class="page-num">{_esc(b.get("text"))}</div>')

    parts.append("</section>")
    return "\n".join(parts)


# =====================================================================
# 3. 單頁智能路由與 DeepSeek 呼叫入口（供 backend/app.py 呼叫）
# =====================================================================

def _encode_for_vlm(rgb_arr: np.ndarray, max_side: int = 1200) -> str:
    """轉灰階＋縮放至 1200px JPEG，壓低 Vision Input Token 與傳輸延遲。"""
    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)
    im = Image.fromarray(gray)
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


async def process_single_page(
    sem: asyncio.Semaphore, page_idx: int, hi_res_img: Image.Image
) -> tuple[int, str | None]:
    """三路智能分流：0-Token 乾淨頁快車道 vs DeepSeek 極簡 JSON 重構。"""
    cleaned_arr = remove_color_ink_and_watermark(hi_res_img)

    # 若有掛載 ResNet34-UNet 且本頁幾乎沒有黑筆手寫 -> 0-Token 直接輸出乾淨掃描頁
    if LOCAL_ONLY_THRESHOLD > 0:
        mask = predict_unet_mask(cleaned_arr)
        if mask is not None:
            hw_ratio = float((mask > 0).mean())
            if hw_ratio < LOCAL_ONLY_THRESHOLD:
                return page_idx, render_clean_scan_to_html(cleaned_arr)

    vlm_b64 = _encode_for_vlm(cleaned_arr)

    async with sem:
        resp = await client.chat.completions.create(
            model="deepseek-flash",
            response_format={"type": "json_object"},
            temperature=0.1,
            max_tokens=4096,
            messages=[
                {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Extract page {page_idx} into compact exam JSON."},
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

    data = json.loads(resp.choices[0].message.content)
    if data.get("skip"):
        return page_idx, None

    page_html = render_compact_json_to_html(data, hi_res_img)
    return page_idx, page_html