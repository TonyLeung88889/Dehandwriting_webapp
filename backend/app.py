from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, BackgroundTasks
from fastapi.responses import FileResponse
from playwright.async_api import async_playwright
import tempfile, os
from .pipeline_engine import process_single_page, BASE_CSS
import pypdfium2 as pdfium
import asyncio
from fastapi.responses import HTMLResponse

browser_ctx = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    pw = await async_playwright().start()
    browser_ctx["pw"] = pw
    browser_ctx["browser"] = await pw.chromium.launch()
    yield
    await browser_ctx["browser"].close()
    await pw.stop()

app = FastAPI(lifespan=lifespan)

@app.post("/api/reconstruct")
async def reconstruct_exam(file: UploadFile):
    pdf_bytes = await file.read()
    doc = pdfium.PdfDocument(pdf_bytes)
    pages = [doc[i].render(scale=3).to_pil() for i in range(len(doc))]
    doc.close()

    sem = asyncio.Semaphore(10)
    results = await asyncio.gather(*[
        process_single_page(sem, idx + 1, img) for idx, img in enumerate(pages)
    ])
    sections = [h for _, h in sorted(results) if h]
    full_html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{BASE_CSS}</style></head><body>{''.join(sections)}</body></html>"

    out_path = os.path.join(tempfile.gettempdir(), f"clean_{file.filename}")
    tab = await browser_ctx["browser"].new_page()
    try:
        await tab.set_content(full_html, wait_until="load")
        await tab.evaluate("""() => {
        const MAX_H = 945;
        document.querySelectorAll('.exam-page').forEach(sec => {
            if (sec.scrollHeight > MAX_H) {
            sec.style.zoom = Math.max(0.72, MAX_H / sec.scrollHeight).toFixed(3);
            }
        });
        }""")
        await tab.pdf(path=out_path, format="A4", print_background=True, prefer_css_page_size=True)
    finally:
        await tab.close()

    return FileResponse(out_path, media_type="application/pdf", filename=f"clean_{file.filename}")

@app.get("/", response_class=HTMLResponse)
async def index():
    return """<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <title>ExamClean AI — 試卷去手寫語意重構</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 520px; margin: 80px auto; padding: 0 20px; text-align: center; }
    .box { border: 2px dashed #cbd5e1; border-radius: 12px; padding: 36px 24px; margin: 24px 0; }
    button { background: #111827; color: #fff; border: none; padding: 12px 28px; border-radius: 8px; font-size: 16px; cursor: pointer; }
    button:disabled { opacity: 0.5; cursor: wait; }
    #status { margin-top: 16px; color: #475569; }
  </style>
</head>
<body>
  <h2>ExamClean AI 試卷去手寫重構</h2>
  <div class="box">
    <input type="file" id="pdf" accept="application/pdf"><br><br>
    <button id="btn" onclick="upload()">開始去手寫並重構 PDF</button>
    <div id="status"></div>
  </div>
  <script>
    async function upload() {
      const f = document.getElementById('pdf').files[0];
      if (!f) return alert('請先選擇 PDF 檔案');
      const btn = document.getElementById('btn');
      const status = document.getElementById('status');
      btn.disabled = true;
      status.textContent = '處理中，請稍候（視頁數約 15–40 秒）...';
      try {
        const fd = new FormData();
        fd.append('file', f);
        const res = await fetch('/api/reconstruct', { method: 'POST', body: fd });
        if (!res.ok) throw new Error('HTTP ' + res.status);
        const blob = await res.blob();
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = 'clean_' + f.name;
        a.click();
        status.textContent = '完成！已開始下載。';
      } catch (e) {
        status.textContent = '處理失敗：' + e.message;
      } finally {
        btn.disabled = false;
      }
    }
  </script>
</body>
</html>"""