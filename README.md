# ExamClean AI — 試卷去手寫與語意重構網站 (Vision-to-Code Web App)

專為香港中小學及 HKDSE 掃描試卷設計的全端網頁工具，結合 **DocLayout-YOLO 版面偵測**、**v0.4/v0.6 ResNet34-UNet 圖表清黑筆**、**Google Cloud Model Garden DeepSeek-V4.1-Flash（語意重構＋左右視覺校對 Critic）** 與 **WeasyPrint 向量 A4 PDF 渲染**。

## 1. 在 Mac mini M4 本機啟動

1. 確認已登入 Google Cloud Application Default Credentials（用於呼叫 Vertex AI Model Garden DeepSeek）：
   ```bash
   gcloud auth application-default login
   gcloud config set project dehandwriting-515403
   ```
2. （可選）把訓練好的 UNet 權重放到 `models/best_seg_unet.pt`（或 `models/best_seg_unet_v6.pt`），用來清除印刷圖表內的黑筆手寫／圓圈。
3. 一鍵安裝並啟動網站：
   ```bash
   chmod +x start_mac.sh
   ./start_mac.sh
   ```
4. 打開瀏覽器前往 `http://localhost:8000` 即可拖放上傳 PDF 或圖片！

## 2. 在 Google Colab 啟動公開網址（免本機安裝）

```bash
!unzip -o /content/drive/MyDrive/Coding/dehandwriting/dehandwriting_webapp.zip -d /content/dehandwriting_webapp
!apt-get -qq install -y fonts-liberation fonts-noto-cjk libpango-1.0-0 libpangoft2-1.0-0 libcairo2
!pip -q install fastapi uvicorn python-multipart weasyprint doclayout-yolo huggingface_hub openai google-auth pymupdf
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared
```

啟動伺服器並建立免費暫時 HTTPS 網址：
```python
import subprocess, time, os
os.environ["GCP_PROJECT_ID"] = "dehandwriting-515403"
os.environ["UNET_CHECKPOINT"] = "/content/drive/MyDrive/Coding/dehandwriting/runs/seg_v4/best_seg_unet.pt"
subprocess.Popen(["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"], cwd="/content/dehandwriting_webapp")
time.sleep(3)
!cloudflared tunnel --url http://localhost:8000
```
