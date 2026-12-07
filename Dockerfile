FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# 保留 WeasyPrint、OpenCV 系統依賴 + 新增 Playwright Chromium 與港版字型
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpango-1.0-0 \
    libpangoft2-1.0-0 \
    libharfbuzz0b \
    libcairo2 \
    libgdk-pixbuf-2.0-0 \
    libffi-dev \
    shared-mime-info \
    libgl1 \
    libglib2.0-0 \
    fonts-liberation \
    fonts-noto-cjk \
    libnss3 libnspr4 libatk1.0-0 libatk-bridge2.0-0 \
    libcups2 libdrm2 libxkbcommon0 libxcomposite1 \
    libxdamage1 libxfixes3 libxrandr2 libgbm1 libasound2 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && \
    pip install -r /app/requirements.txt && \
    playwright install chromium
    
RUN apt-get update && apt-get install -y --no-install-recommends \
    fonts-noto-cjk fonts-liberation \
    && rm -rf /var/lib/apt/lists/*

COPY backend /app/backend

EXPOSE 8000

# 這裡請換成 `git show HEAD:Dockerfile | tail -n 10` 看到的原本 CMD
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]