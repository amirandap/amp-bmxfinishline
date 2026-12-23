# ── Stage 1: build the web UI ───────────────────────────────────────
FROM node:22-slim AS frontend

WORKDIR /ui
COPY app/frontend/package.json app/frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY app/frontend/ ./
RUN npm run build


# ── Stage 2: the app ────────────────────────────────────────────────
FROM python:3.13-slim

# CPU torch by default. PyPI's Linux build bundles CUDA and adds several GB.
# For an NVIDIA GPU, pass a CUDA index such as https://download.pytorch.org/whl/cu132
# and run the container with GPU access (`--gpus all`).
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

# ffmpeg reads live streams (RTMP/RTSP/SRT). OpenCV is headless and needs no X11/GL libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    YOLO_CONFIG_DIR=/models \
    YOLO_AUTOINSTALL=false \
    EASYOCR_MODULE_PATH=/models/easyocr

RUN pip install torch torchvision --index-url "$TORCH_INDEX"

# The last two commands leave a single, headless cv2; requirements/ml.txt explains why.
COPY requirements.txt ./
COPY requirements/ requirements/
RUN pip install -r requirements.txt -r requirements/postgres.txt \
    && pip uninstall -y opencv-python \
    && pip install --force-reinstall --no-deps opencv-python-headless

# Bake in the default models so the first race works without internet. a+rwX lets
# `docker run --user` / compose APP_UID use the folder too.
RUN mkdir -p /models/weights /models/easyocr \
    && cd /models/weights \
    && yolo settings weights_dir=/models/weights sync=False \
    && python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" \
    && python -c "import easyocr; easyocr.Reader(['en'], gpu=False, verbose=False)" \
    && chmod -R a+rwX /models

RUN useradd --uid 1000 --create-home finishline

WORKDIR /app
COPY . .
COPY --from=frontend /ui/dist app/frontend/dist
RUN mkdir -p data && chown finishline:finishline . data

USER finishline
VOLUME ["/app/data", "/models"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --start-interval=2s \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

# One worker only: running pipelines and WebSocket clients live in this process's memory.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
