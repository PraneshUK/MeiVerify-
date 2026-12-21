FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DOCAUTH_HOST=0.0.0.0

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch wheels cleanly (PyPI deps + CPU torch/torchvision) to avoid multi-GB CUDA downloads
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.6.0+cpu \
    torchvision==0.21.0+cpu

COPY unified-platform/requirements.txt /app/unified-platform/requirements.txt
RUN sed 's/^opencv-python/opencv-python-headless/' /app/unified-platform/requirements.txt > /tmp/requirements-docker.txt \
    && pip install --no-cache-dir -r /tmp/requirements-docker.txt \
    && python -c "import cv2; assert hasattr(cv2, 'CascadeClassifier'), f'Bad cv2 build: {cv2.__version__}'; print('OpenCV verified:', cv2.__version__)" \
    && rm -f /tmp/requirements-docker.txt

COPY unified-platform /app/unified-platform
COPY DocAuth-master /app/DocAuth-master
COPY Document-Tampering-Detection-main /app/Document-Tampering-Detection-main
COPY docverify-main /app/docverify-main
COPY SynthScope-main /app/SynthScope-main
COPY Deepfake_detection_using_deep_learning-master /app/Deepfake_detection_using_deep_learning-master
COPY CompTrace-DCT /app/CompTrace-DCT

# Ensure SQLite ledger and generated sample assets are writable under non-root UID
RUN useradd -m -u 10001 appuser \
    && mkdir -p /app/unified-platform/data/samples \
    && chown -R appuser:appuser /app/unified-platform/data \
    && chmod -R 775 /app/unified-platform/data

USER appuser
WORKDIR /app/unified-platform
EXPOSE 7860

CMD ["sh", "-c", "PORT=${PORT:-7860} python run.py"]
