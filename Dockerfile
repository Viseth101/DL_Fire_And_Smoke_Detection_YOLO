FROM python:3.11-slim

# Prevent Python from buffering stdout/stderr so logs appear in real-time
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    QT_QPA_PLATFORM=offscreen

WORKDIR /app

# Install minimal Linux system libraries required by OpenCV & ONNX Runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch first, so requirements.txt does not pull the multi-GB CUDA build.
# Keep torch/torchvision versions the same as in .github/workflows/ci.yml.
RUN pip install --no-cache-dir torch==2.16.0 torchvision==0.29.2 \
    --index-url https://download.pytorch.org/whl/cpu

# Install Python dependencies first (cached layer for fast rebuilds)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and the ONNX model (CPU inference picks ONNX; the .pt is not needed)
COPY src/ ./src/
COPY models/yolo26s_best.onnx ./models/
COPY deploy_detector.py .

# Default entrypoint runs the detector in headless server mode with alerts enabled
ENTRYPOINT ["python", "deploy_detector.py", "--no-gui", "--enable-alerts"]