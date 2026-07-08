# One image, run twice by docker-compose (once as the API, once as the UI).
FROM python:3.12-slim

# System libraries EasyOCR/OpenCV and PyMuPDF need at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch + torchvision, installed TOGETHER from the same index so they
# are a matched pair. A mismatch (torch from here, torchvision from PyPI) causes
# "operator torchvision::nms does not exist" at import. Also keeps the image far
# smaller than the CUDA builds.
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Dependencies before code, so this layer is cached and not reinstalled on every
# code edit (torch + torchvision already satisfied above, so easyocr won't
# re-pull a mismatched torchvision from PyPI).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code.
COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY main.py evaluate.py ./

ENV PYTHONUNBUFFERED=1

EXPOSE 8000 8501

# Default command (the API); docker-compose overrides it for the UI service.
CMD ["uvicorn", "backend.api.main:app", "--host", "0.0.0.0", "--port", "8000"]