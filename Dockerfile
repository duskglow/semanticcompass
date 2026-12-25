# Multi-stage CPU-only production image (zero PyTorch, zero CUDA, zero NLTK)
FROM node:22-slim AS web-builder
WORKDIR /web
COPY web/package.json web/package-lock.json* ./
RUN npm ci || npm install
COPY web/ ./
RUN npm run build

FROM python:3.12-slim AS runtime
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    INDEX_DIR=/app/data/index \
    ONNX_DIR=/app/data/models/onnx \
    WEB_DIST_DIR=/app/web/dist

COPY pyproject.toml README.md ./
COPY src/ ./src/

# Install ONLY the lean CPU serving stack (onnxruntime + tokenizers + FastAPI)
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir ".[serve]"

# Copy prebuilt static frontend and offline-built non-generative artifacts
COPY --from=web-builder /web/dist ./web/dist
COPY data/index ./data/index
COPY data/models/onnx ./data/models/onnx

EXPOSE 8000
CMD ["uvicorn", "llm_writing_tools.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
