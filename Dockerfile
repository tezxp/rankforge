# Serves a trained RankForge bundle with ONNX Runtime (CPU).
# Build after running the pipeline so ./artifacts exists:
#   python scripts/train_pipeline.py --tiny-smoke   (or full config)
#   docker build -t rankforge . && docker run -p 8000:8000 rankforge
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    RANKFORGE_ARTIFACTS=/app/artifacts RANKFORGE_PRECISION=int8

WORKDIR /app
COPY requirements.txt .
# CPU-only torch wheel keeps the image small; the API imports torch via shared modules
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
RUN pip install --no-cache-dir --no-deps -e .
COPY artifacts ./artifacts

EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "rankforge.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
