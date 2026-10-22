# Hosted Raasta (task E5): one container serving the API (and the web app once built) over precomputed runs.
# Serving dependencies plus what an uploaded video needs on a CPU: ONNX Runtime (the RF-DETR and DINOv2 exports),
# PyTorch (EgoBlur's face and plate blur), OpenCV and ffmpeg. The API process itself imports no model library
# (tests/unit/test_no_detector_imports.py).
# Build after `raasta api pack --corridor <id> --out serve/data`; see docs/runbook_hosting.md.
FROM python:3.11-slim AS app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir "uv==0.11.28"
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY tests/fixtures ./tests/fixtures
RUN uv sync --frozen --no-dev --extra api --extra video \
    && rm -rf /root/.cache
COPY configs ./configs
COPY metrics ./metrics
COPY serve/data ./data
# The web app's build output goes to /app/web/dist (Track F); the API serves it when present.
COPY web ./web
RUN useradd --create-home --uid 10001 raasta && chown -R raasta /app
USER raasta
ENV RAASTA_DATA_DIR=/app/data RAASTA_CONFIG_DIR=/app/configs RAASTA_METRICS_DIR=/app/metrics \
    RAASTA_STATIC_DIR=/app/web/dist RAASTA_ENV=hosted
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["/app/.venv/bin/raasta", "api", "serve", "--host", "0.0.0.0", "--port", "8000"]
