# Python AI Service Dockerfile for RingRift

FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    AI_SERVICE_PORT=8001

# Install compilers required by source-only networking dependencies.
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install the supported base runtime. Optional PyG native extensions remain in
# requirements-gnn.txt and are intentionally excluded from the default image.
RUN pip install --no-cache-dir torch==2.13.0 && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app/ ./app/
COPY scripts/check_playable_ladder.py ./scripts/check_playable_ladder.py
# app/_game_engine_legacy.py and app/ai/_neural_net_legacy.py are symlinks.
COPY archive/deprecated_ai/ ./archive/deprecated_ai/
# Compiled whole-turn win search. The service runs without it, only slower, so
# check here that it loads.
RUN python app/ai/native/build.py && \
    python -c "from app.ai.fast_turn_search import get_core; assert get_core()"
# Bot programs of the new ladder (RINGRIFT_NEW_LADDER, off by default).
RUN python app/ai/native/build_bots.py
RUN python -m scripts.check_playable_ladder --help && \
    python -c "from app.main import app; assert '/ai/move' in app.openapi()['paths']"

# Expose port (container-internal; host mapping is controlled by docker-compose)
EXPOSE 8001

# Health check – use the configured AI_SERVICE_PORT and httpx (already in requirements)
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import os, httpx; port = os.getenv('AI_SERVICE_PORT', '8001'); resp = httpx.get(f'http://localhost:{port}/health', timeout=2.0); raise SystemExit(0 if resp.status_code == 200 else 1)"

# Run the application (no hot-reload in containers; bind to AI_SERVICE_PORT)
# `exec` makes Uvicorn the main process, so it gets Docker's stop signal. Docker
# kills the container after 10 seconds, so moves have 5 seconds to finish first.
# The game server drops idle connections after 5 seconds. This side must keep them
# longer, or it can close one just as the next move is sent.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${AI_SERVICE_PORT} --timeout-graceful-shutdown 5 --timeout-keep-alive 75"]
