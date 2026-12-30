FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    EMOTIX_ENV=production \
    EMOTIX_DEBUG=false \
    EMOTIX_DEMO_FALLBACK=false \
    EMOTIX_MODEL_PATH=/app/models/emotix_cnn.keras \
    PORT=5000

# System libraries required by TensorFlow and headless OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-prod.txt .
RUN pip install --upgrade pip && pip install -r requirements-prod.txt

COPY app.py pyproject.toml ./
COPY src/ ./src/
COPY templates/ ./templates/
COPY static/ ./static/
COPY scripts/fetch_model.py ./scripts/fetch_model.py
RUN mkdir -p /app/models /app/data

# Non-root runtime user
RUN groupadd --gid 10001 emotix \
    && useradd --uid 10001 --gid 10001 --shell /usr/sbin/nologin --create-home emotix \
    && chown -R emotix:emotix /app

USER emotix

EXPOSE 5000

CMD ["sh", "-c", "python scripts/fetch_model.py && exec gunicorn --bind 0.0.0.0:${PORT:-5000} --workers 1 --threads 4 --timeout 120 --access-logfile - --error-logfile - app:app"]
