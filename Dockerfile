# ForgeML Production CPU Container (Control Plane + Serving API + Tabular/Data/HPO)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FORGEML_HOST=0.0.0.0 \
    FORGEML_PORT=5000 \
    FORGEML_PROD_DIR=/app/prod \
    FORGEML_ARTIFACTS_DIR=/app/artifacts \
    FORGEML_MONITORING_DIR=/app/artifacts/monitoring \
    FORGEML_TRACKING_URI=sqlite:////app/mlflow.db

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY pipelines ./pipelines
COPY configs/base.yaml ./configs/base.yaml
COPY configs/templates ./configs/templates

RUN pip install --upgrade pip \
    && pip install -e ".[serving,tabular,data,hpo,cloud]" \
    && mkdir -p /app/prod /app/artifacts/monitoring /app/data/raw /app/configs/runs

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:5000/health || exit 1

CMD ["sh", "-c", "forgeml ui --prod-dir ${FORGEML_PROD_DIR} --tracking-uri ${FORGEML_TRACKING_URI} --host ${FORGEML_HOST} --port ${FORGEML_PORT}"]
