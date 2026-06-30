FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libffi-dev && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
ENV PIP_PREFER_BINARY=1 PIP_NO_BUILD_ISOLATION=1 PIP_NO_CACHE_DIR=1
RUN pip install -r requirements.txt

COPY . .

RUN useradd -m appuser && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8095

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8095/api/health')" || exit 1

CMD ["gunicorn", "-w", "1", "-b", "0.0.0.0:8095", "--timeout", "120", "app:app"]
