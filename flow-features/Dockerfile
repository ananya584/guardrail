FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
ENV PIP_PREFER_BINARY=1 PIP_NO_BUILD_ISOLATION=1 PIP_NO_CACHE_DIR=1
RUN pip install -r requirements.txt

COPY app.py .
COPY features.py .

EXPOSE 8098

CMD ["gunicorn", "-w", "1", "-b", "0.0.0.0:8098", "--timeout", "30", "app:app"]
