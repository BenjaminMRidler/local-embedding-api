FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /app/models /app/logs

EXPOSE 8000

ENV PYTHONUNBUFFERED=1
ENV EMBEDDING_PRESET=multilingual-e5-small
ENV EMBEDDING_DEVICE=cpu
ENV EMBEDDING_HOST=0.0.0.0
ENV EMBEDDING_PORT=8000
ENV EMBEDDING_MODEL_CACHE_DIR=/app/models
ENV EMBEDDING_LOG_LEVEL=INFO
ENV EMBEDDING_REQUIRE_AUTH=false

CMD ["python", "serve.py"]
