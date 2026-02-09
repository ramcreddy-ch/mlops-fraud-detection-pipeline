FROM python:3.9-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY data/ ./data/
COPY configs/ ./configs/

ENV PYTHONPATH=/app

EXPOSE 8000

CMD ["uvicorn", "src.serving.server:app", "--host", "0.0.0.0", "--port", "8000"]
