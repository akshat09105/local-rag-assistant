FROM python:3.11-slim
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY config.py ingest.py api.py ./
COPY rag rag
COPY data_public data_public
ENV DATA_DIR=/app/data_public
CMD ["sh", "-c", "python ingest.py && uvicorn api:app --host 0.0.0.0 --port 8000"]
