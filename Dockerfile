FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY deployment/model_bundle ./deployment/model_bundle

ENV MODEL_BUNDLE_DIR=/app/deployment/model_bundle

CMD ["uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "8080"]
