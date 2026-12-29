FROM python:3.12-slim

# libsndfile is needed by soundfile to read audio on Linux
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY src/ src/
COPY app/ app/

# the model isn't baked into the image: mount the models/ folder when running the container
ENV MODEL_DIR=/app/models/whisper-small-hi-ct2-int8 \
    PROCESSOR_DIR=/app/models/whisper-small-hi \
    TRANSFORMERS_VERBOSITY=error

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
