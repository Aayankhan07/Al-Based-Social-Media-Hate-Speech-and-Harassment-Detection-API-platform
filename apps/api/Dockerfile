FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN useradd -m -u 1000 appuser
COPY pyproject.toml alembic.ini ./
COPY moderation_api ./moderation_api
COPY scripts ./scripts
# WITH_IMAGE=1 adds torch (CPU), CLIP and easyocr for IMAGE_DETECTOR=clip, and bakes the
# easyocr Urdu/English models into the image so the container never downloads them at runtime.
ARG WITH_IMAGE=0
ENV EASYOCR_MODULE_PATH=/app/models/easyocr
RUN pip install .  && if [ "$WITH_IMAGE" = "1" ]; then       apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*       && pip install --extra-index-url https://download.pytorch.org/whl/cpu ".[image]"       && python -c "import easyocr; [easyocr.Reader(l, gpu=False, model_storage_directory='/app/models/easyocr') for l in (['en'], ['ur'])]" ;     fi  && mkdir -p /app/artifacts /app/models && chown -R appuser /app/artifacts /app/models
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
CMD ["sh", "-c", "python scripts/fetch_artifacts.py && alembic upgrade head && uvicorn moderation_api.main:app --host 0.0.0.0 --port 8000 --no-access-log"]
