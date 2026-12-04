FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN useradd -m -u 1000 appuser
COPY pyproject.toml alembic.ini ./
COPY moderation_api ./moderation_api
COPY scripts ./scripts
RUN pip install . && mkdir -p /app/artifacts && chown appuser /app/artifacts
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
CMD ["sh", "-c", "python scripts/fetch_artifacts.py && alembic upgrade head && uvicorn moderation_api.main:app --host 0.0.0.0 --port 8000"]
