FROM python:3.12-slim

ENV MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1 \
    NUMBA_CACHE_DIR=/tmp/numba_cache

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY configs/ ./configs/
COPY src/ ./src/
COPY scripts/ ./scripts/
RUN pip install --no-cache-dir --no-deps . && mkdir -p /tmp/numba_cache

ENTRYPOINT ["python", "scripts/run_all.py"]
CMD ["--profile", "cluster_prod"]
