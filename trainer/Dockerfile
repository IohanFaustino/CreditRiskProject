FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

# ── build-time labels ────────────────────────────────────────────────────────
LABEL org.opencontainers.image.description="Credit-risk ML trainer — CUDA 12.4 + Python 3.12"
LABEL org.opencontainers.image.base.name="nvidia/cuda:12.4.1-runtime-ubuntu22.04"

# ── environment ──────────────────────────────────────────────────────────────
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app

# ── system deps + Python 3.12 from deadsnakes PPA ────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common \
        curl \
        ca-certificates \
        build-essential && \
    add-apt-repository ppa:deadsnakes/ppa && \
    apt-get update && apt-get install -y --no-install-recommends \
        python3.12 \
        python3.12-dev \
        python3.12-venv && \
    curl -sS https://bootstrap.pypa.io/get-pip.py | python3.12 && \
    # Make python3.12 the default python/python3
    update-alternatives --install /usr/bin/python  python  /usr/bin/python3.12 1 && \
    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1 && \
    # Clean up apt caches to keep layer lean
    apt-get purge -y software-properties-common && \
    apt-get autoremove -y && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Python dependencies (own layer — cached until requirements change) ────────
COPY trainer/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── entrypoint ───────────────────────────────────────────────────────────────
COPY trainer/entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

# ── application source ────────────────────────────────────────────────────────
COPY src/ /app/src/
COPY scripts/ /app/scripts/

# ── non-root user ─────────────────────────────────────────────────────────────
RUN groupadd --gid 1001 trainer && \
    useradd  --uid 1001 --gid trainer --shell /bin/bash --create-home trainer && \
    chown -R trainer:trainer /app
USER trainer

# ── health / runtime ──────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import src; print('ok')" || exit 1

ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["python", "-m", "src.pipeline"]
