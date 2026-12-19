ARG BASE_IMAGE=python:3.10.14-slim-bookworm
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    MPLBACKEND=Agg \
    PIP_NO_CACHE_DIR=1 \
    HOME=/tmp \
    HF_HOME=/tmp/hf \
    MPLCONFIGDIR=/tmp/mpl \
    XDG_CACHE_HOME=/tmp/cache \
    TORCH_HOME=/tmp/torch \
    NUMBA_CACHE_DIR=/tmp/numba

WORKDIR /app

COPY requirements.txt requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock

COPY freshprice/ freshprice/
COPY scripts/ scripts/
COPY app/ app/
COPY tests/ tests/
COPY models/ models/
COPY results/ results/
COPY docs/ docs/
COPY .streamlit/ .streamlit/
COPY README.md entrypoint.sh ./

RUN python -c "from pathlib import Path; p = Path('/app/entrypoint.sh'); p.write_bytes(p.read_bytes().removeprefix(b'\xef\xbb\xbf').replace(b'\r\n', b'\n'))"

RUN chmod +x /app/entrypoint.sh \
    && /bin/sh -n /app/entrypoint.sh \
    && useradd -M -u 10001 -s /usr/sbin/nologin runner \
    && mkdir -p /data /out \
    && chown runner:runner /out

USER runner

EXPOSE 8501

ENTRYPOINT ["/bin/sh", "/app/entrypoint.sh"]
CMD ["demo"]
