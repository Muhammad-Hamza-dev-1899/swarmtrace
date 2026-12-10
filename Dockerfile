# SwarmTrace dashboard image: python:3.11-slim, non-root, demo data generated on first start.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

RUN useradd --create-home --uid 1000 --shell /usr/sbin/nologin swarm
WORKDIR /app

# Install dependencies and the package first so source edits keep the layer cache warm.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

COPY config ./config
COPY dashboard ./dashboard
COPY .streamlit ./.streamlit
RUN mkdir -p data out && chown -R swarm:swarm /app

USER swarm
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import sys, urllib.request; r = urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4); sys.exit(0 if r.status == 200 else 1)"

# Generate the seed-42 demo data if it is missing, then serve the dashboard.
CMD ["sh", "-c", "[ -f data/demo/accounts.csv ] || swarmtrace generate --seed 42 --out data/demo; exec streamlit run dashboard/app.py --server.address=0.0.0.0 --server.port=8501 --server.headless=true"]
