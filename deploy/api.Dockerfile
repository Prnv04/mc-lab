FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app/src MPLCONFIGDIR=/tmp/mpl MCLAB_DATA_DIR=/data
WORKDIR /app
COPY requirements.txt requirements-server.txt ./
RUN pip install --no-cache-dir -r requirements-server.txt
COPY config config
COPY data/universe data/universe
COPY results results
COPY src src
RUN useradd --uid 10001 --create-home app && mkdir -p /data logs && chown app:app /data logs
USER app
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=4 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=8)"]
CMD ["python", "-m", "mclab.api", "--host", "0.0.0.0"]
