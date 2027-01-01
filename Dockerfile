FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir .

EXPOSE 8080
ENV HERLIVE_GATEWAY_HOST=0.0.0.0 \
    HERLIVE_GATEWAY_PORT=8080 \
    PYTHONUNBUFFERED=1

STOPSIGNAL SIGTERM

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import os, urllib.request; p=os.environ.get('HERLIVE_GATEWAY_PORT','8080'); urllib.request.urlopen(f'http://127.0.0.1:{p}/health', timeout=3)" || exit 1

ENTRYPOINT ["herlive-gateway", "serve"]
