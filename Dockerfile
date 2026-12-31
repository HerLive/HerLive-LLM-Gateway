FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir .

EXPOSE 8080
ENV HERLIVE_GATEWAY_HOST=0.0.0.0
ENV HERLIVE_GATEWAY_PORT=8080

ENTRYPOINT ["herlive-gateway", "serve"]
