FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --upgrade pip && pip install .

# Non-root runtime user
RUN useradd --create-home --uid 10001 appuser
COPY config ./config
COPY app ./app
COPY scripts ./scripts
RUN mkdir -p /app/artifacts /app/reports && chown -R appuser:appuser /app
USER appuser

# Default: show help. Override to train/predict, e.g.:
#   docker build -t house-price .
#   docker run --rm -v $PWD/data:/app/data house-price \
#       python -m house_price.train --config config/default.yaml
CMD ["python", "-m", "house_price.predict", "--help"]
