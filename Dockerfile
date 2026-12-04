FROM python:3.12.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

RUN groupadd --gid 10001 bondforge \
    && useradd --uid 10001 --gid 10001 --create-home --shell /bin/bash bondforge

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY tests/ ./tests/
COPY data/ ./data/
COPY bench/ ./bench/

RUN chown -R bondforge:bondforge /app

USER bondforge

ARG RUN_TESTS=false
RUN if [ "$RUN_TESTS" = "true" ]; then pytest -q; fi

CMD ["python", "-m", "bondforge.cli", "run"]
