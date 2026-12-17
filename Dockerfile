FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY recsys ./recsys
COPY scripts ./scripts
COPY eval ./eval
COPY data/movies.csv ./data/movies.csv

RUN useradd --create-home --uid 10001 app && mkdir -p /app/var && chown app /app/var
USER app

EXPOSE 8000
CMD ["uvicorn", "--factory", "recsys.api.app:create_app", "--host", "0.0.0.0", "--port", "8000"]
