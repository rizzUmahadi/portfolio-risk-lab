# One image, two entry points: the Streamlit app (default) and the API.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    RISKKIT_CACHE=/data/cache \
    RISKKIT_DB=/data/riskkit.db

WORKDIR /app
COPY requirements-lock.txt ./
RUN pip install -r requirements-lock.txt

COPY . .
RUN useradd --create-home riskkit && mkdir -p /data && chown riskkit /data
USER riskkit
VOLUME /data

EXPOSE 8501 8000
# No image-wide HEALTHCHECK: the app, the API and the monitor job are checked in
# different ways, so each service defines its own in docker-compose.yml.

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
