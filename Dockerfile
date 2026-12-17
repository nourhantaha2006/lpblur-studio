# Container image for the hosted copy of this app. Same app as running it
# locally, only the listen address and port are set for the host: the platform
# proxies to a port of its choosing, so the server binds 0.0.0.0 there.
# The defaults below are port 7860; on Render the LPBLUR_PORT environment
# variable is set to 10000 instead. Locally, with these variables unset,
# app.py still listens on 127.0.0.1:8770 exactly as before.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LPBLUR_HOST=0.0.0.0 \
    LPBLUR_PORT=7860 \
    LPBLUR_NO_BROWSER=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py README.md ./
COPY pipeline ./pipeline
COPY ui ./ui
COPY demo ./demo

RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

CMD ["python3", "app.py"]
