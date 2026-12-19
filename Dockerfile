FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# docker build --build-arg WITH_TRANSFORMER=true .   (needs models/distilbert_sentiment)
ARG WITH_TRANSFORMER=false
RUN if [ "$WITH_TRANSFORMER" = "true" ]; then \
      pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
      pip install --no-cache-dir "transformers>=4.46"; \
    fi

# Code and models stay owned by root, so the running process cannot modify them.
COPY src/ src/
COPY models/ models/

RUN useradd --create-home --uid 10001 appuser
USER 10001

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
