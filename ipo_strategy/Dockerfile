FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8050

COPY ipo_strategy/requirements.txt /app/ipo_strategy/requirements.txt
RUN pip install --no-cache-dir -r /app/ipo_strategy/requirements.txt

COPY ipo_strategy /app/ipo_strategy

EXPOSE 8050

CMD ["sh", "-c", "uvicorn ipo_strategy.web:app --host 0.0.0.0 --port ${PORT:-8050}"]
