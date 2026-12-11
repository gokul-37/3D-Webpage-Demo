FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PORT=80

WORKDIR /app

# Support building whether context is repo root ("ChatBot Using Antigravity/...") or the app directory itself
COPY . /tmp/buildctx
RUN set -e; \
    if [ -d "/tmp/buildctx/ChatBot Using Antigravity/chatbot" ]; then \
      SRC="/tmp/buildctx/ChatBot Using Antigravity"; \
    elif [ -d "/tmp/buildctx/chatbot" ]; then \
      SRC="/tmp/buildctx"; \
    else \
      echo "Could not locate chatbot/ directory in build context" >&2; exit 1; \
    fi; \
    mkdir -p /app/chatbot/app/services /app/chatbot/data /app/chatbot/frontend /app/hospital_api; \
    cp "$SRC/chatbot/__init__.py" /app/chatbot/; \
    cp "$SRC/chatbot/app/__init__.py" /app/chatbot/app/; \
    cp "$SRC/chatbot/app/main.py" /app/chatbot/app/; \
    cp "$SRC/chatbot/app/config.py" /app/chatbot/app/; \
    cp "$SRC/chatbot/app/services/__init__.py" /app/chatbot/app/services/; \
    cp "$SRC/chatbot/app/services/program_policy.py" /app/chatbot/app/services/; \
    cp "$SRC/chatbot/data/program_policy.json" /app/chatbot/data/; \
    cp -r "$SRC/chatbot/frontend/." /app/chatbot/frontend/; \
    cp -r "$SRC/hospital_api/." /app/hospital_api/; \
    rm -rf /tmp/buildctx /app/hospital_medibot.db; \
    python -m compileall -q /app/chatbot /app/hospital_api

RUN pip install --no-cache-dir -r /app/hospital_api/requirements.txt \
    && chmod -R a+rX /app

EXPOSE 80

CMD ["sh", "-c", "exec uvicorn chatbot.app.main:app --host 0.0.0.0 --port ${PORT:-80} --proxy-headers --forwarded-allow-ips='*'"]
