FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HF_HOME=/app/.hf_cache \
    SENTENCE_TRANSFORMERS_HOME=/app/.hf_cache \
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
    mkdir -p /app/chatbot /app/hospital_api /app/.hf_cache; \
    cp -r "$SRC/chatbot/." /app/chatbot/; \
    cp -r "$SRC/hospital_api/." /app/hospital_api/; \
    rm -rf /tmp/buildctx /app/chatbot/tests /app/hospital_medibot.db; \
    python -m compileall -q /app/chatbot /app/hospital_api

# Install CPU-only PyTorch first to avoid multi-GB CUDA wheels in Vercel Container Registry
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch

RUN pip install --no-cache-dir -r /app/chatbot/requirements.txt \
    && python -m spacy download en_core_web_sm

# Pre-cache sentence embedding weights and train intent model into image layers
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')" \
    && python -m chatbot.training.train_intent \
    && chmod -R a+rX /app

EXPOSE 80

CMD ["sh", "-c", "exec uvicorn chatbot.app.main:app --host 0.0.0.0 --port ${PORT:-80} --proxy-headers --forwarded-allow-ips='*'"]
