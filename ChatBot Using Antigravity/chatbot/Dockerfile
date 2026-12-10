FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HF_HOME=/app/.hf_cache \
    SENTENCE_TRANSFORMERS_HOME=/app/.hf_cache \
    PORT=8001

WORKDIR /app

COPY chatbot/requirements.txt /app/chatbot/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r /app/chatbot/requirements.txt \
    && python -m spacy download en_core_web_sm

COPY chatbot /app/chatbot
COPY hospital_api /app/hospital_api

# Pre-cache SentenceTransformer weights and train intent bundle at image build time
RUN python -m compileall -q /app/chatbot /app/hospital_api \
    && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')" \
    && python -m chatbot.training.train_intent \
    && chmod -R a+rX /app

EXPOSE 8001

CMD ["sh", "-c", "exec uvicorn chatbot.app.main:app --host 0.0.0.0 --port ${PORT:-8001} --proxy-headers --forwarded-allow-ips='*'"]
