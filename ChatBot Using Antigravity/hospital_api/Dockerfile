FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PORT=8000

WORKDIR /app

COPY hospital_api/requirements.txt /app/hospital_api/requirements.txt
RUN pip install --no-cache-dir -r /app/hospital_api/requirements.txt

COPY hospital_api /app/hospital_api
COPY chatbot/app/config.py /app/chatbot/app/config.py
COPY chatbot/app/services/program_policy.py /app/chatbot/app/services/program_policy.py
COPY chatbot/data/program_policy.json /app/chatbot/data/program_policy.json
COPY chatbot/__init__.py /app/chatbot/__init__.py
COPY chatbot/app/__init__.py /app/chatbot/app/__init__.py
COPY chatbot/app/services/__init__.py /app/chatbot/app/services/__init__.py

EXPOSE 8000

CMD ["sh", "-c", "exec uvicorn hospital_api.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
