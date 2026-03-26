FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV TELEGRAM_BOT_TOKEN=""
ENV MODEL_PATH="spam_detection_model.joblib"

CMD ["python", "-u", "telegram_bot.py"]

