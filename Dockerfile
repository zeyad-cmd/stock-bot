FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN mkdir -p /data

ENV PYTHONUNBUFFERED=1
ENV BOT_DATA_DIR=/data
ENV DASH_HOST=0.0.0.0
ENV PORT=8000

EXPOSE 8000
CMD ["python", "MultiBot.py"]