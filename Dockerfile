# Base Python image
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# System dependencies (needed for torch, pillow)
RUN apt-get update && apt-get install -y \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first
COPY requirements.txt .

# 🔥 Increase pip timeout & retries (IMPORTANT)
RUN pip install --upgrade pip && \
    pip install --no-cache-dir --default-timeout=1000 --retries 10 -r requirements.txt

# Copy project files
COPY . .

EXPOSE 8000

# ✅ Correct FastAPI entrypoint
CMD ["uvicorn", "deployment.fastapi_deployment:app", "--host", "0.0.0.0", "--port", "8000"]
