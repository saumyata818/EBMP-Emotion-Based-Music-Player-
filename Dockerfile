# Base image
FROM python:3.10-slim

# Install OS dependencies
RUN apt-get update && apt-get install -y \
    python3-tk \
    ffmpeg \
    libgl1 \
    libsm6 \
    libxext6 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set working directory
WORKDIR /app/src

# Copy requirements first (for caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# Expose port
EXPOSE 5000

# Run the app
CMD ["python3","main.py"]
