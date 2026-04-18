FROM python:3.11-slim

# Set working directory inside container
WORKDIR /app

# Install system dependencies chromadb needs
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies first (Docker layer caching —
# if requirements.txt hasn't changed, this layer is reused, faster rebuilds)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app/ ./app/

# The chroma_db and pdfs directories are mounted as volumes at runtime,
# not baked into the image — so your data persists outside the container

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]