FROM python:3.11-slim

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY . .

# Generate demo data
RUN python scripts/prepare_demo_data.py

# Expose ports
EXPOSE 8000 8501

# Default: run API
CMD ["python", "run.py", "--mode", "api"]
