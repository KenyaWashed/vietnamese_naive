FROM python:3.11-slim

# Install system deps (including ffmpeg for some models)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Set workdir
WORKDIR /app

# Copy requirements and install deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Create a non-root user for safety
RUN useradd -m researcher
USER researcher

# Default command: run a quick sanity check
CMD ["python", "scripts/prepare_data.py", "--raw_dir", "data/raw", "--out_dir", "data/processed"]
