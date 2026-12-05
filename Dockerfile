# CPU-only image: runs VidSearch without a GPU and without CUDA wheels.
FROM python:3.11-slim

# OpenCV runtime libraries (headless)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only torch first, so the CUDA wheels are never downloaded
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY . .
RUN pip install --no-cache-dir .

ENTRYPOINT ["vidsearch"]
