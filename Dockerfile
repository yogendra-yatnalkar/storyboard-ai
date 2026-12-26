# Container image for Storyboard AI Studio on Google Cloud Run
FROM python:3.11-slim

# Install system dependencies including ffmpeg for video assembly,
# Chromium for sandboxed Playwright HTML5 Canvas 2D LivelinessAgent rendering,
# and Noto / DejaVu fonts so Hindi/Marathi Devanagari & global Unicode subtitles render crisply
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    chromium \
    fontconfig \
    fonts-noto-core \
    fonts-noto-extra \
    fonts-dejavu-core \
    libsm6 \
    libxext6 \
    libgl1 \
    libglib2.0-0 \
    curl \
    && fc-cache -fv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application codebase
COPY . .

# Cloud Run expects the application to listen on the port specified by $PORT (defaults to 8080)
ENV PORT=8080
ENV HOST=0.0.0.0
ENV PYTHONUNBUFFERED=1
ENV CHROME_PATH=/usr/bin/chromium
ENV PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH=/usr/bin/chromium

EXPOSE 8080

CMD ["python", "run_ui.py"]
