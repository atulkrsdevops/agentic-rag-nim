FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Build the index at image build time is avoided (needs API key); run it at
# container start instead. Default command drops into the interactive CLI.
CMD ["python", "-m", "src.app"]
