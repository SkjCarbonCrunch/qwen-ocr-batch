#!/bin/bash
# run.sh – Setup environment, install deps, and run OCR

set -e  # stop on error

echo "📦 Installing system dependencies..."
apt-get update -qq && apt-get install -y poppler-utils > /dev/null

echo "🐍 Installing Python packages..."
pip install -q -r requirements.txt

echo "📁 Creating default directories if they don't exist..."
mkdir -p /input /output /ground_truth /boilerplate

echo "🚀 Starting OCR processing..."
python process.py \
    --input_dir /input \
    --output_dir /output \
    --ground_truth_dir /ground_truth

echo "✅ Done! Results are in /output"