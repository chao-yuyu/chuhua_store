#!/bin/bash

echo "Starting Chunghwa Telecom Customer Service API..."

# Initialize conda
source ~/anaconda3/etc/profile.d/conda.sh

# Activate conda environment
echo "Activating conda environment 'wt'..."
conda activate wt

# Check if Ollama is running
if ! pgrep -f "ollama serve" > /dev/null; then
    echo "Starting Ollama service..."
    ollama serve &
    sleep 5
fi

# Check if BGE-M3 model is available
if ! ollama list | grep -q "bge-m3"; then
    echo "Pulling BGE-M3 model..."
    ollama pull bge-m3
fi

echo "Starting FastAPI server in conda environment 'wt'..."
python main.py
