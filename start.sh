#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -d "ambos_backend/venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv ambos_backend/venv
fi

echo "Installing dependencies..."
./ambos_backend/venv/bin/pip install -e ./ambos_backend -q

echo "Starting AMOS backend..."
./ambos_backend/venv/bin/python -m uvicorn ambos_backend.main:app --host 127.0.0.1 --port 8000 &

# Wait for server health check
echo "Waiting for server health check..."
for i in {1..30}; do
    if curl -s http://127.0.0.1:8000/health > /dev/null 2>&1; then
        echo "Server is healthy."
        echo "Opening UI..."
        if command -v xdg-open &> /dev/null; then
            xdg-open http://127.0.0.1:8000
        elif command -v open &> /dev/null; then
            open http://127.0.0.1:8000
        else
            echo "Server running at http://127.0.0.1:8000"
        fi
        exit 0
    fi
    sleep 1
done

echo "Server failed to start"