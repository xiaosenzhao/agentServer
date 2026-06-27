#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Auto-install dependencies if venv doesn't exist
if [ ! -d ".venv" ]; then
    echo "First run — installing dependencies..."
    if command -v uv &>/dev/null; then
        uv sync
    else
        python3 -m venv .venv
        .venv/bin/pip install -e .
    fi
fi

# Check .env
if [ ! -f ".env" ]; then
    echo "Warning: .env not found. Copy .env.example to .env and fill in your API keys."
    exit 1
fi

usage() {
    echo "Usage: ./start.sh [cli|tui|server]"
    echo ""
    echo "  cli     Interactive terminal chat (default)"
    echo "  tui     TUI debug client with split panels"
    echo "  server  Start FastAPI server on port 8000"
}

MODE="${1:-cli}"

case "$MODE" in
    cli)
        echo "Starting CLI chat..."
        .venv/bin/python cli.py --user "${2:-default}" --session "${3:-default}"
        ;;
    tui)
        echo "Starting TUI debug client..."
        .venv/bin/python tui.py --user "${2:-default}" --session "${3:-default}"
        ;;
    server)
        echo "Starting API server..."
        .venv/bin/python server.py
        ;;
    -h|--help|help)
        usage
        ;;
    *)
        echo "Unknown mode: $MODE"
        usage
        exit 1
        ;;
esac
