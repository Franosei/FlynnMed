#!/bin/sh
set -eu

export DATA_BACKEND="${DATA_BACKEND:-sql}"

echo "Starting FlynnMed on port ${PORT:-8000}..."
exec uvicorn backend.api:app --host 0.0.0.0 --port "${PORT:-8000}"
