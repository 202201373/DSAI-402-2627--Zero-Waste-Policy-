#!/bin/sh
# Modes: evaluate (default) | demo | test | example
set -e
cd /app
MODE="${1:-evaluate}"
[ $# -gt 0 ] && shift
case "$MODE" in
  evaluate) exec python scripts/evaluate.py "$@" ;;
  demo)     exec streamlit run app/streamlit_app.py --server.port 8501 --server.address 0.0.0.0 \
                 --server.headless true --browser.gatherUsageStats false "$@" ;;
  test)     exec python -m pytest -q tests "$@" ;;
  *)        exec "$MODE" "$@" ;;
esac
