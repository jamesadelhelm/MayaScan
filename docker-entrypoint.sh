#!/bin/sh
# `app` starts the Streamlit app; anything else is passed to the mayascan command.
set -e
if [ "$1" = "app" ]; then
    shift
    cd /opt/mayascan
    exec streamlit run app.py --server.address=0.0.0.0 --server.port=8501 --server.headless=true "$@"
fi
exec mayascan "$@"
