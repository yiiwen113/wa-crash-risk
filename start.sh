#!/bin/sh
# Start the local app on the first free loopback port.
set -eu
cd "$(dirname "$0")"
if [ -x .venv/bin/python ]; then
    interpreter=.venv/bin/python
else
    interpreter=python3
fi
port=$("$interpreter" - <<'PY'
import socket
with socket.socket() as sock:
    for port in range(8501, 8550):
        try:
            sock.bind(("127.0.0.1", port))
            print(port)
            break
        except OSError:
            continue
    else:
        raise SystemExit("No available local port between 8501 and 8549.")
PY
)
exec "$interpreter" -m streamlit run dashboard_ml/app.py --server.address 127.0.0.1 --server.port "$port" "$@"
