#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_NAME="multibot"
RUN_USER="${SUDO_USER:-$USER}"

echo "=== Setting up MultiBot in ${APP_DIR} for user ${RUN_USER} ==="

sudo apt-get update -y
sudo apt-get install -y python3 python3-venv python3-pip

cd "${APP_DIR}"

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi

".venv/bin/pip" install --upgrade pip
".venv/bin/pip" install ccxt pandas numpy

# Ensure dashboard stays bound to localhost only (use SSH port forwarding to view)
if [ -f "MultiBot.py" ]; then
  sed -i 's/^DASH_HOST = .*/DASH_HOST = "127.0.0.1"/' MultiBot.py
fi

SERVICE_FILE="/etc/systemd/system/${SERVICE_NAME}.service"
sudo tee "${SERVICE_FILE}" > /dev/null <<EOF
[Unit]
Description=MultiBot Crypto Paper/Live Trading Service
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${RUN_USER}
WorkingDirectory=${APP_DIR}
ExecStart=${APP_DIR}/.venv/bin/python ${APP_DIR}/MultiBot.py
Restart=always
RestartSec=10
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable "${SERVICE_NAME}.service"
sudo systemctl restart "${SERVICE_NAME}.service"

echo ""
echo "Done! Service status:"
sudo systemctl status "${SERVICE_NAME}.service" --no-pager || true
echo ""
echo "To view the dashboard from your PC, run:"
echo "  ssh -L 8000:localhost:8000 ${RUN_USER}@<YOUR_SERVER_IP>"
echo "Then open http://localhost:8000 in your browser."