#!/usr/bin/env bash
set -euo pipefail
DIR=$(cd "$(dirname "$0")" && pwd)
DATA=${DATA:-$HOME/vega/futures/data}
test -d "$DATA/index"
python3 -m venv "$DIR/.venv"
"$DIR/.venv/bin/pip" install -q -r "$DIR/requirements.txt"
sudo tee /etc/systemd/system/gap-model.service >/dev/null <<UNIT
[Unit]
Description=gap-model paper run
After=network-online.target
Wants=network-online.target

[Service]
User=$USER
WorkingDirectory=$DIR
ExecStart=$DIR/.venv/bin/python -u runner.py --data $DATA --hours 24
Restart=on-failure
RestartSec=60
Nice=10
CPUQuota=50%
MemoryMax=3G

[Install]
WantedBy=multi-user.target
UNIT
command -v restorecon >/dev/null && sudo restorecon /etc/systemd/system/gap-model.service
sudo systemctl daemon-reload
sudo systemctl enable --now gap-model
systemctl --no-pager status gap-model
