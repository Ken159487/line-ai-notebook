#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/opt/ai-notebook"
SERVICE_USER="ai-notebook"

if [[ "${EUID}" -ne 0 ]]; then
  echo "請使用 sudo 執行此腳本。"
  exit 1
fi

if ! id "${SERVICE_USER}" >/dev/null 2>&1; then
  useradd --system --home "${APP_DIR}" --shell /usr/sbin/nologin "${SERVICE_USER}"
fi

install -d -o "${SERVICE_USER}" -g "${SERVICE_USER}" "${APP_DIR}"
cp -a app deploy scripts pyproject.toml .env.example README.md "${APP_DIR}/"

python3 -m venv "${APP_DIR}/.venv"
"${APP_DIR}/.venv/bin/pip" install --upgrade pip
"${APP_DIR}/.venv/bin/pip" install "${APP_DIR}"

install -d -o "${SERVICE_USER}" -g "${SERVICE_USER}" "${APP_DIR}/data"
chown -R "${SERVICE_USER}:${SERVICE_USER}" "${APP_DIR}"

if [[ ! -f "${APP_DIR}/.env" ]]; then
  cp "${APP_DIR}/.env.example" "${APP_DIR}/.env"
  chown "${SERVICE_USER}:${SERVICE_USER}" "${APP_DIR}/.env"
  chmod 600 "${APP_DIR}/.env"
  echo "已建立 ${APP_DIR}/.env，請填入密鑰後再啟動服務。"
fi

install -m 0644 "${APP_DIR}/deploy/ai-notebook.service" /etc/systemd/system/
systemctl daemon-reload
echo "安裝完成。填好 ${APP_DIR}/.env 後執行："
echo "sudo systemctl enable --now ai-notebook"

