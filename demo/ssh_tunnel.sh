#!/bin/bash
set -euo pipefail

# Usage:
#   bash demo/ssh_tunnel.sh <user> <server_host> [local_port] [remote_port]
#
# Example:
#   bash demo/ssh_tunnel.sh lifu 1.2.3.4 8000 8000

if [ $# -lt 2 ]; then
  echo "Usage: bash demo/ssh_tunnel.sh <user> <server_host> [local_port] [remote_port]"
  exit 1
fi

USER_NAME="$1"
SERVER_HOST="$2"
LOCAL_PORT="${3:-8000}"
REMOTE_PORT="${4:-8000}"

echo "Forwarding localhost:${LOCAL_PORT} -> ${SERVER_HOST}:localhost:${REMOTE_PORT}"
echo "Open: http://localhost:${LOCAL_PORT}/"

ssh -L "${LOCAL_PORT}:localhost:${REMOTE_PORT}" "${USER_NAME}@${SERVER_HOST}"
