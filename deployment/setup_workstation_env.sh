#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STARVLA_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
UV_BIN="${UV_BIN:-$(command -v uv || true)}"
PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python3.12}"
VENV_DIR="${VENV_DIR:-${STARVLA_ROOT}/.venv}"

if [[ -z "${UV_BIN}" ]]; then
    echo "uv was not found on PATH" >&2
    exit 2
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "Python 3.12 was not found: ${PYTHON_BIN}" >&2
    exit 2
fi

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    "${UV_BIN}" venv --python "${PYTHON_BIN}" --system-site-packages "${VENV_DIR}"
fi

"${UV_BIN}" pip install --python "${VENV_DIR}/bin/python" \
    torch==2.7.1 torchvision==0.22.1 \
    --index https://download.pytorch.org/whl/cu128
"${UV_BIN}" pip install --python "${VENV_DIR}/bin/python" \
    -r "${SCRIPT_DIR}/requirements-workstation.txt"

echo "Workstation environment ready: ${VENV_DIR}"
echo "ROS remains provided by /opt/ros/jazzy and the local gento_ros2_packages workspace."
