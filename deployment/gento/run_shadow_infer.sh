#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STARVLA_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG="${GENTO_CONFIG:-${SCRIPT_DIR}/config/gento_insert_usb.yaml}"
GENTO_ROS_SETUP="${GENTO_ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
GENTO_MSGS_SETUP="${GENTO_MSGS_SETUP:-${STARVLA_ROOT}/../gento_ros2_packages/install/setup.bash}"
GENTO_PYTHON="${GENTO_PYTHON:-${STARVLA_ROOT}/.venv/bin/python}"
export MARVIN_WS="${MARVIN_WS:-${STARVLA_ROOT}/../gento_ros2_packages}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-27}"

for SETUP_FILE in "${GENTO_ROS_SETUP}" "${GENTO_MSGS_SETUP}"; do
    if [[ ! -f "${SETUP_FILE}" ]]; then
        echo "ROS setup not found: ${SETUP_FILE}" >&2
        exit 2
    fi
    set +u
    # shellcheck source=/dev/null
    source "${SETUP_FILE}"
    set -u
done
if [[ ! -x "${GENTO_PYTHON}" ]]; then
    echo "Python environment not found: ${GENTO_PYTHON}" >&2
    echo "Run: bash deployment/setup_workstation_env.sh" >&2
    exit 2
fi
if [[ ! -f "${CONFIG}" ]]; then
    echo "Gento config not found: ${CONFIG}" >&2
    exit 2
fi

export PYTHONPATH="${STARVLA_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export NO_ALBUMENTATIONS_UPDATE=1
cd "${STARVLA_ROOT}"
exec "${GENTO_PYTHON}" -m deployment.gento.shadow_infer -c "${CONFIG}" "$@"
