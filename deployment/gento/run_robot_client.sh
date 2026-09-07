#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STARVLA_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG="${GENTO_CONFIG:-${SCRIPT_DIR}/config/gento_insert_usb.yaml}"
GENTO_ROS_SETUP="${GENTO_ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
GENTO_MSGS_SETUP="${GENTO_MSGS_SETUP:-${STARVLA_ROOT}/../gento_ros2_packages/install/setup.bash}"
# Cartesian reset randomization needs the description workspace's URDF.  Keep
# this overrideable for installations where the ROS workspace lives elsewhere.
export MARVIN_WS="${MARVIN_WS:-${STARVLA_ROOT}/../gento_ros2_packages}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-27}"

if [[ -n "${GENTO_ROS_SETUP:-}" ]]; then
    if [[ ! -f "${GENTO_ROS_SETUP}" ]]; then
        echo "GENTO_ROS_SETUP not found: ${GENTO_ROS_SETUP}" >&2
        exit 2
    fi
    set +u
    # shellcheck source=/dev/null
    source "${GENTO_ROS_SETUP}"
    set -u
fi
if [[ -n "${GENTO_MSGS_SETUP:-}" ]]; then
    if [[ ! -f "${GENTO_MSGS_SETUP}" ]]; then
        echo "GENTO_MSGS_SETUP not found: ${GENTO_MSGS_SETUP}" >&2
        exit 2
    fi
    set +u
    # shellcheck source=/dev/null
    source "${GENTO_MSGS_SETUP}"
    set -u
fi

GENTO_PYTHON="${GENTO_PYTHON:-${STARVLA_ROOT}/.venv/bin/python}"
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
"${GENTO_PYTHON}" -c \
    'import cv2, msgpack, numpy, rclpy, websockets, yaml; import marvin_msgs.msg; import sensor_msgs.msg; import deployment.gento.eval'

cd "${STARVLA_ROOT}"
exec "${GENTO_PYTHON}" -m deployment.gento.eval -c "${CONFIG}" "$@"
