#!/usr/bin/env bash
set -euo pipefail

IFACE="${1:-vcan0}"

echo "[1/3] Loading Linux vcan kernel module..."
sudo modprobe vcan

if ip link show "$IFACE" >/dev/null 2>&1; then
    echo "[2/3] Interface $IFACE already exists."
else
    echo "[2/3] Creating virtual CAN interface $IFACE..."
    sudo ip link add dev "$IFACE" type vcan
fi

echo "[3/3] Bringing $IFACE up..."
sudo ip link set up "$IFACE"
ip -details link show "$IFACE"
echo "Done. $IFACE is ready."
