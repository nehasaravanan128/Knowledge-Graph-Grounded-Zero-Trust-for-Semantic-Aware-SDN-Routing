#!/usr/bin/env bash
# One-time setup of the live KG-Zero-Trust SDN demo inside WSL2 Ubuntu 22.04.
#
#   sudo bash setup_wsl.sh                 # install everything
#   sudo bash setup_wsl.sh --allow-claude  # also let your Linux user run sudo without a password
#                                          # (so Claude can start Mininet/Open vSwitch for you;
#                                          #  only affects this WSL Ubuntu, not Windows)
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "run with: sudo bash $0"; exit 1; }
USER_NAME="${SUDO_USER:-$(logname)}"
USER_HOME="$(getent passwd "$USER_NAME" | cut -d: -f6)"

echo "== system packages: Mininet, Open vSwitch, traffic and attack tools"
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y \
    mininet openvswitch-switch openvswitch-testcontroller \
    hping3 nmap iperf3 netcat-openbsd curl dnsutils \
    python3-venv python3-pip net-tools iproute2 tcpdump

echo "== start Open vSwitch"
modprobe openvswitch || echo "kernel module not loaded; Open vSwitch will use its userspace datapath"
service openvswitch-switch start
ovs-vsctl show

echo "== Python environment for the controller (os-ken = maintained Ryu fork)"
sudo -u "$USER_NAME" python3 -m venv "$USER_HOME/kgzt-venv"
sudo -u "$USER_NAME" "$USER_HOME/kgzt-venv/bin/pip" install --upgrade pip
sudo -u "$USER_NAME" "$USER_HOME/kgzt-venv/bin/pip" install \
    os-ken networkx pandas scikit-learn joblib

if [ "${1:-}" = "--allow-claude" ]; then
    echo "$USER_NAME ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/kgzt-demo
    chmod 440 /etc/sudoers.d/kgzt-demo
    echo "== passwordless sudo enabled for $USER_NAME (undo: sudo rm /etc/sudoers.d/kgzt-demo)"
fi

echo
echo "Setup complete."
"$USER_HOME/kgzt-venv/bin/osken-manager" --version || true
mn --version
