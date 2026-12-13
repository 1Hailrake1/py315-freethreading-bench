#!/usr/bin/env bash
# One-time preparation of a fresh Ubuntu server. Run with sudo from the repository root.
set -euo pipefail
UV_VERSION=0.13.15

apt-get update
apt-get install -y git tmux curl ca-certificates util-linux

# Background maintenance that would add noise during measurements.
for unit in unattended-upgrades.service apt-daily.timer apt-daily-upgrade.timer; do
    systemctl stop "$unit" 2>/dev/null && echo "stopped $unit" || echo "not present: $unit"
done

# CPU frequency governor (usually absent inside a VM).
gov=/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
if [ -w "$gov" ]; then
    for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > "$f"; done
    echo "governor: $(cat $gov)"
else
    echo "governor: unavailable in this VM (recorded in environment.json)"
fi

# uv for the invoking user (root if run as root).
target_user=${SUDO_USER:-$USER}
sudo -u "$target_user" -H bash -o pipefail -c "curl -LsSf https://astral.sh/uv/$UV_VERSION/install.sh | sh"
uv_bin=$(sudo -u "$target_user" -H bash -c 'echo $HOME')/.local/bin/uv
if [ ! -x "$uv_bin" ]; then
    echo "uv was not installed to $uv_bin" >&2
    exit 1
fi
echo "uv: $("$uv_bin" --version)"
echo 'done; now run: export PATH="$HOME/.local/bin:$PATH"'
