#!/usr/bin/env bash
# One-time preparation of a fresh Ubuntu server. Run with sudo from the repository root.
set -euo pipefail
UV_VERSION=0.13.15

apt-get update
# gcc: pyperf needs psutil, which has no free-threaded (cp315t) wheel and is built from source
apt-get install -y git tmux curl ca-certificates util-linux gcc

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

# uv for the invoking user (root if run as root). Official installer first; if astral.sh is
# unreachable, the release archive from GitHub, verified against its published sha256.
target_user=${SUDO_USER:-$USER}
target_home=$(getent passwd "$target_user" | cut -d: -f6)
uv_bin=$target_home/.local/bin/uv
if ! sudo -u "$target_user" -H bash -o pipefail -c "curl -LsSf https://astral.sh/uv/$UV_VERSION/install.sh | sh"; then
    echo "astral.sh unreachable, installing uv $UV_VERSION from GitHub releases"
    asset=uv-x86_64-unknown-linux-gnu.tar.gz
    base=https://github.com/astral-sh/uv/releases/download/$UV_VERSION
    tmp=$(mktemp -d)
    curl -LsSf -o "$tmp/$asset" "$base/$asset"
    curl -LsSf -o "$tmp/$asset.sha256" "$base/$asset.sha256"
    (cd "$tmp" && sha256sum -c "$asset.sha256")
    tar -xzf "$tmp/$asset" -C "$tmp"
    install -D -m 755 -o "$target_user" "$tmp/uv-x86_64-unknown-linux-gnu/uv" "$uv_bin"
    install -D -m 755 -o "$target_user" "$tmp/uv-x86_64-unknown-linux-gnu/uvx" "$target_home/.local/bin/uvx"
    rm -rf "$tmp"
fi
if [ ! -x "$uv_bin" ]; then
    echo "uv was not installed to $uv_bin" >&2
    exit 1
fi
echo "uv: $("$uv_bin" --version)"
echo 'done; now run: export PATH="$HOME/.local/bin:$PATH"'
