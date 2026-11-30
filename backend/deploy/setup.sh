#!/usr/bin/env bash
# One-time VM setup (Ubuntu 22.04/24.04):  bash setup.sh   then log out and SSH in again.
set -euo pipefail
if ! swapon --show | grep -q /swapfile; then      # safety net for the Docker build on a 4 GB VM
  sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile
  sudo mkswap /swapfile && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi
command -v docker >/dev/null || curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"
echo "Done. Type 'exit', SSH in again, then continue with DEPLOY.md step 4."
