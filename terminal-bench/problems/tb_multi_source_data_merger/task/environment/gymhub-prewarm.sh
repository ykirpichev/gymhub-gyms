#!/bin/bash
# Build time only: the verifier's own install lines from tests/test.sh, so it runs offline later.
set -euo pipefail
mkdir -p /tmp/gymhub-prewarm && cd /tmp/gymhub-prewarm
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y curl
curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh
source $HOME/.local/bin/env
uvx -p 3.13 -w pytest==8.4.1 -w pandas==2.3.3 -w pyarrow==22.0.0 -w pytest-json-ctrf==0.3.5 pytest --version
cd / && rm -rf /tmp/gymhub-prewarm
