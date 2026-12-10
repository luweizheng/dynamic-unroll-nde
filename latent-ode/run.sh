#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Select an allocated GPU externally; one explicitly configured run per invocation.
exec "${PYTHON:-python}" -u latent_ode.py "$@"
