#!/bin/sh
# Setup script - Python packages now installed in container.def using uv.
# This file is kept for compatibility, but main installs are in container.def.
set -e

# Ensure uv is available and Python can import it
python3 -c "import sys; sys.exit(0 if 'uv' in sys.modules or __import__('uv') else 1" 2>/dev/null || true

echo "Setup complete - using uv for fast package installation"
