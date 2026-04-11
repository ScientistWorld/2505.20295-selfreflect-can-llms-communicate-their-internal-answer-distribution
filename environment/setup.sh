#!/bin/bash
# Setup script - verify packages exist and are accessible.
#
# The scheduler runs uv pip install before this script.
# If packages are already present, we skip the install.

set -e

TARGET="/usr/local/lib/python3.12/dist-packages"

echo "=== SelfReflect Setup ==="

# Check if packages exist
if [ -f "$TARGET/vllm/__init__.py" ] && [ -f "$TARGET/torch/__init__.py" ]; then
    echo "Packages already at $TARGET - skipping install"
    exit 0
fi

echo "Packages not found - installation may be needed"
exit 1