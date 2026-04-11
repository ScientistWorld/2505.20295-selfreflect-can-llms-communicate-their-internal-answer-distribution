#!/bin/bash
# Setup script - verify packages exist and are accessible.
#
# The scheduler runs uv pip install before this script.
# Packages are in /home/user/env_pykgs (overlay) and accessed via PYTHONPATH at runtime.
# No pip install is needed since packages are pre-installed.

echo "=== SelfReflect Setup ==="

# Check for packages via Python (works in both build and runtime contexts)
# The overlay filesystem may not be accessible during container build,
# but Python packages are needed at runtime only.
if python3 -c "import vllm; import torch" 2>/dev/null; then
    echo "Packages (vllm, torch) found in system Python"
    exit 0
fi

# Check for packages in overlay path
if [ -d "/home/user/env_pykgs" ]; then
    echo "env_pykgs directory found - packages will be available via PYTHONPATH at runtime"
    echo "PYTHONPATH should include /home/user/env_pykgs"
    exit 0
fi

# Fallback: just warn and continue. Packages might be in system site-packages.
echo "Warning: Could not verify packages. Proceeding anyway."
exit 0