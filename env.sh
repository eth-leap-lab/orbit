# source env.sh   (from anywhere; everything stays on /shared, which outlives the pod)
ORBIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/shared/cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-/shared/cache/uv-python}"
export PATH="/shared/cache/uv-bin:$PATH"
export PYTHONNOUSERSITE=1  # ignore packages in ~/.local

# CPU threads = the pod's CPU quota, not the node's core count.
if [ -z "$OMP_NUM_THREADS" ] && [ -r /sys/fs/cgroup/cpu.max ]; then
  read -r _quota _period < /sys/fs/cgroup/cpu.max
  [ "$_quota" != "max" ] && export OMP_NUM_THREADS=$(( (_quota + _period - 1) / _period ))
  unset _quota _period
fi

if [ -f "$ORBIT_DIR/.venv/bin/activate" ]; then
  source "$ORBIT_DIR/.venv/bin/activate"
else
  echo "No environment yet: run 'uv sync' in $ORBIT_DIR, then source this file again."
fi
