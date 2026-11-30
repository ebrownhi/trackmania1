#!/usr/bin/env bash
# Linux (incl. aarch64 / WSL) install of the drone simulators into a uv venv, the counterpart of setup_sims.sh
# (which targets the osx-arm64 pixi env). Same pinned commits.
#   bash code/tools/setup_drone_sims_linux.sh        -> venv at ~/drone_venv (override with DRONE_VENV)
#   PYTHONPATH=code ~/drone_venv/bin/python real_sim/<script>.py
set -euo pipefail

CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT="$CODE/external"
VENV="${DRONE_VENV:-$HOME/drone_venv}"
UV="${UV:-$HOME/.local/bin/uv}"

REPOS=(
  "l2f|https://github.com/rl-tools/l2f.git|3c06519920394af8d8505df99881b639de8e13ac"
  "gym-pybullet-drones|https://github.com/learnsyslab/gym-pybullet-drones.git|781e4340fd1a83d643ae8f874b9ec0172d0a99d3"
)
RL_TOOLS_COMMIT=48488c58df20d9a62f53faa8d8bc24f20590e8e9
JSON_URL=https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp

for entry in "${REPOS[@]}"; do
  IFS='|' read -r name url commit <<<"$entry"
  if [ ! -d "$EXT/$name/.git" ]; then
    git clone --quiet "$url" "$EXT/$name"
    git -C "$EXT/$name" checkout --quiet "$commit"
  fi
done
if [ ! -d "$EXT/l2f/external/rl-tools/include" ]; then
  git -C "$EXT/l2f" submodule update --init external/rl-tools
  git -C "$EXT/l2f/external/rl-tools" checkout --quiet "$RL_TOOLS_COMMIT"
fi
if [ ! -f "$EXT/l2f/external/json/nlohmann/json.hpp" ]; then
  mkdir -p "$EXT/l2f/external/json/nlohmann"
  curl -fsSL -o "$EXT/l2f/external/json/nlohmann/json.hpp" "$JSON_URL"
fi

[ -x "$VENV/bin/python" ] || "$UV" venv --python 3.12 "$VENV"
P="--python $VENV/bin/python"
"$UV" pip install $P "numpy<2.2" scipy scikit-learn matplotlib "gymnasium>=1.0" pyyaml tqdm pytest pybind11 setuptools wheel \
  "mujoco>=3.1" numba
"$UV" pip install $P torch --index-url https://download.pytorch.org/whl/cpu
"$UV" pip install $P pybullet
"$VENV/bin/python" -c "import l2f" 2>/dev/null || "$UV" pip install $P --no-build-isolation --no-deps "$EXT/l2f"
"$UV" pip install $P --no-deps -e "$EXT/gym-pybullet-drones"
"$UV" pip install $P transforms3d==0.4.2 pettingzoo==1.27.0 stable-baselines3==2.9.2 control==0.10.2 "numpy<2.2"
(cd "$CODE" && "$VENV/bin/python" -c "import l2f, gym_pybullet_drones, stable_baselines3; print('setup-drone-sims-linux OK')")
