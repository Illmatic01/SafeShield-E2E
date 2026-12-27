#!/usr/bin/env bash
# cloud/setup_cloud_4090.sh —— AutoDL / Ubuntu 22.04 + RTX 4090 一键部署脚本
# 用法：bash cloud/setup_cloud_4090.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/navsim_workspace}"

echo "=== [1/4] 编译 SafeShield-E2E C++17 核心与 PyBind11 扩展 ==="
pip install -q pybind11 cmake ninja
cd "${ROOT_DIR}/cpp"
cmake -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_PYTHON_BINDINGS=ON -DBUILD_TESTS=ON
cmake --build build -j
./build/test_cbf_core

# 将编译好的 safeshield_cpp*.so 安装到项目根目录供 Python 自动加载
cp build/safeshield_cpp*.so "${ROOT_DIR}/"
cd "${ROOT_DIR}"
pip install -e . --no-deps

echo "=== [2/4] 验证 SafeShield-E2E 本地 10 项单测（此时已启用 C++17 后端！） ==="
python tests/test_safeshield.py

echo "=== [3/4] 准备 NAVSIM 与 DiffusionDrive 仓库 ==="
mkdir -p "${DATA_ROOT}"
cd "${DATA_ROOT}"
if [ ! -d "navsim" ]; then
  git clone --depth 1 https://github.com/autonomousvision/navsim.git
  pip install -e navsim
fi
if [ ! -d "DiffusionDrive" ]; then
  git clone --depth 1 https://github.com/hustvl/DiffusionDrive.git
fi

echo "=== [4/4] 环境就绪！下一步请按 cloud/README_CLOUD.md 下载 navmini / navtest 与官方权重 ==="
echo "示例评测命令："
echo "  python ${ROOT_DIR}/cloud/run_navsim_eval.py --mode compare --split navmini --delay 0.15"
