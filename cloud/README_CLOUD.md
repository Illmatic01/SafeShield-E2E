# 云端 RTX 4090 真实基准部署指南（NAVSIM + DiffusionDrive）

## 1. 推荐算力规格与成本控制
- **平台**：AutoDL / 恒源云（优先选带学术加速与公开数据盘的区域）
- **显卡**：单卡 **RTX 4090 (24GB)**（~2.2 元/小时）
- **硬盘**：数据盘扩容 **350 GB**（放 `navmini` 151GB 或 `navtest` 218GB + 权重，用完即释放）
- **预算控制**：不要从头训练 445 GB 的 `navtrain`！直接下载 `DiffusionDrive` 官方预训练权重，先跑 `navmini` 验通全链路，再在 `navtest` 跑正式消融表（总成本约 **150 ~ 350 元**）。

## 2. 四步上云命令
```bash
# Step 1: 上传或 git clone 本仓库至 /root/SafeShield-E2E
cd /root/SafeShield-E2E

# Step 2: 一键编译 C++17 核心 + PyBind11 扩展 + 拉取 NAVSIM & DiffusionDrive
bash cloud/setup_cloud_4090.sh

# Step 3: 下载 navmini / navtest 与 DiffusionDrive 官方权重（按官方脚本执行）
#   export OPENSCENE_DATA_ROOT=/root/autodl-tmp/openscene
#   export NUPLAN_MAPS_ROOT=/root/autodl-tmp/maps

# Step 4: 在官方 NAVSIM 评测管线上对比 4 组权威指标：
#   (A) DiffusionDrive Original (Clean)
#   (B) DiffusionDrive + SafeShield-E2E (Clean)
#   (C) DiffusionDrive Original (Robust: 150ms 延迟 + 0.25m 感知加噪)
#   (D) DiffusionDrive + SafeShield-E2E (Robust: 150ms 延迟 + 0.25m 感知加噪)
python cloud/run_navsim_eval.py --split navtest --delay 0.15 --noise 0.25 --ckpt /path/to/diffusiondrive.ckpt
```

## 3. 预期可写入简历/论文的权威云端实证
1. **C++17 真实实测延迟**：`./cpp/build/test_cbf_core` 输出单步 **< 0.05 ms**；
2. **NAVSIM 官方 `navtest` EPDMS 对比表**：证明在 Clean 场景零性能损失且减少长尾碰撞，在 150ms 延迟/噪声扰动下显著拉开与裸奔 `DiffusionDrive` 的碰撞率与 EPDMS 差距。
