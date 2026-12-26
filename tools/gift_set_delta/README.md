# GIFT + SET-HBS + Delta

在纯 GIFT 上同时加上已有的 SET-HBS 检测损失和 Delta 一致性损失。推理仍是普通 GIFT，不增加测试分支。

- `setdelta`：`L_det + L_det(HBS 特征) + 0.1 * L_delta`
- `control`：同一配置下的纯 GIFT，用作对照
- `set`、`delta`、`aug`：分别只加 SET-HBS、只加 Delta、只把 Delta 的扰动当普通增强

训练协议与本机纯 GIFT 复现（mPC 59.10）对齐：单卡、分布式启动、`--amp`、batch 2、12 轮、只在第 12 轮验证。第 12 轮的验证会跑全部五个域，日志里的 `mPC_AP50` 就是四目标域平均。

## 另一台机器上先检查

在仓库根目录执行。

```bash
git fetch sugon
git checkout codex/sdgod-handoff-2026-12-13
git pull --ff-only sugon codex/sdgod-handoff-2026-12-13
```

需要已经能跑通 GIFT 的环境，以及：

- `checkpoints/dinov2_converted_640.pth`
- `GIFT/configs/_base_/datasets/Sdgod.py` 里的 `data_root` 指向本机数据。当前写死为 `/data/datasets/Single-DGOD/`，其下应有 `Daytime_Sunny/daytime_clear/VOC2007/` 等五个目录。路径不同就改这一处，不要改训练超参。
- 一张空闲 GPU。此前在 3090 上，`setdelta` 峰值约 17.6 GB，12 轮约 48 小时。普通 GIFT 约 22 小时。
- smoke 需要一份已训练的 GIFT 权重。没有本机复现权重时，用作者公开权重，并设置 `GIFT_WEIGHTS`。

不要同时跑 `aug` 和 `setdelta`。不要用目标域结果挑选扰动、阈值或检查点。

## 先做 smoke，再训练

```bash
cd /path/to/Cauvis-main
export GIFT_PYTHON=/path/to/python   # 能 import torch、mmengine 的解释器
export TRAIN_GPU=0
export GIFT_WEIGHTS=/path/to/gift_weights.pth
bash tools/gift_set_delta/run.sh smoke
```

启动脚本会进入 `GIFT/` 再导入模型。仓库根目录下还有一份 Cauvis 的 `mmdet`，从根目录直接运行会导错包。

smoke 只做前向、反向和推理一致性检查，不更新参数。通过时应打印 `PASS`。

确认显卡空闲后再启动正式训练。用户要求跑合在一起的版本时，只启动 `setdelta`。

```bash
bash tools/gift_set_delta/run.sh setdelta
tail -f work_dirs/gift_set_delta/setdelta_seed2000864597/train.log
```

若还要和同一协议的纯 GIFT 比，另开一次，不要覆盖已有目录：

```bash
bash tools/gift_set_delta/run.sh control
```

脚本发现目标目录已存在会直接退出。重跑前先换目录或移走旧结果。训练在后台进行，断开 SSH 不会停。看进度只 `tail` 日志。

## 结果怎么读

训练结束后，在日志中找最后一次：

```text
Epoch(val) [12][.../...]
```

记录五个域的 `AP50` 和 `mPC_AP50`。和本机纯 GIFT 复现比较时，对照是：

| 白天晴 | 白天雾 | 黄昏雨 | 夜间雨 | 夜间晴 | mPC |
|---:|---:|---:|---:|---:|---:|
| 76.10 | 58.80 | 65.60 | 48.90 | 63.10 | 59.10 |

单次结果大约只差 1 个点以内，不能直接当成有效提升。SET-HBS 单独训练曾得到 mPC 59.18，旧版 Delta 为 59.41，都没有超过公开 GIFT。这次合在一起是否有收益，以这次同协议结果为准。
