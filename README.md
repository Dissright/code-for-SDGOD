# 单源域泛化目标检测研究记录 · SDGOD

本项目基于 [Cauvis](README_Cauvis.md) 和 [GIFT](GIFT/README.md)，研究 DINOv2-L 在外观变化下的目标检测表现。使用白天晴天数据训练和设计方法，其他四域仅用于评估。

[完整实验回顾](SDGOD_实验回顾.md) · [研究交接](HANDOFF_SDGOD.md) · [组会简报](SDGOD_组会简报_1222.md) · [组会大纲](SDGOD_组会大纲_1222.md)

## GIFT 实验进展

下表使用七类 AP50，mPC 为四个目标域等权平均。另一台机器的复现值来自实验记录，尚未核对训练日志与配置。几次训练的协议存在差异，不能直接把分差归因于新增模块。

| 模型 | 白天晴 | 白天雾 | 黄昏雨 | 夜间雨 | 夜间晴 | mPC |
|---|---:|---:|---:|---:|---:|---:|
| [公开 GIFT 权重，本机评测](work_dirs/size_gift/paired_probe/domain_ap.csv) | 76.82 | 58.83 | 66.29 | 50.49 | 64.17 | 59.94 |
| 纯 GIFT，另一台机器复现 | 76.10 | 58.80 | 65.60 | 48.90 | 63.10 | 59.10 |
| [GIFT + SET-HBS](tools/gift_sethbs/) | 78.72 | 59.23 | 65.05 | 49.19 | 63.24 | 59.18 |
| [GIFT + Delta，旧版](tools/gift_delta/诊断记录.md) | 75.27 | 59.25 | 65.25 | 50.25 | 62.90 | 59.41 |

[训练后评测汇总](work_dirs/gift_eval_summary.csv)记录了 HBS 和 Delta 的源域指标及四域评测文件。

## 源域诊断和待验证问题

- [微调增量](tools/gift_delta/README.md)、[梯度迁移](tools/gift_grad/结果.md)、[前景与背景](tools/gift_contrast/README.md)、[实例关系](tools/gift_relations/实验记录.md)和[旋转子空间](tools/gift_structure/逐块恢复.md)记录了对照实验与未获支持的假设。
- [空间对应](work_dirs/spatial_transfer/check/结果.md)和[跨图排序](tools/shared_errors/README.md)使用晴天图及受控扰动。依赖配对清晰图的诊断收益不能当作单图推理的提升。
- [同类实例区分](tools/instance_binding/README.md)目前完成了文献调研和[标注覆盖统计](work_dirs/instance_binding/coverage.csv)。外观变化是否导致模型混淆同类目标仍待验证。

## 文件与运行依赖

仓库包含配置、诊断脚本、部分运行配置快照、结果表和分析图。原始数据、预训练和训练权重、完整日志、论文压缩包及大型预测缓存保留在本地。历史脚本可能引用原服务器上的路径。部分实验从仓库同级的 `../GIFT` 运行，仓库内的 [GIFT 源码快照](GIFT/)可用于核对版本。

[统计脚本](work_dirs/scale_swap/ap_stats.py)依赖本地 VOC 重采样库。可在仓库根目录编译该库，复算时还需要相应的预测缓存。

```bash
mkdir -p ../tmp/gift_probe_cache
g++ -O3 -std=c++17 -shared -fPIC work_dirs/scale_swap/voc_bootstrap.cpp -o ../tmp/gift_probe_cache/voc_scale_swap.so
```

## 早期冻结骨干实验

### 任务设定

- 数据集：Diverse Weather（[Single-DGOD](https://github.com/AmingWu/Single-DGOD)），7 类：bus, bike, car, motor, person, rider, truck。
- 源域：`daytime_sunny`；目标域：`daytime_foggy`、`dusk_rainy`、`night_rainy`、`Night-Sunny`。
- 模型：DINOv2-L 主干（patch 16，640×640 输入，40×40 token）+ DINO 检测器。默认冻结主干，只训练 ChannelMapper、DINO Transformer 与检测头。
- 指标：VOC mAP@0.5（`SDGODMetric`）；评测忽略边长小于 32 px 的框。
- 约束：方法设计和选择不使用任何目标域知识（不按目标域挑增广或 prompt，不使用 BDD 天气标签）。

### 主要结果（目标域 mAP@0.5）

| 模型 | 训练轮数 | 源域 | foggy | dusk_rainy | night_rainy | Night-Sunny | 目标域平均 |
|---|---|---|---|---|---|---|---|
| baseline（冻结主干） | 12 | 72.06 | 55.95 | 61.96 | 44.97 | 59.70 | 55.65 |
| deeppyr（四个尺度都取深层 20–23） | 12 | 71.95 | 54.50 | 62.23 | 47.11 | 59.57 | 55.85 |
| SET-HBS（CVPR 2025 小目标模块） | 12 | 72.65 | 56.37 | 61.61 | 44.76 | 59.52 | 55.57 |
| baseline | 4 | 61.12 | 46.16 | 49.97 | 38.01 | 48.65 | 45.70 |
| deeppyr | 4 | 62.57 | 47.82 | 52.74 | 40.27 | 52.19 | 48.26 |
| SET-HBS | 4 | 61.14 | 45.48 | 52.55 | 40.62 | 50.32 | 47.24 |

参考（论文报告，DINO 检测头）：Cauvis 57.5，SCoA（ICML 2026）59.4，GIFT（NeurIPS 2026）59.4。

### 主要发现

1. **域偏移造成的掉点集中在中小目标。** 32–48 px 物体的保留率（目标域 AP / 源域 AP）在 foggy 上只有 0.31、night_rainy 上 0.46，而大于 192 px 的物体接近 1。均匀的人工退化下规律相同，样本最多的 car 类也相同，排除了距离和样本稀缺的解释。
2. **冻结 DINOv2 的跨域稳定性随层深单调上升。** 线性探针显示浅层（第 7、11 层）最脆弱，而检测器的细尺度层恰好取自这些层。
3. **不是分辨率不够，而是退化把小物体的像素信息抹掉了。** 输入从 640 提高到 1280，退化图上的小目标不回升，浓雾下反而下降。
4. **4 轮实验的提升到 12 轮全部消失。** deeppyr 与 SET-HBS 在 4 轮时目标域平均分别高 2.6 和 1.5，12 轮时与 baseline 持平；4 轮的优势来自收敛更快，而非上限更高。
5. **最小目标离不开浅层细节。** 12 轮时 deeppyr 在 32–48 px 上四个目标域一致下降（平均 −2.9，源域也下降），在 96–192 px 上提升约 1.7。
6. **SET-HBS 在冻结主干下无效。** 主要原因是辅助损失无法影响冻结的主干，且 SET 面向的是小于 16 px 的极小目标，与本基准的尺寸范围不同。

### 已放弃的方向

- DirectionBankDRO / ContextDRO：特征空间的最坏情况扰动，伪域验证不如 baseline。
- 测试时适配：属于域适应，不符合域泛化设定。
- 在冻结主干上改结构（deeppyr、SET-HBS）：12 轮无提升。

## 代码说明

- `configs/cauvis/dinov2_freeze_dinohead_bs2x8_sdgod.py`：冻结主干的 baseline。
- `configs/cauvis/deeppyr_*`、`configs/cauvis/dirbank_*`：各实验配置。
- `tools/pseudo_domain/`：诊断与统计工具，主要包括：
  - `dump_preds.py`：保存逐图预测和 GT，用于后续分析；
  - `size_ap.py`：按物体尺寸分组的 AP 与保留率；
  - `bootstrap_ap.py`：按图片配对的 bootstrap 显著性检验；
  - `make_pseudo_val.py`：在源域测试图上生成均匀人工退化的伪域；
  - `probe_size_res.py`：冻结 DINOv2 的逐层、按尺寸 RoI 线性探针。

相对上游 Cauvis 的修改：`s_dgod_voc_metric.py` 按样本记录所属域（修复上游只取 `data_samples[0]` 的问题）；`xml_style.py` 用 PIL 读取图像尺寸以加快数据集初始化；`frozendino.py` 的 `train()` 返回 `self`。

## 环境与数据

环境、DINOv2 权重转换和数据准备与 [Cauvis](https://github.com/lichen1015/Cauvis) 相同：

```bash
conda create -n cauvis -y python=3.10
pip3 install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r ./requirements.txt
pip install albumentations==1.4.4 timm einops
pip install -U openmim
mim install mmengine
mim install mmcv==2.2.0
pip install xformers==0.0.24
pip install -v -e .
pip install numpy==1.26.0

python tools/convert_models/convert_dinov2.py checkpoints/dinov2_vitl14_pretrain.pth checkpoints/dinov2_converted_640.pth --height 640 --width 640
```

数据放在 `data/<domain>/VOC2007/` 下（`daytime_sunny`、`daytime_foggy`、`dusk_rainy`、`night_rainy`、`Night-Sunny`）。

## 训练与测试

```bash
# 训练（单卡，训练完后测试全部域）
PYTHONPATH=. python tools/train.py configs/cauvis/dinov2_freeze_dinohead_bs2x8_sdgod.py --work-dir work_dirs/baseline_12ep
PYTHONPATH=. python tools/test.py configs/cauvis/dinov2_freeze_dinohead_bs2x8_sdgod.py work_dirs/baseline_12ep/epoch_12.pth

# 逐图预测 → 尺寸分析 / bootstrap
PYTHONPATH=. python tools/pseudo_domain/dump_preds.py <config> <ckpt> --domains daytime_foggy dusk_rainy night_rainy --out preds.pkl
PYTHONPATH=. python tools/pseudo_domain/size_ap.py --fine <source_clean.pkl> preds.pkl
```

## 致谢

本仓库基于 [Cauvis](https://github.com/lichen1015/Cauvis)、[MMDetection](https://github.com/open-mmlab/mmdetection) 和 [Rein](https://github.com/w1oves/Rein)。
