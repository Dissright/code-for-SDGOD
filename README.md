# Single-Source Domain Generalized Object Detection (SDGOD) on Frozen VFMs

本仓库记录单源域泛化目标检测（SDGOD）的研究代码与实验进展。代码基于 [Cauvis](https://github.com/lichen1015/Cauvis)（NeurIPS 2025），在其上增加了诊断分析工具和若干实验方法。

> 部分最新代码尚未提交，本次只更新 README。

## 任务设定

- 数据集：Diverse Weather（[Single-DGOD](https://github.com/AmingWu/Single-DGOD)），7 类：bus, bike, car, motor, person, rider, truck。
- 源域：`daytime_sunny`；目标域：`daytime_foggy`、`dusk_rainy`、`night_rainy`、`Night-Sunny`。
- 模型：DINOv2-L 主干（patch 16，640×640 输入，40×40 token）+ DINO 检测器。默认冻结主干，只训练 ChannelMapper、DINO Transformer 与检测头。
- 指标：VOC mAP@0.5（`SDGODMetric`）；评测忽略边长小于 32 px 的框。
- 约束：方法设计和选择不使用任何目标域知识（不按目标域挑增广或 prompt，不使用 BDD 天气标签）。

## 主要结果（目标域 mAP@0.5）

| 模型 | 训练轮数 | 源域 | foggy | dusk_rainy | night_rainy | Night-Sunny | 目标域平均 |
|---|---|---|---|---|---|---|---|
| baseline（冻结主干） | 12 | 72.06 | 55.95 | 61.96 | 44.97 | 59.70 | 55.65 |
| deeppyr（四个尺度都取深层 20–23） | 12 | 71.95 | 54.50 | 62.23 | 47.11 | 59.57 | 55.85 |
| SET-HBS（CVPR 2025 小目标模块） | 12 | 72.65 | 56.37 | 61.61 | 44.76 | 59.52 | 55.57 |
| baseline | 4 | 61.12 | 46.16 | 49.97 | 38.01 | 48.65 | 45.70 |
| deeppyr | 4 | 62.57 | 47.82 | 52.74 | 40.27 | 52.19 | 48.26 |
| SET-HBS | 4 | 61.14 | 45.48 | 52.55 | 40.62 | 50.32 | 47.24 |

参考（论文报告，DINO 检测头）：Cauvis 57.5，SCoA（ICML 2026）59.4，GIFT（NeurIPS 2026）59.4。

## 主要发现

1. **域偏移造成的掉点集中在中小目标。** 32–48 px 物体的保留率（目标域 AP / 源域 AP）在 foggy 上只有 0.31、night_rainy 上 0.46，而大于 192 px 的物体接近 1。均匀的人工退化下规律相同，样本最多的 car 类也相同，排除了距离和样本稀缺的解释。
2. **冻结 DINOv2 的跨域稳定性随层深单调上升。** 线性探针显示浅层（第 7、11 层）最脆弱，而检测器的细尺度层恰好取自这些层。
3. **不是分辨率不够，而是退化把小物体的像素信息抹掉了。** 输入从 640 提高到 1280，退化图上的小目标不回升，浓雾下反而下降。
4. **4 轮实验的提升到 12 轮全部消失。** deeppyr 与 SET-HBS 在 4 轮时目标域平均分别高 2.6 和 1.5，12 轮时与 baseline 持平；4 轮的优势来自收敛更快，而非上限更高。
5. **最小目标离不开浅层细节。** 12 轮时 deeppyr 在 32–48 px 上四个目标域一致下降（平均 −2.9，源域也下降），在 96–192 px 上提升约 1.7。
6. **SET-HBS 在冻结主干下无效。** 主要原因是辅助损失无法影响冻结的主干，且 SET 面向的是小于 16 px 的极小目标，与本基准的尺寸范围不同。

## 已放弃的方向

- DirectionBankDRO / ContextDRO：特征空间的最坏情况扰动，伪域验证不如 baseline。
- 测试时适配：属于域适应，不符合域泛化设定。
- 在冻结主干上改结构（deeppyr、SET-HBS）：12 轮无提升。

## 当前进展

主流框架是 VFM + 参数高效微调（PEFT），SCoA 与 GIFT 的提升都来自微调主干。下一步先对 GIFT 公开权重做剩余误差诊断（按尺寸、按层的跨域稳定性、按错误类型、按类别），据此确定要解决的具体问题，再设计可插到不同 PEFT 方法上的模块。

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
