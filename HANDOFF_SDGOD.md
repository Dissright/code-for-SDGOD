# Cauvis SDGOD 交接文档（换机必读）

> 写于 2026-11-22，机器：`sugon-X640-G40`，路径：`/data/yanjianhang/Cauvis-main`  
> 新服务器上的 Agent：**先读本文件**，再继续工作。不要假设旧聊天历史自动可用。

---

## 0. 用户硬性规则（永远遵守）

1. **不要替用户启动训练**；只准备 config + 命令，交给用户跑。
2. **训练以外的验证/诊断/评测**：Agent 自己跑；先看 `nvidia-smi`，只用空闲卡，不挤别人的卡。
3. **禁止使用目标域知识做方法设计或选型**（不能按目标域挑增广/prompt；BDD 天气标签不能当方法输入）。
4. **用中文回复用户**。

---

## 当前接续

用户在另一台机器完成纯 GIFT 复现，报告白天晴 76.10、白天雾 58.80、黄昏雨 65.60、夜间雨 48.90、夜间晴 63.10。复核五域平均 62.50、四目标域 mPC 59.10。该次训练配置和日志尚未在本机核验，不重复训练。HBS 和旧 Delta 已完成，mPC 分别为 59.18 和 59.41。训练条件存在差异。详见 [实验回顾](SDGOD_实验回顾.md)。源域诊断已完成固定查询与[候选排序对照](tools/gift_structure/候选排序.md)。学到的六维方向改善跨图排序，尚不能确认失焦有额外收益。[逐块恢复实验](tools/gift_structure/逐块恢复.md)已完成，恢复六维响应没有找回失焦评分，六维子空间方向暂时封存，多尺度幅度匹配留作备忘。

本轮[跨领域调研和标注可行性](tools/instance_binding/README.md)优先考虑同类多目标的局部证据归属。GIFT 没有直接检验该现象。新颖性、因果和跨扰动普适性均未证实。宽高各取中心 60% 后，642 张晴天图有同类同位移比较，汽车占比较数量的 96.18%。若继续，只先筛查两辆车能否同时检出及其与注意力分布变化的关系，跨图排序保留作备选。此次没有启动新推理或训练。

用户以 A 会论文为目标，优先找冻结 DINOv2 检测器与完整 GIFT 共有、且在完整 GIFT 上仍有改善空间的问题，亦可从 GIFT 自身局限出发。先做少量能改变决策的验证，尽早比较最简方法，机制消融留到出现性能证据后。最新[源域筛查、文献与候选方案](tools/shared_errors/README.md)只用已有晴天缓存。固定候选后引入配对清晰图，失焦下冻结基线和完整 GIFT 分别提高 1.86 和 2.01 AP50，保留图内同类顺序仍提高 1.74 和 1.75。两视图都检出的目标与每图最强同类误检组成诊断集，失焦后七类等权的非插值 AP 分别低 5.82、5.63 点，主要落在召回后半段。低对比度未复现，不能推断真实域收益。汽车主导总体配对数，避免按所有配对直接平均。拟比较普通增强、类别等权的普通难例排序、只纠正新增反转的排序。暂未确认创新性，未启动训练。

切块位置和局部对应方向均暂停。5 号卡的 996 张平移诊断已正常结束，[612 张复核](work_dirs/spatial_transfer/check/结果.md)没有显示稳定的额外平移损失及关联检测退化。详见实验回顾第 14 至 16 节。用户允许验证时并行使用所有空闲卡，启动前逐卡检查，后台运行。

已清理 DirBank 及随机对照的第 11、12 轮权重和对应的断点指针，保留配置、日志和已有统计。旧 GIFT 对照、SET-HBS 和 Delta 仅清理第 11 轮权重，第 12 轮均保留。旧 DirBank 诊断工具默认路径不再有权重。重复的夜间晴天基线预测已改用相对链接指向 work_dirs/size_12ep/base_ns.pkl。见 [本机清理清单](work_dirs/cleanup_sdgod.tsv)。

## 历史接续（2026-12-13）

目前使用 GIFT 的 DINOv2-L + PEFT 检测框架，验证 SET 的 HBS 辅助检测损失。正式训练由用户启动，评估和诊断由 Agent 使用空闲卡运行。真实目标域用于评估。以下状态优先于本文后面较早的实验计划。

### 正在跑的实验

- 用户于 12 月 13 日 15:42 在 1、2 号卡启动 **GIFT + SET-HBS**。只跑这一组，从 DINOv2 预训练权重起步，使用 `daytime_sunny` 全量 19,395 张训练图，训练 12 轮。每卡 1 张、全局 batch 2，每步更新优化器，AdamW 基础学习率 `1e-4`，第 11 轮结束后降到 `1e-5`。
- 16:45 的日志为第 1 轮 `3550/9698`，单卡日志显存约 14 GB。下次打开窗口先看 `work_dirs/gift_sethbs_bs2_noaccum/launch.log` 和 `work_dirs/gift_sethbs_bs2_noaccum/hbs_full_12ep/last_checkpoint`，确认进度再决定是否评估。
- 配置为 `configs/cauvis/gift_sethbs.py`，入口为 `tools/gift_sethbs/run.sh`。本轮以 `TRAIN_GPUS=1,2 HBS_ACCUM_STEPS=1 HBS_WORK_ROOT="$PWD/work_dirs/gift_sethbs_bs2_noaccum" bash tools/gift_sethbs/run.sh hbs` 启动。断点续训须沿用 `HBS_ACCUM_STEPS=1` 和相同卡数，在有 checkpoint 时加 `HBS_RESUME=1`。实际训练用旁边的 `../GIFT` 代码和 `checkpoints/dinov2_converted_640.pth`，训练日志及 checkpoint 在本机数据盘。

### 评估对照与已知结果

- 作者公开 GIFT 权重为 `../GIFT/weights/gift_detr_dwd.pth`。本地同口径四域平均 AP50 为 **59.94**，996 张晴天验证图为 **76.82**。按原图框面积开方，四域平均 AP50 在 32–48 和 48–64 像素档分别为 **27.49** 和 **47.94**。原始表在 `work_dirs/size_gift/paired_probe/domain_ap.csv`。
- 较早的 GIFT 对照采用全局 batch 16、累积 8 步，12 轮权重在 `work_dirs/gift_sethbs_retry/control_full_12ep/epoch_12.pth`。源域为 **74.1**，四域待测。该权重的 AdamW 更新次数为 **14,541**，作者公开权重为 **116,324**。这一对照与本轮 HBS 的优化器更新设置不同，结果应注明训练协议。
- 较早的 HBS 全量尝试在 12 月 8 日因同卡显存竞争退出，未保存权重。本轮 HBS 损失向 GIFT adapter 回传非零梯度已经通过短测，原始 DINOv2 权重冻结，推理沿用 GIFT 路径。
- 本轮 `hbs_full_12ep/epoch_12.pth` 落盘后，用 `configs/cauvis/gift_sethbs.py`、`model.type=GIFTWithSETHBS` 和 GIFT 的 `tools/test.py` 评估。测试 batch 保持 1，汇报四目标域平均 AP50 和上述两档尺寸 AP50。`run.sh test-pair` 要求同一输出根目录中两组权重都齐备，本轮只有 HBS 组，评估时直接指定其 checkpoint。

### 近期诊断

- 公开 GIFT 相比冻结基线，四域平均 AP50 从 **55.65** 到 **59.94**，最小评估档从 **24.94** 到 **27.49**。阶段追踪中，放宽最终输出从 300 项到 6,300 项，虽然扩大几何覆盖，抽样 AP50 只增 **0.01** 点。详见 `work_dirs/query_stages/结果.md`。
- 源域同图失焦干预中，小车最佳 IoU 在 Encoder 密集候选阶段从 **0.819** 到 **0.785**。换入清晰 Encoder 空间特征比单换参考框恢复更多 AP。这是定位诊断，清晰参照只用于该干预。详见 `work_dirs/paired_geometry/结果.md` 与 `work_dirs/scale_swap/结果.md`。
- `self` 与 `add` 跨层小试只训练新增模块，2,048 张源域图、1 轮后的四域平均分别为 **59.79** 和 **59.78**。日志在 `work_dirs/gift_layer_fusion/{self,add}/target_test/console.log`。定位一致性训练方案停留在设计阶段。

---

## 1. 项目现状一句话

单源域泛化目标检测（SDGOD）：冻结 DINOv2-L + DINO detector，源域 `daytime_sunny`，目标域 `daytime_foggy / dusk_rainy / night_rainy / Night-Sunny`。  
旧方向 **DirectionBankDRO 已判定失败**。新方向假设：**域偏移掉点集中在中小目标，因为细尺度金字塔来自浅层脆弱 ViT 特征**。技术锚点文献：LoftUp（ICCV 2025 Oral）、SET（CVPR 2025）。

---

## 2. 已否决 / 已死方向（不要再捡）

| 方向 | 结论 |
|---|---|
| DirectionBankDRO / ContextDRO | 死。伪域更差；night_rainy 增益不稳（motor 仅 31 框） |
| 测试时适配 / TTA | 用户明确拒绝：那是域适应不是域泛化 |
| 原型 / 漏检方向 | 用户拒绝 |
| VFM4SDG | 用户认为质量很差，pass |
| 只改浅层/深层、没有方法模块 | 用户认为工作量不够、不能只做文章 |

---

## 3. 关键实验证据（数字已核对）

### 3.1 真实目标域：按尺寸的保留率（target AP / source AP）

文件：`work_dirs/size_ap_fine_real_4dom.txt`  
尺寸 = 原图框面积开方（px）；评测忽略边长 <32。

| 域 | 32–48 | 48–64 | 64–96 | 96–128 | 128–192 | >192 |
|---|---|---|---|---|---|---|
| daytime_foggy | 0.31 | 0.45 | 0.61 | 0.76 | 0.85 | 0.98 |
| night_rainy | 0.46 | 0.45 | 0.57 | 0.70 | 0.63 | 1.01 |
| dusk_rainy | 0.67 | 0.78 | 0.85 | 0.85 | 0.89 | 0.96 |
| Night-Sunny | 0.67 | 0.71 | 0.75 | 0.85 | 0.89 | 0.97 |

要点：大目标几乎不掉；中小目标掉很多；32–96 px 约占评测框 55–62%。

### 3.2 伪域均匀退化（排除“小目标更远”）

文件：`work_dirs/size_ap_fine_pseudo.txt`

| 退化 | 32–48 | >192 |
|---|---|---|
| fog_heavy | 0.10 | 0.84 |
| darken | 0.34 | 0.75 |
| rain_heavy | 0.56 | 1.02 |

### 3.3 car 类单独（排除样本稀缺）

| car 保留率 | 32–48 | >192 |
|---|---|---|
| daytime_foggy | 0.38（85.4→32.7） | ~1.00 |
| night_rainy | 0.58（85.4→49.4） | ~0.99 |

### 3.4 线性探针：层越深越稳（640，物体准确率，档 32–64）

文件：`work_dirs/probe_size_res.txt`，完整特征：`work_dirs/probe_size_res.npz`（约 1.2G）

| 域 | L7 | L11 | L23 |
|---|---|---|---|
| source | 73.4 | 83.2 | 92.1 |
| daytime_foggy | 46.5 | 53.4 | 77.2 |
| night_rainy | 68.6 | 66.9 | 87.4 |

额外：L11 在 night_rainy 上，>128 物体准确率仅 45.7，**47.3% 被判背景**。

### 3.5 检测器当前尺度来源（问题结构）

DINOv2 24 层，`out_indices=[7,11,15,23]`：
- stride 4 ← L7（浅，服务小目标）
- stride 8 ← L11
- stride 16 ← L15
- stride 32 ← L23（深，服务大目标）

注意：DINOv2-L 权重从 patch14 转 patch16；640 输入 → 40×40 token。

### 3.6 仍是“推测”的一环（汇报时要诚实）

DINO head 的 deformable attention 会跨尺度采样，**尚未用检测实验证明**“小目标主要吃细尺度浅层”。  
下一步最简验证：`configs/cauvis/deeppyr_dinov2_dinohead_4ep_sdgod.py`（`out_indices=[20,21,22,23]`，4 epoch，**尚未训练，用户跑**）。

### 3.7 分辨率不够 vs 像素被抹掉（2026-11-23，已判定）

文件：`work_dirs/probe_res_vs_corrupt.txt`（合并自 640/960 日志 + `probe_res_vs_corrupt_1280.txt`）  
设定：同一批伪域图（clean / fog_heavy / darken / rain_heavy），冻结 DINOv2 RoI 线性探针，输入 640/960/1280；看原图尺寸 [32,64) 小目标。

**L23 小目标准确率 (%)：**

| 条件 | 640 | 960 | 1280 | 640→1280 |
|---|---|---|---|---|
| clean | 90.3 | 90.1 | 89.6 | −0.7 |
| fog_heavy | 68.0 | 62.6 | 60.9 | **−7.1** |
| darken | 71.6 | 78.1 | 64.5 | **−7.1** |
| rain_heavy | 87.1 | 85.3 | 86.9 | −0.2 |

**结论：更支持解释 2（像素信息被抹掉 / wipeout），不是单纯分辨率不够。**  
提高输入分辨率不能系统性地把退化下小目标语义救回来；雾天甚至随分辨率变差。  
（此前 960 检测器整模变差是 train/test scale mismatch，不能当证据；本实验是冻结 backbone 探针。）

辅助结果：
- `probe_pseudo_layers.txt`：伪域上仍“越深越稳”（L23 fog ret≈0.65，L7≈0.25）。
- `structure_vs_appearance.txt`：雾下 L7 raw 余弦仅 0.31，edge 仍有 0.64，L23 raw 0.79；IN 去风格对雾帮助有限。

### 3.8 Cauvis 尺寸分析

**用户取消（2026-11-23）。** 不再下载官方权重，不再排队该任务。

---

## 4. 方法设想（已按 3.7 修正）

核心主张仍成立的部分：**中小物体语义应尽量来自稳健深层**（探针支持）。  
但 **“靠更高分辨率 / LoftUp 式图像引导上采样来恢复小目标细节”不宜作为主方案**——引导信号在雾/暗化下本身已被抹掉，加分辨率救不回来。

更合理的路线：
1. **Deep-only / deep-gated 细尺度特征**（deeppyr 消融仍值得做）：细尺度语义来自深层，少依赖被污染的浅层外观。
2. **结构先验优先于外观**：边缘/几何等相对更稳（structure 实验），外观通道需强去风格或直接不用。
3. **Deep→fine 语义蒸馏 / Frozen-DETR 式注入**（仅源域）：把深层语义灌进细尺度，而不是从退化图像“还原像素”。
4. **SET 式细尺度抗扰**仍可作辅助；**不要把 LoftUp 当主 novelty**，若用只能作对照/次要模块。

通用性计划不变：模块放 backbone–neck 接口；3 VFM × 2 head。

**消融草案调整**：A deeppyr；B 去风格浅层注入；C 深层蒸馏；D 普通小目标技巧对照；E（可选）LoftUp 对照——预期 E 增益有限。

---

## 5. 关键文献（汇报用）

| 论文 | 会议 | 我们怎么用 |
|---|---|---|
| LoftUp | ICCV 2025 Oral | 深层语义 + 图像结构 → 高分辨率特征 |
| SET | CVPR 2025 | 小目标对噪声敏感的机理 + 细尺度抗扰 |
| JAFAR | NeurIPS 2025 | LoftUp 同类备选 |
| Frozen-DETR | NeurIPS 2024 | 冻结 VFM 语义注入 DETR 金字塔 |
| SCoA | ICML 2026 | 最新 SDGOD；失败案例提小/远目标 |
| Cauvis | NeurIPS 2025 | 本仓库上游方法 |

跟老师讲法：**先讲我们的实验现象 → 再讲结构原因 → 再引两篇论文当工具，不是单纯讲论文。**

---

## 6. 本机重要路径

### 代码（相对本仓库）

- `configs/cauvis/deeppyr_dinov2_dinohead_4ep_sdgod.py` — 下一步最简验证（未训）
- `configs/cauvis/dirbank_*` — 已死方向，仅作历史
- `tools/pseudo_domain/` — 分析工具集：`size_ap.py`, `probe_size_res.py`, `dump_preds.py`, `bootstrap_ap.py`, `make_pseudo_val.py` 等
- `mmdet/models/detectors/direction_bank_dro.py` — 含 `coeff_mode`（worst/random）

### 结果文件（建议优先同步到新机）

```
work_dirs/size_ap_fine_real_4dom.txt
work_dirs/size_ap_fine_pseudo.txt
work_dirs/probe_size_res.txt
work_dirs/probe_fusion.txt
work_dirs/probe_res_vs_corrupt.txt          # 分辨率 vs 抹掉 判定（主）
work_dirs/probe_res_vs_corrupt_1280.txt
work_dirs/probe_pseudo_layers.txt
work_dirs/structure_vs_appearance.txt
work_dirs/bootstrap/                        # 378M，DirBank 统计，可选
```

### Checkpoint（按需）

```
checkpoints/dinov2_converted_640.pth
checkpoints/dinov2_vitl14_pretrain.pth
work_dirs/baseline_12ep/epoch_12.pth  # 主 baseline
work_dirs/dirbank_*                   # 旧方法，仅有历史记录，权重已清理
```

### 环境

- conda 环境名：`cauvis`
- 评测：`PYTHONPATH=.` + `tools/test.py`；分布式脚本自带 PYTHONPATH
- 指标：VOC 11-point mAP@0.5 via SDGODMetric；`bbox_min_size=32`

### 已知本地相对上游的改动

- `s_dgod_voc_metric.py`：per-sample domain key（修上游 bug）
- `xml_style.py`：PIL 读尺寸
- `frozendino.py`：`train()` return self
- `train.py`：去掉 `import cauvis`

### 本机额外问题（换机动机）

- GPU 长期满载
- `/data` 磁盘约 **100% 满**（15T 仅剩约 32G）——写大文件危险

---

## 7. 换机后 Agent 第一步清单

1. 读本文件 + 用户确认数据/权重新路径。
2. `conda activate cauvis`，确认 `mmdet` / `mmengine` 可用。
3. 对比新旧代码差异（见下节），以**功能更全、含 tools/pseudo_domain 与 deeppyr config 的一侧**为基准合并。
4. 确认 baseline checkpoint 与 4 个目标域数据可测。
5. 空卡时：优先做尚未完成的验证（Cauvis 尺寸分析若有权重；浅层结构 vs 外观跨域稳定性；伪域层探针）。
6. 方向确认后：把训练命令交给用户（deeppyr 4ep 等），**不要自己开训**。

---

## 8. 两机代码不一致时怎么对齐

本仓库在旧机上**不是 git 仓库**，不能靠 commit 自动合并。推荐：

### A. 以旧机（本机）为“分析与新方向”权威源

本机有完整的：
- `tools/pseudo_domain/*` 分析脚本与结果
- `deeppyr_*` / `dirbank_*` 等新 config
- 探针与 size-AP 结论

新机若只是更早的 Cauvis 训练环境，应用本机代码覆盖新机代码（保留新机的 data symlink / 本地路径配置）。

### B. 对账命令（在一台能 ssh 两机的机器上）

```bash
# 1) 只比代码，排除数据和巨大 work_dirs
rsync -avnc --delete \
  --exclude 'work_dirs/' --exclude 'data/' --exclude 'checkpoints/' \
  --exclude '__pycache__/' --exclude '*.pyc' --exclude '.git/' \
  旧机:/path/Cauvis-main/  新机:/path/Cauvis-main/

# 2) 确认差异列表后，去掉 -n 真正同步代码
rsync -avP \
  --exclude 'work_dirs/' --exclude 'data/' --exclude 'checkpoints/' \
  --exclude '__pycache__/' --exclude '*.pyc' \
  旧机:/path/Cauvis-main/  新机:/path/Cauvis-main/

# 3) 小结果文件单独同步（推荐）
rsync -avP 旧机:/path/Cauvis-main/work_dirs/size_ap*.txt \
           旧机:/path/Cauvis-main/work_dirs/probe*.txt \
           旧机:/path/Cauvis-main/HANDOFF_SDGOD.md \
           新机:/path/Cauvis-main/work_dirs_handoff/

# 4) baseline 权重按需
rsync -avP 旧机:/path/Cauvis-main/work_dirs/baseline_12ep/epoch_12.pth \
           新机:/path/Cauvis-main/work_dirs/baseline_12ep/
```

### C. 路径差异处理

同步后立刻检查并改 config / 软链接：
- `data_root`
- `load_from` / `pretrained`
- `work_dir`

不要把旧机绝对路径硬编码拷过去后直接训。

### D. 建议立刻初始化 git（新机上）

对齐完成后：

```bash
cd /新路径/Cauvis-main
git init
git add -A
git commit -m "snapshot after migrate from sugon-X640-G40"
```

以后两机再用同一 remote，避免再次“几个版本对不上”。

---

## 9. 聊天记忆如何延续

Cursor **不会**自动把旧 SSH 会话的 Agent 记忆搬到新服务器。

可行做法（按可靠程度）：

1. **本文件 `HANDOFF_SDGOD.md`**（主记忆）——换机后新开 Agent，第一句：  
   `先读 HANDOFF_SDGOD.md，按里面的规则和结论继续 SDGOD 新方向。`
2. 旧对话 transcript（仅旧机 Cursor 本地）：  
   `/home/yanjianhang/.cursor/projects/data-yanjianhang-Cauvis-main/agent-transcripts/`  
   一般**不会**出现在新服务器上；需要的话从旧机桌面 Cursor 工程目录拷。
3. 用户规则摘要也曾存在 agent-store：  
   `.../7b8726ec-.../files/user_rules.md`（仅旧机家目录）。

**推荐**：换机后把 `HANDOFF_SDGOD.md` + `tools/pseudo_domain` + 关键 `work_dirs/*.txt` + `deeppyr` config 先同步，再开新聊天。

---

## 10. Exp A/B 就绪状态（2026-11-23，检查完成，**未开正式训练**）

### 验证证据（`work_dirs/verify_ab/`）
| 项 | 结果 |
|---|---|
| HBS vs `/tmp/SET` DNResBlock 数值对账 | `max\|diff\|=0.0`；kernels=`[3,3,5,5]` |
| eval 与同权重 baseline 一致 | `max\|Δbox\|=0`，`max\|Δscore\|=0` |
| 冒烟后 neck/HBS 参数更新、DINOv2 冻结 | deeppyr/sethbs 均 `backbone_frozen=True`；sethbs `hbs_updated=True` |
| GT mask（合成 + VOC Resize/Flip） | 各层 fg `Δ=0`；`REAL_FLIP_MASK_OK=True`；见图 `mask_with_boxes.png` |
| deeppyr 冒烟 | ~0.83–1.09 s/it，~10.3 GiB @ bs=2 |
| sethbs 冒烟 | ~1.33–2.58 s/it，~18.4 GiB @ bs=2 |

### 与 baseline_4ep 对齐
| | baseline_4ep | deeppyr | sethbs |
|---|---|---|---|
| eff batch | 4×4=16 | 4×4=16 | 2×8=16 |
| lr / warmup / ep | 1e-4 / 无 / 4 | 同 | 同 |
| AMP | AmpOptimWrapper | 同 | 同 |
| 唯一差别 | FrozenDINO, out=`[7,11,15,23]` | out=`[20,21,22,23]` | `FrozenDINOwithHBS`，HBS 仅训练 |

### 用户启动命令（GPU5 / GPU6）
```bash
# Exp A deeppyr → GPU5
nohup bash tools/pseudo_domain/run_exp_a_deeppyr.sh > work_dirs/deeppyr_4ep/nohup_train.log 2>&1 &
# Exp B sethbs → GPU6
nohup bash tools/pseudo_domain/run_exp_b_sethbs.sh > work_dirs/sethbs_4ep/nohup_train.log 2>&1 &
```

### 下一句进度
检查与移植自查已完成 → **等用户启动上述两条训练**。训练后测四域；再设计去风格/深层蒸馏；LoftUp 仅对照。
