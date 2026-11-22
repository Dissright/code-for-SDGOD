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

---

## 4. 方法设想（假设成立后）

核心主张：**中小物体语义应来自稳健深层；浅层/原图只提供结构（边界、位置），不提供外观。**

1. **Deep-semantic 高分辨率层**：借鉴 LoftUp（ICCV 2025 Oral）/ JAFAR（NeurIPS 2025）——图像引导上采样深层特征，替换浅层插值的 stride4/8。
2. **去风格化 + 门控注入**：浅层细节注入前做 instance-norm 等去风格，并由深层门控。
3. **Deep→fine RoI 语义蒸馏**（仅源域）：可参考 Frozen-DETR（NeurIPS 2024）的“深层语义注入检测器”思路。
4. **可选**：借鉴 SET（CVPR 2025）对细尺度做抗噪约束；慎用 API（像 DRO），优先 HBS 思路。

通用性计划（跟 SCoA）：3 VFM（DINOv2/SAM/EVA02）× 2 head（DINO / Faster R-CNN）；模块放在 backbone–neck 接口。

**消融草案 A–E**（用户训练，4ep）：含 deeppyr、LoftUp 式上采样、去风格、蒸馏、以及一个“普通小目标技巧”对照以证明 essential difference。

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
work_dirs/probe_size_res.npz          # 1.2G，可选
work_dirs/bootstrap/                  # 378M，DirBank 统计
```

### Checkpoint（按需）

```
checkpoints/dinov2_converted_640.pth
checkpoints/dinov2_vitl14_pretrain.pth
work_dirs/baseline_12ep/epoch_12.pth  # 主 baseline
work_dirs/dirbank_*                   # 旧方法，可不同步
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

## 10. 下一句该对用户说的进度

当前阻塞：旧机 GPU/磁盘满，准备迁新机。  
迁完后优先：

1. 对齐代码与路径  
2. 复现 baseline 四域测试（确认环境）  
3. 跑 deeppyr 4ep 消融（用户训练）验证“深层金字塔”假设  
4. 假设成立 → 实现 LoftUp 式上采样 + 去风格模块
