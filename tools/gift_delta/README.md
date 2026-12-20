# GIFT 微调增量的跨视图一致性

设同一张源域图的清晰视图为 x，几何对齐的外观扰动为 v。令 F 为 GIFT 骨干输出，B 为同一骨干关闭两条适配分支的输出，D = F − B。

## 源域干预

使用公开 GIFT 权重和固定的检测头，在骨干插值后、neck 前依次检验以下输入。所有加法按尺度分别计算。

| 输入 | 检验内容 |
|---|---|
| F(v) | 原始 GIFT |
| B(v) + D(x) | 将清晰图的微调增量带入扰动图 |
| F(v) + roll(D(x) − D(v)) | 将上述改变量横纵循环平移半幅，保留范数 |
| F(v) + a · (B(x) − B(v)) | 补入清晰图的冻结特征，a 使每幅特征图的改变量与增量交换等范数 |

第三组只检查空间对齐的作用。第四组提供另一种清晰信息来源。两者都无法控制所有清晰信息差异。所有干预均需要原图，只用于诊断。AP50 使用七类等权 VOC 11 点插值，置信区间按图配对重采样 1000 次。先查看固定 256 张，再在余下 740 张复核方向。这两组图均参与过历史诊断。

在项目根目录运行以下命令可复用本机历史缓存。需要相邻 GIFT 仓库及公开权重、work_dirs 下的 size_gift、paired_ranking、scale_swap、query_stages、gift_transfer 等既有分析目录和相邻 tmp/gift_probe_cache 的 VOC 计算库。probe 会跳过已经完整写入的批次。更换模型或算法后请另存缓存再重算。

```bash
export PYTHONPATH="$PWD/../GIFT" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
~/miniconda3/envs/cauvis/bin/python -u tools/gift_delta/probe.py
~/miniconda3/envs/cauvis/bin/python -u tools/gift_delta/report.py
```

## 训练候选

保留原图检测损失。辅助项在骨干插值前的原始 patch 网格计算，去掉 CLS。清晰分支停止梯度，扰动分支只向 PEFT 传播辅助梯度。两个辅助视图均关闭 DropPath。每个受微调影响的输出层都采用同一公式，按图、按层等权平均。

```text
T = stopgrad(D(x))
L = L_det(x) + 0.1 · mean_levels,batch [ MSE(D(v), T) / max(mean(T²) + 0.0001 · mean(B(x)²), 1e-8) ]
```

默认的 0.1 和分母下限是初始设置，未调优。分母下限避免初始化时除零。检测监督提供非零学习信号，但无法保证模型不会压低增量幅度。建议同时跟踪增量均方根和源域 AP。扰动为随机增益、通道偏移和局部平滑，不改几何。辅助分支共享冻结前缀，并对可训练块做梯度检查点重算。训练时间增加，无额外推理分支或可训练参数。

## 运行

在项目根目录执行。smoke 仅验证前反向传播。control 和 delta 各自启动一组正式训练，按需分别手动执行。默认自动选择两张空闲卡，每卡一张图，不累积。指定单个卡号时默认每次处理一张图，累积两步，有效 batch 同为 2。单卡和双卡分别保存，梯度归一化和采样顺序可能有差异。两组均用原始 DINOv2 初始化，12 轮，学习率 1e-4，骨干乘 0.1，第 11 轮结束后衰减。每 4 轮只做源域验证。断点续训时保持卡数相同，加 DELTA_RESUME=1。

```bash
bash tools/gift_delta/run.sh smoke
bash tools/gift_delta/run.sh control
bash tools/gift_delta/run.sh delta

# 单卡默认每次一张图，累积两步
TRAIN_GPUS=3 bash tools/gift_delta/run.sh delta
```

在 3 号卡直接处理两张图，每步更新一次，可用以下命令启动和查看进度。

```bash
TRAIN_GPUS=3 DELTA_BATCH=2 bash tools/gift_delta/run.sh delta
tail -f work_dirs/gift_delta/delta_1gpu_acc1_bs2_12ep/launch.log
```

训练通过 nohup 和 setsid 在后台启动。脚本显示进程号和日志路径后即可断开 SSH。重新登录后可用上面的 tail 命令查看进度，按 Ctrl+C 只退出日志查看。服务器重启或系统主动清理进程仍会中断训练。续训时保持卡数和 DELTA_BATCH 相同，确认目录中已有 last_checkpoint，再设置 DELTA_RESUME=1。

## 验证后的模式恢复及配对检查

旧版 GIFT 在第一次验证后没有重新启用适配器 DropPath。保留旧版 control 和 delta 供历史实验复现。新实验可分别使用 control-fixed、delta-fixed，二者都读取 configs/cauvis/gift_delta_modes.py 并使用单独目录。原实验的比较顺序见 [诊断记录](诊断记录.md)。

在项目根目录复核已训练模型，以下命令只做检查和推理。沿用前述源域缓存，需要本机第 12 轮权重。CPU 模式按原图选出的 97 个实例覆盖 85 张图，逐图跳过已完成缓存。若权重或图像改变，请先将旧缓存另存。

```bash
export PYTHONPATH="$PWD/../GIFT:$PWD/tools/gift_delta:$PWD/tools/gift_localization"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
py="$HOME/miniconda3/envs/cauvis/bin/python"
mkdir -p work_dirs/gift_delta/audit_cpu
"$py" tools/gift_delta/check_modes.py
"$py" tools/gift_delta/check_fixed.py
"$py" tools/gift_delta/weights_audit.py
AUDIT_CPU=1 "$py" tools/gift_delta/audit.py
"$py" tools/gift_delta/audit_report.py
```
