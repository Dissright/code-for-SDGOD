# GIFT 梯度能否跨图复用

固定作者公开的检测权重，在晴天源域训练集与测试集各取 64 张含有效标注的不同图像。两组按种子 12341、12342 分别打乱，先训练后测试，排除重复文件名。留出图只和本次梯度筛选分开，历史诊断已经使用过这批数据。原图、亮度值乘 0.4 的低对比度图、半径 6 的圆盘失焦图、JPEG 质量 10 的压缩图共用去噪种子。另用独立去噪种子重复原图。同一原图、同一种子在首张复算两次。所有扰动先作用于原尺寸，再缩放到 640×640。

全模型 eval，仅检测器最外层 training 标志打开以返回 DINO 匹配、编码器、去噪及各层损失。关闭 DropPath，FP32 按原权重求各检测损失之和。只有 32 个 GIFT 模块的 160 个参数张量参与求导。未构造优化器，不执行更新。结束前核对适配器逐值不变。每图梯度暂存在 /dev/shm/gift_grad_yanjianhang_v1，原图及四个版本按图连续排列。持久化的 gram.npz 记录各组精确内积、损失、文件名和标签计数，重算统计不依赖服务器共享内存。共享缓存仅可在权重、源码和输入都相同时续用。

## 统计设计

设 g 为单图损失梯度，u 为其单位方向。训练图方向 d 与留出图方向的余弦越大，表示沿 −d 做无穷小变化时该图损失越倾向于下降。它是当前参数、当前离散匹配与候选选择下的一阶近似，不能等同于实际 AdamW 更新、训练轨迹或 AP。程序只计算内积，没有执行该变化。

- geometry.csv 比较同图和异图的原图对各视图的余弦。energy_pct 为各自梯度平方范数占全参数的比例，按图等权。rotation 含 hra_u、alpha、gate，scaling 含 diag_scale、beta，vectors 排除两类标量。
- individual.csv 仅按 64 张训练图的原图与低对比度梯度余弦一分为二。用每组的原图单位梯度和独立测试图单位梯度逐对取平均。失焦和 JPEG 未参与筛选。这个问题检验的是图像层面的筛选，不能检验所有参数层面的选择方案。
- pooled.csv 对一组图先平均单位梯度再做整体归一化，和独立测试图的梯度逐张计算余弦。clean 使用全部原图，mean 为原图与低对比度的等权平均，high、low 分别为一致性高、低的 32 张原图，带 pair 的行对两视图等权。raw_clean 先平均原始梯度。分组分析时独立计算该组的相似度和排序。组间余弦不能直接解释为组间实际贡献。
- individual 与 pooled 各做 2000 次双样本配对 bootstrap，训练图与测试图分别重采样，同一图片所有视图共享权重，每次重算训练侧中位分组。重复抽中同一训练图会使高维均值向量长度偏大，故另报 held.csv，只重采样测试图，条件于已观测训练方向。cosine 对应均值余弦，loss 为测试图原梯度内积，正值表示沿负方向单位步长的一阶损失下降量。
- shift.csv 将每张图扰动与原图的梯度作差，再跨两组图像算平均余弦。angle 先单位化再作差，raw 用原向量。alt 让测试端用另一随机种子的原图作差，repeat 为纯去噪随机性的对照。所有区间均为 95% 分位区间，未校正多重比较，未覆盖训练随机性。

## 本机复现

从项目根目录执行。重新提取前先核对 0 号卡占用。run.sh 还会检查指定 UUID 的占用和进程锁。现有 gram.npz 足以重复后三个 CPU 步骤。

    mkdir -p work_dirs/gift_grad
    nohup setsid bash tools/gift_grad/run.sh >>work_dirs/gift_grad/probe.log 2>&1 </dev/null &

日志出现 complete 后统计。

    export OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
    /home/yanjianhang/miniconda3/envs/cauvis/bin/python tools/gift_grad/report.py
    /home/yanjianhang/miniconda3/envs/cauvis/bin/python tools/gift_grad/shift.py
    /home/yanjianhang/miniconda3/envs/cauvis/bin/python tools/gift_grad/control.py

附加对照 control.csv 比较原图加扰动和原图加另一个去噪种子的原图，均做两次前向。固定留出图，分别在 64 张训练图中无放回抽取 2、8、32、64 张，每档抽 2000 次。win_fraction 为该批次方向的内积差严格为正的频率。各批之间可以重叠，64 张时只有一个集合。unit 先按图片归一化，留出端按余弦评估。raw 两端均用原始梯度，只把汇总后的训练方向单位化。分位数描述随机批次的波动，不能解释为独立重复训练的置信区间。

## 五种留出扰动上的迁移复核

采集前固定的主检验见[扩展方案](扩展方案.md)。本轮对上轮称为低对比度的乘 0.4 变换使用 dim 这一名称，mid_contrast 才是绕中灰的对比度压缩。训练图三个扰动分别为亮度衰减、半径 6 圆盘失焦、JPEG 质量 10。留出的 channel 按 BGR 顺序加 [32, −16, −32]，noise 使用独立像素的高斯扰动。其余参数见 expand.py。

运行前先核对授权卡空闲和主机 /dev/shm 的缓存。expand.sh 会再核对显存与使用率，只提取新梯度。旧图复核需要第一轮 probe.py 的 v1 缓存，若服务器重启需先重新提取。新梯度按图写入 v2，使用不同的图片和种子。仅在代码、图像和权重均未变化时复用原缓存。在项目根目录执行。

    mkdir -p work_dirs/gift_grad
    nohup setsid bash tools/gift_grad/expand.sh >>work_dirs/gift_grad/expand.log 2>&1 </dev/null &

采集日志出现 extraction complete 后，按下列方式在 CPU 上计算。保存 transfer.npz 后，统计只需要最后一条命令和该文件。

    export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
    py=/home/yanjianhang/miniconda3/envs/cauvis/bin/python
    "$py" tools/gift_grad/check_transfer.py
    "$py" tools/gift_grad/conditioning.py
    "$py" tools/gift_grad/transfer.py
    "$py" tools/gift_grad/transfer_report.py

transfer.csv 中 new 和 prior 用不同的 64 张训练图，共用一组新留出图。mean5 表示五种留出扰动等权。subtract 表示被减去的对照，none 为方向本身。positive_batches 是 32 批中对固定留出集平均值为正的批数。cosine 使用留出损失的单位梯度，loss 保留其长度。所有训练方向均在最后整体单位化。主检验为 new、cosine、mean5、consensus 减 average。用两个独立的多项分布同时重采样训练批次和留出图片，保留同图多视图和各方案间的配对。

- average 为四视图等权平均。consensus 只在三个扰动差值严格同号时保留普通平均的该坐标，其他坐标恢复原图值。equal_norm 在加回原图梯度前将保留部分缩放到未筛选差值的长度。unit_views 先分别单位化每个视图的两图平均梯度。aug_only 是三个扰动的等权平均，缺少原图，clean 只有原图。
- 补充检查未参与主判定。shrink 不筛选，仅把差值缩短到筛选后的长度。angle_match 在原图和普通平均构成的平面内复现筛选结果相对原图的夹角。other_mask 交换相邻两批的筛选掩码。other_center 只在生成掩码时用相邻批次的原图当参照。两个交叉对照都匹配差值长度，按相邻两批一组重采样。direct_sign 只取四视图原始梯度同号的坐标。零差值不计为同号。
- conditioned 前缀表示在归一化前，训练方向逐坐标除以公开权重中带偏差修正的 AdamW 二阶矩平方根加 epsilon。按优化器参数顺序核对全部 469 个张量形状和 160 个适配器张量的参数类型顺序。这是对固定历史尺度的敏感性分析，未模拟动量、梯度裁剪或真实优化步骤。
- transfer_meta.csv 报告坐标比例、差值平方范数比例和方向关系。transfer_shift.csv 的每项先对每张图用扰动原始梯度减原图原始梯度，分别单位化，再对训练与留出两端不同图片的所有配对求平均余弦，按两端图片重采样。mean3 和 mean5 直接平均相应余弦。探索性比较未做多重校正。

另外执行 sensitivity.py 可重新生成 sensitivity.csv。它从五种留出扰动中依次去掉一种，以其余四种等权重算差值与配对区间。该项为看到主结果后的探索性检查。
