# 从 DINOv2 到 GIFT 的跨视图实例关系

只使用公开 GIFT 权重和晴天源域配对图。实验过程中没有训练、反传、目标域评估或测试时更新。本目录依赖同级 gift_contrast 的脚本和本机历史缓存。结论和限制见 [实验记录](实验记录.md)。

## 比较设计

- 关闭 GIFT 的全部旋转与缩放更新记作 off，打开记作 gift。两者共用同一套通道映射、编码器和检测头。核对公开权重中骨干的全部 343 个预训练张量与本地转换权重相同。off 用来观察已训练模型对适配器的依赖，不能代替独立训练的冻结基线。
- 晴天源域 996 张验证图按文件名排序，以种子 7281 打乱。原 128 张参考集没有合格的 motor 实例，故扩大到前 384 张，只用其中 1700 个清晰实例作为固定参考。其余 612 张检验，全部 4101 个非忽略标注用于 AP。早期项目已经使用过这些图。前 48 张检验图还用于本轮流程核查，部分分析另外报告排除它们后的结果。
- 复用 gift_contrast 的 40×40 网格。框内仅对没有接触其他有效或忽略标注的格子按面积池化。框外扩两格并剔除接触任一标注的格子得到邻域。两者面积均至少一格。特征检验偏向较大、较孤立的实例。
- 抽取编号 7、11、15、23 的骨干块输出、Neck 和 DINO Encoder 输出。后两者将四尺度分别还原至 40×40 后拼接通道，高分辨率用面积平均，低分辨率用最近邻。对所有位置使用相同池化掩码。网络以 FP32 运行，池化后缓存 FP16，统计时转回 FP32 或 FP64。编号 7 是无适配器负对照，两个分支必须相同。每 16 张选首图，合格时对原图、低对比度、失焦的两分支复算检测输出，与历史 900 个框及其七类分数核对。偏色只提取特征。

## 统计量如何读

1. inner 为框内向量，centered 减去对应分支清晰参考集的框内向量均值，local 为框内减邻域。三者分别做单位长度归一化。
2. id_top1 衡量同一物体的清晰向量能否胜过 1700 个跨图参考物体。scene_top1 只和同图同类别的其他实例比，要求存在这样的实例。neighbors 是扰动前后 10 个最近清晰参考实例的交集比例。self_cos 为自身跨视图余弦相似度。
3. 每个检验框按对数宽高欧氏距离，在每类中选 5 张不同参考图的最近尺寸实例。每类 5 个余弦相似度的均值为该类参考分。class_margin 为正确类减最强其余类，correct 为分差严格为正的比例，auc 为 5 个同类与 30 个异类逐对比较的胜率。这是有标注的离线诊断。参考样本数量有限，尤以 motor 和 rider 为甚，各只有 6 个实例，尺寸最近也可能相差很远。
4. visible.py 用各层 1×1 卷积矩阵 W 的行空间和零空间分解框内向量。drift_over_spread 是跨视图变化的平方和除以清晰检验实例相对清晰参考均值的离差平方和。conv 直接应用 W，未应用归一化。零空间只针对这一层直接通向 Neck 的路径，中间层还会通过后续骨干块影响检测。
5. 检测使用七类等权 VOC 11 点 AP50。逐实例诊断复用 gift_transfer 口径，框的连续坐标 IoU 至少为 0.5，且该目标是同类中 IoU 最大的标注。score 为合格候选中正确类最高分，winner_margin 在任意类最高分的合格候选上取正确类减最强错误类，iou_margin 改按 IoU 选候选。缺框记零。iou 为 900 个候选的最大 IoU。框和预测随干预重新计算。
6. paired 表中的 diff 为 gift 减 off，interaction 再减去清晰图上的对应差值。micro 按实例等权，macro 按七类等权。比例、分差、余弦和 IoU 均乘 100。link 表以每个指标的双重差分解释检测指标变化，控制冻结分支的变化、清晰起点、类别和对数框宽高及其平方。within_image 在图内去均值，仅使用多实例图。系数按特征的一倍标准差报告。回归只衡量关联。

## 利用历史干预检验指标

令 B 为 off、F 为 gift，D = F − B，x 为清晰图，v 为同图扰动。在每张图每个尺度的整幅映射上，以下干预已经由 ../gift_delta/probe.py 运行并缓存检测候选。

- aligned 为 B(v) + D(x)，即换入清晰的适配器增量。
- generic 为 F(v) + a · [B(x) − B(v)]，即补入清晰的冻结特征差。a 取两种改变量的整图范数之比，使两种干预的改变量在该尺度等长。具体目标内部及通道压缩后不保证等长。
- shift 为把 aligned 的改变量横纵各平移半幅后再加回 F(v)。只复算检测指标。

replay.py 利用空间重采样、池化和上述线性组合的关系，在插值前近似还原前两种干预的框内描述符，得到对应检索指标。检测结果始终来自当时运行全模型产生的缓存。raw_magnitude 与 conv_magnitude 分别为局部改变量在通道压缩前后的长度，以同视图 aligned 的平均长度作为 100。paired_replay 回归同时放入类别分差、近邻重合度、自身余弦与上述两个长度的干预差，控制类别、对数宽高及其平方，以及原图和扰动下未干预 GIFT 的分数与 IoU。只比较同一实例的两种处理。

rivals.py 检验错误类别变化的具体对应关系。先对两种干预的每类参考分做差，再对检测候选逐类取 logit 做差。两组均去掉真实类别，在剩余类别内去均值、归一化，取余弦。零变化记零，缺框排除。负对照把特征和检测分数改配到其他图的同类目标，按真实类别内所有异图有序对求平均，再按目标数量加权。另报去掉 car 这一维、只看非车实例和换用最高 IoU 框的敏感性。该表保留原始余弦单位。switch.py 将同样的计算应用于常规 off 与 gift 的扰动减原图，以及 gift 的变化减去 off 的变化。这里每个分支均使用自己的清晰参考库。没有用这些参考分改变预测。

区间为固定参考库下对 612 张检验图做 1000 次配对 bootstrap 的 2.5% 和 97.5% 分位数，回归用按图聚类的三明治标准误和正态近似。未覆盖参考库、权重和训练随机性，未校正多重比较。按真实框选样、清晰参照和错误类别分析只用于诊断。

## 本机运行

从项目根目录执行。依赖相邻 GIFT 目录及公开权重、checkpoints/dinov2_converted_640.pth 和 work_dirs 下的 pseudo_val、size_gift、gift_contrast、gift_transfer、gift_delta、paired_ranking、scale_swap、query_stages 缓存与本机 VOC 评测库。先核对 0 号卡空闲。提取按图片原子落盘，使用同一模型和输入才可复用已有结果。只保存池化向量。

	dir=work_dirs/gift_relations
	mkdir -p "$dir"
	export PYTHON=/home/yanjianhang/miniconda3/envs/cauvis/bin/python
	export PYTHONPATH="$PWD/../GIFT:$PWD/tools/gift_delta:$PWD/tools/gift_localization"
	export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
	export CUDA_VISIBLE_DEVICES=GPU-1e5c0def-8c60-3f5f-3f6b-9ad47e1e5e23
	nohup setsid bash -c '"$PYTHON" -u tools/gift_relations/extract.py && bash tools/gift_relations/summary.sh' > "$dir/run.log" 2>&1 </dev/null &

仅重算统计可运行 bash tools/gift_relations/summary.sh。完整统计取后缀 996 的文件以及 switch.csv、ap.csv。小样本文件只供流程检查。

## 同一目标两种干预的排序检验

choice.py 排除最先核查的 48 张检验图，固定使用后 564 张。依据某个框内指标在 aligned 和 generic 之间选较大的一项，平局各取一半。agreement 为该选择和检测指标高低方向的一致率，任一平局算半次。gain_generic 为相对一律选 generic 的平均变化，gain_self_cos 为相对按自身相似度选择的变化。gain_random 与相同选择比例但和目标独立的随机选择期望比较。仅计算同一个框的成对结果，整幅图上的物体可能选择不一致，不能据此计算可部署 AP。选择需要真值框和清晰图，目的是检验诊断量的解释能力。区间以 564 张图为单位做 1000 次配对 bootstrap。

## 分数分解与候选匹配

decompose.py 与 matched.py 也使用后 564 张。只保留比较的两个分支均有合格框的实例。分数分解把选中候选的正确类 logit 写为七类 logit 均值加正确类相对均值的差，另用最强错误类替换均值作敏感性检查。分别改变两个分量，取两种顺序的平均边际贡献，每个样本都验证贡献之和还原 sigmoid 概率差。没有重新计算候选或 AP。

候选匹配以两分支各自的最高分合格候选为参照，在对方所有合格候选中找空间 IoU 最大的候选，分别算 generic 减 aligned 的正确类分数，最后两个方向等权。slack01 和 slack02 允许与最优匹配 IoU 相差至多 0.01 或 0.02，在容许集合里按任意类最高分选框。selection 是最严格匹配下的剩余差值，受候选密度、重复框和匹配规则影响，不能作因果分解。匹配不保证同一个查询。

## 固定查询的交叉推理

cross.py 另用固定顺序前 128 张晴天图做小样本诊断。这批图曾用于前述清晰参考库，交叉推理本身不使用参考库、参考分或真值。输入为相同的低对比度或失焦图。0 为未干预 GIFT，A 换入原图的微调增量，B 等整图范数补入原图的冻结特征差。两字母编码中，第一位提供解码器初始参考框及排序，第二位提供编码器空间特征。学习到的查询向量在推理时相同。00、AA、BB 与历史输出逐图核对。AB 和 BA 为反向交换，0A 和 0B 使用完全相同的未干预初始化。

- fixed 用 00 在每个目标的合格候选中按任意类最高分选查询，fixed_iou 改用 00 的最高 IoU 合格候选。只在 00 无合格候选时排除目标。对 0A、0B 直接读取同一序号的最终预测，不按新分数重选，也不按新 IoU 过滤。初始参考框和查询序号固定，解码后的框仍会随特征改变。
- reselect 对每个条件独立选择合格候选，没有合格框时按零计。best_iou 取所有候选与真值的最高 IoU。score 为选定候选上的真实类概率，margin 为该概率减最高竞争类概率，iou 为选定框的 IoU，cover 记录该候选是否合格。fixed 的 correct 只看该查询的类别是否正确，不要求新框仍合格。比例及分数乘 100。detector 使用所有图的正常 Top-300 输出计算 AP，不使用真值选查询。
- memory 为 [(AB−AA)+(BB−BA)]/2，reference 为 [(BA−AA)+(BB−AB)]/2。两者的和恰为 BB−AA。这是对两种替换顺序取平均的描述性分解，不能外推成训练效果。按图 2000 次配对重采样，AP 七类均值的区间只用类别齐全的重采样。小样本稀有类别导致该区间不稳定。

复用本节前面列出的环境变量，先检查授权卡空闲。单独执行如下命令，输出写入 work_dirs/gift_relations。文件按 8 张一批落盘。

	nohup setsid bash -c '"$PYTHON" -u tools/gift_relations/cross.py --end 128 && "$PYTHON" -u tools/gift_relations/cross_report.py --end 128' > work_dirs/gift_relations/cross_run.log 2>&1 </dev/null &

复核剩余 868 张使用 tools/gift_relations/confirm.sh。该脚本检查指定卡占用并加锁，复用 /dev/shm/gift_relations_yanjianhang_128_996 分批缓存，服务器重启后临时缓存会消失。进度日志首列是含前 128 张的累计序号，减去 128 得到本批已处理图数。推理结束后自动生成 work_dirs/gift_relations/cross_report_128_996.csv，日志以 report complete 结束。若只需重新统计且临时缓存尚在，可执行下列命令。

	"$PYTHON" tools/gift_relations/cross_report.py --start 128 --end 996 --cache /dev/shm/gift_relations_yanjianhang_128_996

## 解码后交换与补偿诊断

所有表使用上节的后 868 张源域图。前五个脚本只在 CPU 上读共享内存里的 109 份预测缓存，最后两个使用项目盘已有的池化特征与正常前向检测记录。沿用前面的 Python 环境，逐个执行。

    export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
    for name in output_swap output_quality output_parts output_rank_control output_logits compensation rank_gate; do
        "$PYTHON" "tools/gift_relations/$name.py" || break
    done

- output_swap.csv 中 ref 是共同的解码器初始化。term 为 ap 时 pair 的第一位是最终七类分数来源，第二位是最终坐标来源。其他行的 pair 表示从第一组变为第二组。对每张图的 900 个查询交叉组合再取 Top-300，按七类等权 VOC 11 点 AP50 计算。原始分支逐类与 cross_report_128_996.csv 对齐。scores 和 boxes 各自是先换与后换的两种边际差值均值。output_rank.csv 另报连续插值 AP，按类取前 N 个未忽略预测，N 等于该类标注数，统计正确与五种误检所占百分比。
- output_quality.csv 固定 00 初始化与几何。margin、right 按 00 的最高分合格查询统计，子组 margin_contribution 用全体目标数作分母。fg 是每个目标在 00 合格集合中各分支最高正确类分数。bg_inversion 与其他图片上同类最高背景分数逐对比较，平局计半，两个图的权重都参与重采样。背景与全部标注含忽略框的连续 IoU 均小于 0.1。loc 和 loc_pass 在 00 同类归属且 IoU 至少 0.1 的查询中按各组正确类分数重选，统计所选框的原 IoU 和达到 0.5 的比例。within_class_r 对 00 最高分合格查询的正确类分数与 00 IoU 分别去类别均值后计算总体 Pearson 相关。相关系数为原值，其余乘 100。
- output_parts.csv 以 00 的坐标按 VOC 含端点 IoU 划分每个查询的每一类。eligible 表示该类最匹配标注有效且 IoU 至少 0.5，含潜在重复框。background 表示所有标注含忽略框 IoU 均小于 0.1。other 为剩余。对三组分数的八种替换子集重新取 Top-300 算 AP，按全部替换顺序平均贡献。output_rank_control.csv 把 other 中对异类有效框 IoU 至少 0.5 且对本类有效框不足 0.5 的项另列为 wrong_class。residual 仍混有位置不准和忽略区域等情形。matched 将干预分数按类别在全部图片及查询中单调映射到 00 的分数分位数，同分取中间排名。类内顺序保留，跨类 Top-300 可能变化。仅用于诊断，分组利用标注，分位数映射也利用了整批预测。
- output_logits.csv 固定 00 坐标，取七类 sigmoid 的逆变换。将每个查询的 logit 向量写成公共标量加相对向量。标量分别使用均值、logsumexp、最大值，替换标量不改变该查询内类别顺序和 logit 两两差值。带 only 的行只替换一个分量，其他贡献取两个顺序的平均。重组本身不使用标注，但 A、B 仍需要配对清晰图。以上各差值的 95% 区间沿用固定查询报告的 2000 次按图配对重采样。
- compensation.csv 比较常规关闭和开启适配器，使用其余 868 张中符合池化要求的 3937 个实例。各点位的冻结漂移 u 与适配漂移 f 分别为扰动减清晰，增量变化 v=f−u。opposition 为 −cos(u,v)，log_shrink 为 log(‖u‖/‖f‖)。unit 先把每个视图各分支的向量归一化再做差。compensation_link.csv 的响应是开启减关闭适配器的扰动变化之差。rank 为前景分数超过异图同类难背景的比例，参考背景库随模型与视图变化，推断时视作固定。无合格候选时前景分数为零。控制类别、对数宽高及平方、两分支原图正确类分数与最佳 IoU、冻结分支扰动分数与最佳 IoU、log‖u‖。opposition 另控制 log‖v‖。within 再去除图内均值。系数按预测变量增加一个总体标准差报告，图像聚类稳健标准误。多项探索均未做多重比较校正。
- rank_gate.csv 用常规 off 和 gift 的 900 查询记录。配对单位为目标与另一张图上的同类最强背景。shared 要求两分支原图中前景分数都严格高于背景，close 还要求两分支原图前景减背景的分差相差至多 0.05。扰动下背景反超计 1，平局计 0.5。eligible 要求两分支在原图和相应扰动下都有合格框，stable_best_iou 另要求两分支各自的最佳 IoU 变化不超过 0.05。all 含扰动后缺框的目标，缺框前景分数为零。两端图片同时按配对 bootstrap 权重计数，排除同图。前景和背景随分支和视图各自重选，固定的是目标和负例图的对应关系。
