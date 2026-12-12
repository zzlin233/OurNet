# E02｜OurNet 对 DIFT 空间排列及图像来源的依赖

## 实验目标

冻结 OurSet-2 的 seed 197 模型，固定 RGB、阈值 0.5、FP32、batch 1 和 E01 的缺口定义。主比较为原始 DIFT 与空间随机打乱的最终 OR 道路接通率之差。先报告二值头响应和融合结果，再结合附近背景误报、不同场景与跨度解释。沿用已经探索过的官方测试集，只用于机制诊断，后续调参和验证另划开发数据。

| 组 | results.csv 中的名称 | 每图次数 | 操作 |
|---|---|---:|---|
| A | aligned | 1 | 原始特征 |
| B | shift1 | 4 | 上下左右分别循环移动一格，复核 E01 |
| C | shift4 | 4 | 四方向各移四格，网格步距合计 128 输入像素 |
| D | shuffle | 4 | 16×16 的位置随机排列，所有通道共用排列 |
| E | mean | 1 | 每个通道空间均值广播到整张特征图 |
| F | same | 4 | 同场景换图，武汉在同一年内配对 |
| G | cross | 4 | 跨城市换图，武汉三个年份视为同城 |
| H | zero | 1 | 输入特征全零，降维卷积及 BN 仍存在 |

随机种子 197–200。每个种子每种换图条件都使用一一配对，供体来自测试集，每张图只用一次，无自配对。跨城按随机化城市顺序和城内顺序排成环，循环偏移量介于最大城市样本量和其补数之间，保证跨城。此配对未匹配道路密度、传感器或遮挡比例。四次重复衡量干预波动，无法估计不同训练种子的方差。

## 执行

将压缩包传至已有 E01 的仓库根目录。沿用原环境和原始 diagnose_gaps.py。保留原 checkpoint、测试图像和缓存、清单、outputs/e01_alignment/summary.json。检测脚本将比对 E01 脚本文件哈希，请勿更改其换行符。

```bash
conda activate ournet-sydney
cd /opt/data/private/zyt/OurNet-main
python -m zipfile -e OurNet-E02.zip .
python -m unittest discover -s tests -p 'test_diagnose*.py' -v
CUDA_VISIBLE_DEVICES=0 python -u diagnose_dift.py
```

脚本先做完整 1,994 图的对齐推理，要求与 E01 的两张矩阵完全一致。E01 的 reference_exact_match=false 描述 E01 与旧 evaluate.py 的差异，将原样保留，不能当成已通过原评估核验。预检通过后自动进入 23 种条件，合计 47,856 次单图前向。结束时再复核缺口筛选计数、原始接通率、shift1 差值。只想预检可加 --verify-only，后续正式启动需加 --resume。

每图结果原子写入 parts，勿并发写入同一目录。中断后执行以下命令，重新检查全部对齐预测和特征签名，再跳过已完成的图块。更改环境或代码后使用 --output 指定新目录。

```bash
CUDA_VISIBLE_DEVICES=0 python -u diagnose_dift.py --resume
```

## 读取结果

默认输出 outputs/e02_dependency/。先看 results.csv，再查 summary.json 中的 groups.shuffle.F、groups.shuffle.B 和 groups.shuffle.abs_prob_change_pp。B 表示二值头，F 表示最终融合，C 表示固定语义头。各分组名称与分支符号独立。

- F_grr / B_grr 是各条件接通率百分数。delta_pp 均为原始减干预，正数表示原始更好。low、high 是 F 差值的 95% 城市内空间分块 bootstrap 百分位区间，2,000 次，武汉同坐标同块。先在每个缺口内平均干预，再按空间块抽样。区间只反映给定干预和供体配对下的受测区域波动。
- changed_gaps 统计至少一个方向或种子发生变化的不同缺口。wins 和 losses 按缺口与干预配对计数。四方向或四种子不能当作四倍独立样本。by_span 是两端质心直线距离分组，by_scene 是场景分组。four_neighbor 为四邻域敏感性分析。
- occ_recall 是真值遮挡区域被预测为任一道路的比例。near_bg_fpr 是距遮挡区域切比雪夫距离不超过 8 像素的背景误报率。abs_occ_pp 是遮挡区域二值头的平均概率绝对变化。pixel_runs_pct 保留单次结果。
- donors.csv 保存每个受测图块的供体。tiles.csv 与 gaps.csv 分别保存逐图计数及逐缺口接通结果。config.json 和 verified.json 用于恢复核验。
- 若 shuffle 影响 B 但 F 稳定，关注语义分支与融合的掩盖作用。若 shuffle 稳定但换图有影响，检查全局图像信息。若只有 zero 或 mean 退化，需先排查分布偏移。四格平移可能有循环边界伪影。所有这些干预都无法替代无 DIFT 重训或同容量特征对照。
