# SleepZzNet

**用单通道脑电预测整段睡眠的分期。** 一维残差网络从每个 30 秒片段提取局部特征，Transformer 根据相邻片段的上下文，为每个片段预测清醒、N1、N2、N3 或 REM。

[English](README.md) · [论文摘要](https://doi.org/10.1016/j.ijpsycho.2021.07.464) · [原文 PDF](SleepZzNet_paper.pdf)

![从单通道脑电到逐片段睡眠分期](docs/model.svg)

Huiyu Chen、Zhigang Yin、Peng Zhang、Panfei Liu 在 IOP 2021 发表的摘要报告了 **86.1% 的总体准确率**，实验使用 Sleep-EDF 的 20 名受试者。摘要提到 SENet，当前仓库的残差网络没有显式的 SE 模块。新版尚未在完整数据集上复现该结果。

## 先看一张睡眠分期图

在 Python 3.12 虚拟环境中，从仓库根目录运行以下命令。示例用三份合成记录训练一轮，再加载验证损失最低的权重，对留出的记录做推理。

```bash
python -m pip install -r requirements.txt
python run_train.py --demo --output-dir outputs/demo
run=outputs/demo/out_sleepedf_resnet/fold-1
python inference.py "$run" "$run/synthetic/SC4011E0.npz" --output outputs/preview
```

打开 `outputs/preview/hypnogram.png` 查看分期图。`stages.csv` 逐行记录片段编号、起始秒数、预测分期和五类概率。合成数据只用于验证程序能否跑通。重复实验请更换输出目录。

## 用真实数据训练

已将 [Sleep-EDF](https://physionet.org/content/sleep-edfx/1.0.0/) 的 PSG 和 Hypnogram 文件放入 `data/sleepedf/sleep-cassette/` 时，可以跳过第一条下载命令。默认会下载整个 sleep-cassette 目录。

```bash
python download_sleepedf.py
python prepare_sleepedf.py --select_ch "EEG Fpz-Cz"
python run_train.py --dataset-name sleepedf --folds 10 --fold 0 \
  --epochs 10 --batch-size 8 --sequence-length 10 --seed 9 --output-dir outputs/edf
```

- 每段 EEG 为 100 Hz 下的 3,000 个采样点。预处理合并原始 3、4 期，去掉体动和未知标签，保留原始时间索引。
- 每个窗口含 10 个连续片段，即 5 分钟。窗口不会跨夜或跨越已标记的缺口，末尾不足一窗的片段会舍弃。缺少 `epoch_index` 的旧 NPZ 会被视为连续记录。
- 同一人的所有夜晚进入同一组。每次运行一个测试折，完整十折需依次运行 `--fold 0` 至 `--fold 9`。归一化参数和 focal loss 权重只用训练集计算。
- `sleepedf` 使用 20 人名单。`sleepedfx` 使用扩展名单，默认序列长度为 1，若要建模上下文可指定 `--sequence-length 10`。

`outputs/edf/out_sleepedf_resnet/fold-0/` 下的 `run.json` 保存人员划分和训练配置。`metrics.json` 汇总准确率、宏平均 F1、Cohen’s κ 和各期指标。`predictions.npz` 可用于定位某一晚的错误预测。

推理只需训练目录和 NPZ 文件，其中 `x` 的形状为 `(片段数, 3000)`、`fs=100`，可选字段 `epoch_index` 表示原始片段编号。更多示例和引用见 [英文说明](README.md)。
