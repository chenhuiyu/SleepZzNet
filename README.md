# SleepZzNet

[![CI](https://github.com/chenhuiyu/SleepZzNet/actions/workflows/test.yml/badge.svg)](https://github.com/chenhuiyu/SleepZzNet/actions/workflows/test.yml) [![Last commit](https://img.shields.io/github/last-commit/chenhuiyu/SleepZzNet)](https://github.com/chenhuiyu/SleepZzNet/commits) [![Stars](https://img.shields.io/github/stars/chenhuiyu/SleepZzNet?style=flat)](https://github.com/chenhuiyu/SleepZzNet/stargazers)

**How much does neighboring EEG help classify a 30-second sleep epoch?** In the offline Sleep-EDF comparison, adding temporal context to the tree model raised macro-F1 from **70.56% to 78.46%**.

There are two ways to use this repository.

- **Revisit the original architecture** in [the raw EEG model](#original-research-and-raw-eeg-model). A residual CNN and Transformer produce a label for each epoch in a sequence.
- **Audit the newer benchmark** in [the model comparison](#real-data-benchmark). The headline **85.66% accuracy** belongs to the spectral ensemble. Keep that figure separate when citing the original research.

[中文说明](README.zh-CN.md) · [Published abstract](https://doi.org/10.1016/j.ijpsycho.2021.07.464) · [PDF](SleepZzNet_paper.pdf) · [Run the demo](#run-the-demo) · [Train on Sleep-EDF](#train-on-sleep-edf)

## Real-data benchmark

**85.66% accuracy · 80.30% macro-F1 · 0.804 Cohen’s κ** across 42,307 epochs from 39 nights. Each person appears in the test set once. These results come from the new offline spectral ensemble on [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/).

![Pooled macro-F1 and confusion counts over ten held-out subject folds](docs/benchmark.svg)

| Model | Accuracy | Balanced accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| Single-epoch trees | 79.70% | 70.72% | 70.56% |
| Context trees | 85.14% | 78.14% | 78.46% |
| Context trees + Viterbi | 85.14% | 78.95% | 78.84% |
| Temporal CNN + Transformer | 84.35% | 80.47% | 79.40% |
| Equal-weight ensemble | **85.66%** | **80.47%** | **80.30%** |

N1 improved most, from 23.87% to 49.96% F1. It remains the weakest stage. The evaluation retains up to 30 minutes of wake on either side of annotated sleep. Context includes future epochs and unlabeled statistics from the same night.

[Reproduce the 10 folds](docs/protocol.md#reproduce-from-a-clean-checkout) · [Save and score a model](docs/protocol.md#save-a-model-for-an-unlabeled-night) · [Tree reports](results/benchmark.json) · [Neural and ensemble reports](results/temporal.json)

![Reference, held-out ensemble predictions and errors across the first retained Sleep-EDF night](docs/night.svg)

The example is the first recording in file order. Reference stages and statistics derive from Bob Kemp, [Sleep-EDF Expanded v1.0.0](https://doi.org/10.13026/C2X676), PhysioNet, [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/).

## Original research and raw EEG model

![Single-channel EEG passes through a shared residual CNN and temporal Transformer to predict W, N1, N2, N3 or REM at each epoch.](docs/model.svg)

**86.1% overall accuracy** on Sleep-EDF, 20 subjects, as reported by **Huiyu Chen**, Zhigang Yin, Peng Zhang and Panfei Liu in the *International Journal of Psychophysiology*, IOP 2021. The published abstract describes a modified ResNet with squeeze-and-excitation. The [backbone here](resnet.py) uses residual blocks without explicit squeeze-and-excitation. The new benchmark uses a separate spectral model. The raw EEG demo below checks the historical code path.

## Run the demo

From the repository root, use Python 3.12 in a fresh environment. The demo trains the full network for one epoch on three small synthetic recordings, reloads the best weights and scores a held-out recording. No EDF files or GPU required.

```bash
python -m pip install -r requirements.txt
python run_train.py --demo --output-dir outputs/demo
run=outputs/demo/out_sleepedf_resnet/fold-1
python inference.py "$run" "$run/synthetic/SC4011E0.npz" --output outputs/preview
```

Open `outputs/preview/hypnogram.png` for the predicted stage sequence. Each row of `stages.csv` includes an epoch index, time in seconds, stage and five probabilities. Synthetic scores only check the pipeline. Choose fresh output paths for subsequent runs.

## Train on Sleep-EDF

1. Obtain the [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/) sleep-cassette files. The download script fetches the **full sleep-cassette directory**. Skip it if paired EDF files are already under `data/sleepedf/sleep-cassette/`.
2. Extract Fpz-Cz and align each PSG with the hypnogram for the same night. Existing NPZ files are protected from replacement.
3. Train one zero-based subject fold. The example uses a short training budget.

```bash
python download_sleepedf.py
python prepare_sleepedf.py --select_ch "EEG Fpz-Cz"
python run_train.py --dataset-name sleepedf --folds 10 --fold 0 \
  --epochs 10 --batch-size 8 --sequence-length 10 --seed 9 --output-dir outputs/edf
```

Use `--data-dir` to point to another NPZ directory. `sleepedf` uses [20 subject IDs](sleepedf.txt). `sleepedfx` uses the [expanded list](sleepedfx.txt) and defaults to one epoch per sequence. Set `--sequence-length 10` for temporal context. Each command trains one fold. Run folds 0 through 9 separately for ten-fold evaluation.

| Step | Contract |
| --- | --- |
| [Preparation](prepare_sleepedf.py) | 100 Hz, 3,000 samples per epoch. Merge stages 3 and 4 into N3. Retain up to 30 minutes of wake at either edge. Preserve indices when excluding movement and unknown labels. |
| [Splits](data_load.py) | All nights of a subject stay together. Hold one fold out for testing, then sample validation subjects from the remainder using the seed. |
| [Windowing](data_processing.py) | Form non-overlapping windows inside uninterrupted runs of each night. Drop incomplete tails. Older NPZs without `epoch_index` are treated as contiguous. Reconvert EDFs to retain gaps. |
| [Network](SleepZznet.py) | `(batch, T, 3000)` → shared 1D CNN → `(batch, T, 512)` → learned positions and four-head attention → `(batch, T, 5)`. Each epoch can attend to the whole window. |
| [Training](train.py) | Fit scalar normalization and focal weights on training data only. Select the minimum validation loss and score that checkpoint on the test fold. |

## Inspect a run

Inside `outputs/edf/out_sleepedf_resnet/fold-0/`, `run.json` records subject IDs, files, scaling statistics, class weights and hyperparameters. `history.csv` traces training. `metrics.json` reports epoch-level accuracy, macro-F1, Cohen’s κ and per-stage scores. `confusion.png` shows true classes by row. `predictions.npz` maps predictions back to recordings and epoch indices.

To score another recording, pass its NPZ with `x` of shape `(epochs, 3000)`, scalar `fs=100` and optional `epoch_index`. Inference ignores labels. Keep the channel and units consistent with training.

```bash
python inference.py outputs/edf/out_sleepedf_resnet/fold-0 \
  data/sleepedf/sleep-cassette/eeg_fpz_cz/SC4001E0.npz --output outputs/night
python -m pip install pytest -r requirements-benchmark.txt
python -m pytest -q tests
```

<details>
<summary>Original architecture figures</summary>

![Original SleepZzNet overview](res/2022-04-06-22-31-35.png)
![Single-channel feature extraction](res/单通道特征提取模块.png)
![EEG and EOG extension](res/多通道特征提取模块.png)

</details>

## Citation

```bibtex
@article{CHEN2021S168,
  title = {SleepZzNet: Sleep Stage Classification Using Single-Channel EEG Based on CNN and Transformer},
  author = {Huiyu Chen and Zhigang Yin and Peng Zhang and Panfei Liu},
  journal = {International Journal of Psychophysiology},
  volume = {168},
  pages = {S168},
  year = {2021},
  doi = {10.1016/j.ijpsycho.2021.07.464}
}
```

Related work by Huiyu Chen · [VitEmoNet](https://github.com/chenhuiyu/VitEmoNet) · [OpenBCI eye movement](https://github.com/chenhuiyu/OpenBCI-EOG-Movement)

---

[Project map · 项目地图](https://github.com/chenhuiyu/chenhuiyu.github.io#项目地图--project-map) · [EEG emotion recognition](https://github.com/chenhuiyu/VitEmoNet) · [Eye movement](https://github.com/chenhuiyu/OpenBCI-EOG-Movement)
