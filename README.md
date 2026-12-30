# SleepZzNet

**Single-channel EEG sleep staging with a residual CNN and a Transformer.** One 30-second epoch goes in per time step. A sequence of predictions comes out, one for each epoch.

[中文说明](README.zh-CN.md) · [Published abstract](https://doi.org/10.1016/j.ijpsycho.2021.07.464) · [PDF](SleepZzNet_paper.pdf) · [Run the demo](#run-the-demo) · [Train on Sleep-EDF](#train-on-sleep-edf)

![Single-channel EEG passes through a shared residual CNN and temporal Transformer to predict W, N1, N2, N3 or REM at each epoch.](docs/model.svg)

**86.1% overall accuracy** on Sleep-EDF, 20 subjects, as reported by **Huiyu Chen**, Zhigang Yin, Peng Zhang and Panfei Liu in the *International Journal of Psychophysiology*, IOP 2021. The published abstract describes a modified ResNet with squeeze-and-excitation. The [backbone here](resnet.py) uses residual blocks without explicit squeeze-and-excitation. This revision has no independently reproduced benchmark score.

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
python -m pip install pytest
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
