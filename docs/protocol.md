# Sleep-EDF benchmark protocol

[Overview](../README.md) · [Tree folds](../results/benchmark.json) · [Temporal folds](../results/temporal.json) · [Source cohort](https://physionet.org/content/sleep-edfx/1.0.0/)

## Cohort and endpoint

The experiment uses the first 20 sleep-cassette subjects (SC400–SC419) in **Sleep-EDF Database Expanded v1.0.0**. All 39 PSG and hypnogram pairs are verified against the PhysioNet SHA-256 manifest. The only signal input is EEG Fpz-Cz at 100 Hz. Each labeled epoch lasts 30 seconds. Merge original stages 3 and 4 into N3. Exclude movement and unscored intervals. Keep up to 30 minutes of wake on each side of the scored sleep period.

**Evaluation is conditional on this reference-defined crop.** This offline study uses future context and unlabeled whole-night statistics. An always-on classifier without annotations faces a different task. The scores describe this cohort and protocol, with no clinical validation.

Every test fold contains two consecutive subject IDs, starting with 00 and 01. Train on the other 18 people. Keep both nights together. Use fixed training budgets and seed 42. Each retained epoch receives one held-out prediction. All headline metrics come from pooled confusion counts, not a mean over the ten fold percentages.

| Class | Epochs | Single-epoch F1 | Ensemble F1 |
| --- | ---: | ---: | ---: |
| W | 8,284 | 82.86% | 88.03% |
| N1 | 2,804 | 23.87% | 49.96% |
| N2 | 17,799 | 86.52% | 88.66% |
| N3 | 5,703 | 87.67% | 88.59% |
| REM | 7,717 | 71.87% | 86.27% |

The largest stage-level F1 gain is N1. It remains the hardest stage. Of its 2,804 examples, 580 were called N2, 474 wake and 417 REM. Accuracy varies from 79.01% to 91.87% across the ten test folds.

## Models

- **Single-epoch trees** use 42 features from the time series, its derivatives and Welch spectrum. LightGBM uses 85 boosting rounds.
- **Context trees** add robust within-night scaling, centered 5- and 21-epoch averages and neighboring features. The 200-feature model uses 125 rounds. The comparison changes both the feature set and training budget. Local means and neighbors stop at annotation gaps.
- **Viterbi control** estimates transition probabilities on contiguous training epochs only, with additive smoothing and a fixed 0.32 transition weight. It has similar pooled accuracy to the context trees, with slightly better macro-F1.
- **Temporal CNN + Transformer** takes the same 200 features, standardizes from training people, then applies three residual convolutions with dilation 1, 2 and 4 and four-head self-attention. Each fold trains for 12 epochs with batch size 64 and inverse frequency raised to 0.35. Blocks span 32 epochs. Replicate the final valid row for padding. Padded rows supply edge context but contribute neither loss nor predictions.
- **Ensemble** averages the class probabilities from context trees and the temporal network, with equal weights. No Viterbi post-processing is applied to the ensemble.

These experiments compare models on a shared cohort. Selecting a favorite from their test scores is exploratory. The original raw-waveform architecture and historical 86.1% paper result are separate. No improvement over that published number is claimed.

## Reproduce from a clean checkout

Use Python 3.12. The measured run used TensorFlow CPU 2.18.1, Keras 3.8.0, NumPy 1.26.4, SciPy 1.17.1, scikit-learn 1.10.0 and LightGBM 4.7.0. Hardware and thread settings can affect the neural results. Allow several GB of local storage. No trained weights or raw EDFs are in this repository.

```bash
python -m pip install -r requirements.txt -r requirements-benchmark.txt
export TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=2 OPENBLAS_NUM_THREADS=1
python download_cohort.py
python prepare_sleepedf.py --data_dir data/edf --output_dir data/real
OMP_NUM_THREADS=3 python benchmark.py
OMP_NUM_THREADS=2 python temporal.py
python plot_results.py
python plot_night.py
```

The downloader resumes by verifying existing files. Skip conversion if the 39 validated NPZs already exist. The scripts regenerate JSON reports and figures. Keep the local `data/oof.npz` from the tree step for the temporal step, and both that file and `data/temporal_oof.npy` for the night plot. The plot shows the first recording in sorted order. Its orange strip marks disagreements at the original epoch indices.

## Attribution

Bob Kemp, [Sleep-EDF Database Expanded](https://doi.org/10.13026/C2X676), version 1.0.0, PhysioNet. Data licensed under [ODC Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/). The sleep-stage reference plot and derived statistics contain information from this database.

## Save a model for an unlabeled night

After the tree benchmark creates the feature cache, fit both components and save a reusable bundle. The example excludes subjects 00 and 01, then scores a night from subject 00.

```bash
python ensemble.py fit outputs/fold0 --exclude-fold 0
python ensemble.py predict outputs/fold0 data/real/SC4001E0.npz outputs/night.csv
```

The bundle includes the LightGBM model, a Keras model and an NPZ containing training subject IDs and scaling statistics. The predictor reads only `x`, scalar `fs` and optional `epoch_index`. Supply a full prepared Fpz-Cz night in the same units as the training EDF files. The output CSV contains one class and five probabilities per retained epoch. If you omit `--exclude-fold`, fitting uses all 20 people. Evaluate that model on independent recordings only.
