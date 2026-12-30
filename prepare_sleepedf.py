import argparse
import glob
import ntpath
import os
from pathlib import Path

import numpy as np
import pyedflib

from logger import get_logger
from sleepstage import stage_dict

# Have to manually define based on the dataset
ann2label = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,  # Follow AASM Manual
    "Sleep stage R": 4,
    "Sleep stage ?": 6,
    "Movement time": 5,
}


def match_pairs(root):
    def indexed(suffix):
        result = {}
        for path in sorted(glob.glob(os.path.join(root, "*" + suffix))):
            # SC4001E0-PSG.edf and SC4001EC-Hypnogram.edf share the night prefix.
            key = Path(path).name.removesuffix(suffix)[:-1]
            if key in result:
                raise ValueError(f"Duplicate recording for {key}")
            result[key] = path
        return result

    signals = indexed("-PSG.edf")
    annotations = indexed("-Hypnogram.edf")
    if not signals or signals.keys() != annotations.keys():
        raise ValueError(f"Expected paired PSG and Hypnogram files in {root}")
    return [(path, annotations[key]) for key, path in signals.items()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data/sleepedf/sleep-cassette",
        help="File path to the Sleep-EDF dataset.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data/sleepedf/sleep-cassette/eeg_fpz_cz",
        help="Directory where to save outputs.",
    )
    parser.add_argument(
        "--select_ch",
        type=str,
        default="EEG Fpz-Cz",
        help="Name of the channel in the dataset.",
    )
    parser.add_argument(
        "--log_file", type=str, default="info_ch_extract.log", help="Log file."
    )
    args = parser.parse_args()

    pairs = match_pairs(args.data_dir)
    # Never delete a user's recordings or a previous conversion.
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    if list(Path(args.output_dir).glob("*.npz")):
        raise FileExistsError(
            "Choose an output directory without existing NPZ recordings"
        )
    args.log_file = os.path.join(args.output_dir, args.log_file)
    logger = get_logger(args.log_file, level="info")
    select_ch = args.select_ch
    for psg_path, ann_path in pairs:
        logger.info("Loading ...")
        logger.info("Signal file: {}".format(psg_path))
        logger.info("Annotation file: {}".format(ann_path))

        with (
            pyedflib.EdfReader(psg_path) as psg_f,
            pyedflib.EdfReader(ann_path) as ann_f,
        ):
            if psg_f.getStartdatetime() != ann_f.getStartdatetime():
                raise ValueError(f"Start time mismatch for {psg_path}")
            start_datetime = psg_f.getStartdatetime()
            logger.info("Start datetime: {}".format(str(start_datetime)))

            file_duration = psg_f.getFileDuration()
            logger.info("File duration: {} sec".format(file_duration))
            # An EDF data record and a scored sleep epoch may differ in length.
            epoch_duration = 30
            if file_duration % epoch_duration:
                raise ValueError(f"Partial 30 s epoch in {psg_path}")

            # Extract signal from the selected channel
            ch_names = psg_f.getSignalLabels()
            ch_samples = psg_f.getNSamples()
            select_ch_idx = -1
            for s in range(psg_f.signals_in_file):
                if ch_names[s] == select_ch:
                    select_ch_idx = s
                    break
            if select_ch_idx == -1:
                raise Exception("Channel not found.")
            sampling_rate = psg_f.getSampleFrequency(select_ch_idx)
            n_epoch_samples = int(epoch_duration * sampling_rate)
            signals = psg_f.readSignal(select_ch_idx).reshape(-1, n_epoch_samples)
            logger.info("Select channel: {}".format(select_ch))
            logger.info("Select channel samples: {}".format(ch_samples[select_ch_idx]))
            logger.info("Sample rate: {}".format(sampling_rate))

            n_epochs = int(file_duration // epoch_duration)
            if len(signals) != n_epochs:
                raise ValueError(f"Unexpected epoch count in {psg_path}")

            # Generate labels from onset and duration annotation
            labels = []
            total_duration = 0
            ann_onsets, ann_durations, ann_stages = ann_f.readAnnotations()
        for a in range(len(ann_stages)):
            onset_sec = ann_onsets[a]
            duration_sec = ann_durations[a]
            ann_str = "".join(ann_stages[a])

            # Sanity check
            if onset_sec != total_duration:
                raise ValueError(f"Discontinuous annotations in {ann_path}")

            # Get label value
            label = ann2label[ann_str]

            # Compute # of epoch for this stage
            if duration_sec <= 0 or duration_sec % epoch_duration != 0:
                logger.info(f"Something wrong: {duration_sec} {epoch_duration}")
                raise Exception(f"Something wrong: {duration_sec} {epoch_duration}")
            duration_epoch = int(duration_sec / epoch_duration)

            # Generate sleep stage labels
            label_epoch = np.ones(duration_epoch, dtype=np.int32) * label
            labels.append(label_epoch)

            total_duration += duration_sec

            logger.info(
                "Include onset:{}, duration:{}, label:{} ({})".format(
                    onset_sec, duration_sec, label, ann_str
                )
            )
        labels = np.hstack(labels)

        # Remove annotations that are longer than the recorded signals
        labels = labels[: len(signals)]

        # Get epochs and their corresponding labels
        x = signals.astype(np.float32)
        y = labels.astype(np.int32)

        # Select only sleep periods
        w_edge_mins = 30
        nw_idx = np.flatnonzero((y > stage_dict["W"]) & (y <= stage_dict["REM"]))
        if not len(nw_idx):
            raise ValueError(f"No scored sleep in {psg_path}")
        start_idx = nw_idx[0] - (w_edge_mins * 2)
        end_idx = nw_idx[-1] + (w_edge_mins * 2)
        if start_idx < 0:
            start_idx = 0
        if end_idx >= len(y):
            end_idx = len(y) - 1
        select_idx = np.arange(start_idx, end_idx + 1)
        logger.info("Data before selection: {}, {}".format(x.shape, y.shape))
        epoch_index = select_idx
        x = x[select_idx]
        y = y[select_idx]
        logger.info("Data after selection: {}, {}".format(x.shape, y.shape))

        # Remove movement and unknown
        move_idx = np.where(y == stage_dict["MOVE"])[0]
        unk_idx = np.where(y == stage_dict["UNK"])[0]
        if len(move_idx) > 0 or len(unk_idx) > 0:
            remove_idx = np.union1d(move_idx, unk_idx)
            logger.info("Remove irrelavant stages")
            logger.info("  Movement: ({}) {}".format(len(move_idx), move_idx))
            logger.info("  Unknown: ({}) {}".format(len(unk_idx), unk_idx))
            logger.info("  Remove: ({}) {}".format(len(remove_idx), remove_idx))
            logger.info("  Data before removal: {}, {}".format(x.shape, y.shape))
            select_idx = np.setdiff1d(np.arange(len(x)), remove_idx)
            epoch_index = epoch_index[select_idx]
            x = x[select_idx]
            y = y[select_idx]
            logger.info("  Data after removal: {}, {}".format(x.shape, y.shape))

        # Save
        filename = ntpath.basename(psg_path).replace("-PSG.edf", ".npz")
        save_dict = {
            "x": x,
            "y": y,
            "fs": sampling_rate,
            "ch_label": select_ch,
            "start_datetime": start_datetime.isoformat(),
            "epoch_index": epoch_index,
            "file_duration": file_duration,
            "epoch_duration": epoch_duration,
            "n_all_epochs": n_epochs,
            "n_epochs": len(x),
        }
        np.savez(os.path.join(args.output_dir, filename), **save_dict)

        logger.info("\n=======================================\n")


if __name__ == "__main__":
    main()
