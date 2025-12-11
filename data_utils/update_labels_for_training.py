import argparse
import pickle
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from utils.logging_utils import get_logger

logger = get_logger(__name__)

def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--data-path", type=Path, required=True)
    return parser.parse_args()

def main():
    args = _parse_args()
    for data_file in tqdm(args.data_path.rglob("*.pkl")):
        labels_file = data_file.with_suffix(".csv")
        if not labels_file.exists():
            logger.warning(f"Missing {labels_file} - skipping")
            continue
        with open(data_file, "rb") as f:
            data = pickle.load(f)
        labels = pd.read_csv(labels_file, index_col="Frame").squeeze()
        if len(data["labels"]) != labels.shape[0]:
            logger.warning(f"Mismatched number of labels - skipping")
            continue

        data["labels"] = labels.values
        with open(data_file, "wb") as f:
            pickle.dump(data, f)

if __name__ == "__main__":
    main()


