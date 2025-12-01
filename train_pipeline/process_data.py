import argparse
import logging
from pathlib import Path

import pandas as pd

from train_pipeline.ExerciseData import VideoPosePipeline, load_data
from utils.logging_utils import get_logger


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--data_dir", type=str, required=True)
    parser.add_argument("--metadata", dest="metadata_only", action="store_true", default=False)
    parser.add_argument("--files", type=str, nargs="+", default=None)
    parser.add_argument("--override", dest="override", action="store_true", default=False)
    parser.add_argument("--dest_path", type=Path, default=None)
    parser.add_argument("--sources", type=str, nargs="+", default=None)
    parser.add_argument("--movements", type=str, nargs="+", default=None)
    parser.add_argument("--metadata_path", type=Path, default=None)


    args = parser.parse_args()
    return args


def main():
    args = _parse_args()
    logger = get_logger(__name__, log_dir="logs", level=logging.DEBUG)
    if args.metadata_path is not None:
        metadata = pd.read_csv(args.metadata_path, index_col="vid_name")
        if args.sources is not None:
            metadata = metadata.loc[metadata["source"].isin(args.sources)]
        if args.movements is not None:
            metadata = metadata.loc[metadata["movement"].isin(args.movements)]
        files_to_load = metadata.index.tolist()
    else:
        files_to_load = args.files
    debug_path = args.dest_path / "debug" if args.dest_path else None
    full_cache = load_data(args.data_dir, pipeline=None, metadata_only=args.metadata_only, files_to_load=files_to_load,
                           override_existing=args.override, dest_path=args.dest_path, debug_path=debug_path)
    logger.info(f"Loaded {len(full_cache)} videos.")
    logger.info("Finished loading data")


if __name__ == '__main__':
    main()
