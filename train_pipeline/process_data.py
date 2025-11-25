import argparse
import logging

from train_pipeline.ExerciseData import VideoPosePipeline, load_data
from utils.logging_utils import get_logger


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--data_dir", type=str, required=True)
    parser.add_argument("--metadata", dest="metadata_only", action="store_true", default=False)
    parser.add_argument( "--files", type=str, nargs="+", default=None)
    parser.add_argument("--override", dest="override", action="store_true", default=False)

    args = parser.parse_args()
    return args

def main():
    args = _parse_args()
    logger = get_logger(__name__, log_dir="logs", level=logging.DEBUG)
    pipeline = VideoPosePipeline(logger=logger, debug=True)
    full_cache = load_data(args.data_dir, pipeline, metadata_only=args.metadata_only, files_to_load=args.files, override_existing=args.override)
    logger.info(f"Loaded {len(full_cache)} videos.")
    logger.info("Finished loading data")

if __name__ == '__main__':
    main()