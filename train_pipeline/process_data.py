import argparse
import logging
import os
from pathlib import Path

import pandas as pd
import boto3
from botocore.exceptions import ClientError

from train_pipeline.ExerciseData import load_data
from utils.logging_utils import get_logger
from exercise_state_prediction.utils.s3_utils import S3Downloader

logger = get_logger(__name__, log_dir="logs", level=logging.DEBUG)

def _parse_args():
    parser = argparse.ArgumentParser(description='Process video data with optional S3 download')
    parser.add_argument("-d", "--data_dir", type=str, required=True,
                        help="Local directory to store downloaded files and process data")
    parser.add_argument("--metadata", dest="metadata_only", action="store_true", default=False,
                        help="Only process metadata without running the full pipeline")
    parser.add_argument("--files", type=str, nargs="+", default=None,
                        help="Specific files to process (without extension)")
    parser.add_argument("--override", dest="override", action="store_true", default=False,
                        help="Override existing files")
    parser.add_argument("--dest_path", type=Path, default=None,
                        help="Destination path for processed files")
    parser.add_argument("--sources", type=str, nargs="+", default=None,
                        help="Filter by source in metadata")
    parser.add_argument("--movements", type=str, nargs="+", default=None,
                        help="Filter by movement type in metadata")
    parser.add_argument("--types", type=str, nargs="+", default=None,
                        help="Filter by type in metadata")
    parser.add_argument("--metadata_path", type=Path, default=None,
                        help="Path to metadata CSV file")
    parser.add_argument("--s3_bucket", type=str, default=None,
                        help="S3 bucket name for downloading files")
    parser.add_argument("--s3_base_path", type=str, default="",
                        help="Base path in S3 where files are stored")
    parser.add_argument("--resize_to", type=int, nargs=2, default=None,
                        help="Resize videos to given width and height")
    parser.add_argument("--cut_from_left", type=int, default=0,
                        help="Cut frames from left by given number of pixels")
    parser.add_argument("--cut_from_right", type=int, default=0,
                        help="Cut frames from right by given number of pixels")
    parser.add_argument("--cut_from_top", type=int, default=0,
                        help="Cut frames from top by given number of pixels")
    parser.add_argument("--cut_from_bottom", type=int, default=0,
                        help="Cut frames from bottom by given number of pixels")



    args = parser.parse_args()
    return args


def ensure_s3_configured() -> bool:
    """Check if AWS credentials are configured."""
    try:
        boto3.client('s3').list_buckets()
        return True
    except (ClientError, Exception) as e:
        logger.error("AWS credentials not properly configured. Please configure AWS CLI or set environment variables.")
        logger.error(f"Error: {e}")
        return False

def download_from_s3(metadata_df: pd.DataFrame, data_dir: str, bucket_name: str, base_path: str) -> bool:
    """Download required files from S3 based on metadata."""
    if not ensure_s3_configured():
        return False
    
    try:
        downloader = S3Downloader(
            bucket_name=bucket_name,
            base_path=base_path,
            local_base_dir=data_dir
        )
        
        # Create data directory if it doesn't exist
        os.makedirs(data_dir, exist_ok=True)
        
        # Download files
        downloader.ensure_files_exist(metadata_df)
        return True
    except Exception as e:
        logger.error(f"Error downloading files from S3: {e}")
        return False

def main():
    args = _parse_args()
    logger = get_logger(__name__, log_dir="logs", level=logging.DEBUG)
    
    # Load and filter metadata if provided
    if args.metadata_path is not None:
        metadata = pd.read_csv(args.metadata_path)
        if 'vid_name' not in metadata.columns:
            raise ValueError("metadata_path must contain a 'vid_name' column")
            
        if args.sources is not None and 'source' in metadata.columns:
            metadata = metadata[metadata["source"].isin(args.sources)]
        if args.movements is not None and 'movement' in metadata.columns:
            metadata = metadata[metadata["movement"].isin(args.movements)]
        if args.types is not None and 'type' in metadata.columns:
            metadata = metadata[metadata["type"].isin(args.types)]
        
        # If S3 bucket is provided, download required files
        if args.s3_bucket:
            if not download_from_s3(metadata, args.data_dir, args.s3_bucket, args.s3_base_path):
                logger.warning("Skipping S3 download due to errors")
        
        files_to_load = metadata['vid_name'].tolist()
    else:
        files_to_load = args.files
    
    # Process the data
    debug_path = args.dest_path / "debug" if args.dest_path else None
    full_cache = load_data(
        args.data_dir, 
        pipeline=None, 
        metadata_only=args.metadata_only, 
        files_to_load=files_to_load,
        override_existing=args.override, 
        dest_path=args.dest_path, 
        debug_path=debug_path,
        resize_to=args.resize_to,
        cut_from_left=args.cut_from_left,
        cut_from_right=args.cut_from_right,
        cut_from_top=args.cut_from_top,
        cut_from_bottom=args.cut_from_bottom
    )
    
    logger.info(f"Loaded {len(full_cache)} videos.")
    logger.info("Finished loading data")


if __name__ == '__main__':
    main()
