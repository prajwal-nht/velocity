import os
import boto3
from pathlib import Path
from typing import Optional, List, Tuple
import logging
from botocore.exceptions import ClientError
from tqdm import tqdm

logger = logging.getLogger(__name__)

class S3Downloader:
    def __init__(self, bucket_name: str, base_path: str, local_base_dir: str):
        """
        Initialize S3 downloader with bucket and base paths.
        
        Args:
            bucket_name: Name of the S3 bucket
            base_path: Base path in S3 where files are stored (e.g., 'videos/')
            local_base_dir: Local directory to download files to
        """
        self.s3 = boto3.client('s3')
        self.bucket_name = bucket_name
        self.base_path = base_path.rstrip('/') + '/' if base_path else ''
        self.local_base_dir = Path(local_base_dir)
        self.local_base_dir.mkdir(parents=True, exist_ok=True)
        
    def _get_s3_path(self, rack_id: str, vid_name: str, ext: str) -> str:
        """Generate S3 path for a video or CSV file."""
        return f"{self.base_path}rack{rack_id}/{vid_name}.{ext}"
    
    def _get_local_path(self, rack_id: str, vid_name: str, ext: str) -> Path:
        """Generate local path for a video or CSV file."""
        return self.local_base_dir / f"rack{rack_id}" / f"{vid_name}.{ext}"
    
    def _download_file(self, s3_key: str, local_path: Path) -> bool:
        """Download a single file from S3 if it doesn't exist locally."""
        local_path.parent.mkdir(parents=True, exist_ok=True)
        
        if local_path.exists():
            logger.debug(f"File already exists locally: {local_path}")
            return True
            
        try:
            logger.info(f"Downloading {s3_key} to {local_path}")
            with open(local_path, 'wb') as f:
                self.s3.download_fileobj(self.bucket_name, s3_key, f)
            return True
        except ClientError as e:
            if e.response['Error']['Code'] == '404':
                logger.warning(f"File not found in S3: {s3_key}")
            else:
                logger.error(f"Error downloading {s3_key}: {e}")
            return False
    
    def download_video_and_csv(self, rack_id: str, vid_name: str) -> Tuple[Optional[Path], Optional[Path]]:
        """
        Download video and corresponding CSV file if they don't exist locally.
        
        Returns:
            Tuple of (video_path, csv_path) if both files exist or were downloaded successfully,
            (None, None) otherwise.
        """
        # Try different video extensions
        video_exts = ['mp4', 'mov', 'avi']
        video_path = None
        
        for ext in video_exts:
            s3_video_key = self._get_s3_path(rack_id, vid_name, ext)
            local_video_path = self._get_local_path(rack_id, vid_name, ext)
            
            if self._download_file(s3_video_key, local_video_path):
                video_path = local_video_path
                break
        
        if not video_path:
            logger.error(f"Could not find video file for rack{rack_id}/{vid_name} with any extension")
            return None, None
        
        # Download corresponding CSV
        s3_csv_key = self._get_s3_path(rack_id, vid_name, 'csv')
        local_csv_path = self._get_local_path(rack_id, vid_name, 'csv')
        
        if not self._download_file(s3_csv_key, local_csv_path):
            logger.error(f"Could not find CSV file for rack{rack_id}/{vid_name}")
            return None, None
            
        return video_path, local_csv_path
    
    def ensure_files_exist(self, metadata_df, rack_id_col: str = 'rack_id', vid_name_col: str = 'vid_name') -> List[Tuple[Path, Path]]:
        """
        Ensure all video and CSV files in the metadata exist locally, downloading them if needed.
        
        Args:
            metadata_df: DataFrame containing rack_id and vid_name columns
            rack_id_col: Name of the column containing rack IDs
            vid_name_col: Name of the column containing video names (without extension)
            
        Returns:
            List of tuples (video_path, csv_path) for successfully downloaded files
        """
        results = []
        
        for _, row in tqdm(metadata_df.iterrows(), total=len(metadata_df), desc="Downloading files from S3"):
            rack_id = str(row[rack_id_col])
            vid_name = str(row[vid_name_col])
            
            video_path, csv_path = self.download_video_and_csv(rack_id, vid_name)
            if video_path and csv_path:
                results.append((video_path, csv_path))
            
        return results
