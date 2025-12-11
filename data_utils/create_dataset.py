import argparse
from pathlib import Path
from shutil import copyfile

import pandas as pd
from tqdm import tqdm


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--metadata_path", type=Path, required=True)
    parser.add_argument("-s", "--source_path", type=Path, required=True)
    parser.add_argument("-d", "--dest_path", type=Path, required=True)
    return parser.parse_args()


def main():
    args = _parse_args()
    metadata = pd.read_csv(args.metadata_path, index_col="vid_name")

    for vid_name, row in tqdm(metadata.iterrows()):
        vid_pkl_src_path = args.source_path / row["source"] / f"rack{row['rack_id']}" / f"{vid_name}.pkl" if row[
                                                                                                                 "rack_id"] != -1 else args.source_path / \
                                                                                                                                       row[
                                                                                                                                           "source"] / \
                                                                                                                                       row[
                                                                                                                                           "movement"] / f"{vid_name}.pkl"
        if not vid_pkl_src_path.exists():
            print(f"Missing features file: {vid_pkl_src_path}")
            continue
        vid_pkl_dst_path = args.dest_path / row["source"] / f"rack{row['rack_id']}" / f"{vid_name}.pkl" if row[
                                                                                                                 "rack_id"] != -1 else args.dest_path / \
                                                                                                                                       row[
                                                                                                                                           "source"] / f"{vid_name}.pkl"
        vid_pkl_dst_path.parent.mkdir(exist_ok=True, parents=True)
        copyfile(vid_pkl_src_path, vid_pkl_dst_path)

    copyfile(args.metadata_path, args.dest_path / args.metadata_path.name)


if __name__ == "__main__":
    main()
