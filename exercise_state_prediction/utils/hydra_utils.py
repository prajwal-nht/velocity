import argparse
import sys

import yaml


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-o","--overrides_file", type=str, required=True)
    args = parser.parse_args()
    return args

def apply_overrides():
    args = _parse_args()
    with open(args.overrides_file, 'r') as f:
        overrides = yaml.safe_load(f)
    hydra_args = [f"{key}={value}" for key, value in overrides.items()]
    sys.argv = [sys.argv[0]] + hydra_args