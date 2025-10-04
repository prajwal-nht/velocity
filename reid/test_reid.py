import cv2
import os
import numpy as np
from reid.reid_extractor import ReID

def test_reid_crops(crops_dir="example_data/example_crops"):
    """
    Test ReID by loading images from 'crops_dir' and running the ReID model.
    """
    reid = ReID(config_path="reid/reid_config.yaml", debug=True)

    # Collect all images in crops_dir
    filenames = [f for f in os.listdir(crops_dir) if f.lower().endswith(('.jpg','.png','.jpeg'))]
    if not filenames:
        print(f"No image files found in {crops_dir}")
        return

    crops = []
    for fn in filenames:
        path = os.path.join(crops_dir, fn)
        img = cv2.imread(path)
        if img is not None:
            crops.append(img)
        else:
            print(f"Failed to read {path}")

    if not crops:
        print("No valid crops loaded.")
        return

    print(f"Loaded {len(crops)} crops from {crops_dir}. Running ReID...")

    features = reid.infer(crops)
    print(f"Got features shape: {features.shape}")

    # Compute distance matrix among features (optional)
    # shape -> (N, 1, feat_dim) - (1, N, feat_dim) -> broadcast
    dists = np.linalg.norm(features[:, None] - features[None, :], axis=2)
    print("Pairwise distance matrix:\n", dists)

def test_reid_bboxes(frame_path="example_data/single_frame.jpg",
                     bboxes=[(50, 50, 150, 200), (160, 60, 210, 180)]):
    """
    Test ReID by extracting bounding boxes from a single frame.
    """
    reid = ReID(config_path="reid/reid_config.yaml", debug=True)
    frame = cv2.imread(frame_path)
    if frame is None:
        print(f"Failed to read {frame_path}")
        return

    print(f"Loaded frame {frame_path}, shape {frame.shape}. Testing extract_features...")

    feats = reid.extract_features(frame, bboxes)
    print(f"Extracted {len(bboxes)} features, shape={feats.shape}")
    print("Features:\n", feats)

if __name__ == "__main__":
    # Run any test you want
    test_reid_crops()
    # or
    # test_reid_bboxes()