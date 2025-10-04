import cv2
import logging
from video_handler import VideoHandler

def test_video_handler_basic():
    """
    Simple test to verify VideoHandler can read a few frames.
    """
    # Option 1: Use the default config in video_config.yaml
    vh = VideoHandler()
    vh.reset()

    # Option 2: Or pass a different config path if you like
    # vh = VideoHandler(config_path="video_handler/video_config_dev.yaml")

    frame_count = 0
    max_frames_to_test = 50

    while True:
        frame = vh.read_frame()
        if frame is None:
            print("No more frames or read error.")
            break
        frame_count += 1

        # (Optional) Show frame in a window for debugging
        # cv2.imshow("TestVideoHandler", frame)
        # if cv2.waitKey(1) & 0xFF == ord('q'):
        #     break

        if frame_count >= max_frames_to_test:
            print(f"Reached {max_frames_to_test} frames. Stopping.")
            break

    vh.release()
    print(f"Test done. frames read: {frame_count}")

if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    test_video_handler_basic()
