# video_processing.py
import cv2
from PyQt5.QtGui import QImage, QPixmap


class VideoProcessor:
    def __init__(self, video_path):
        self.cap = cv2.VideoCapture(video_path)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.current_frame = 0
        self.video_path = video_path
        self.rotation = 0  # Add a rotation attribute initialized to 0

    def get_frame(self, frame_num):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = self.cap.read()
        if ret:
            frame = self.rotate_frame(frame)  # Apply rotation if necessary
            return frame
        return None

    def calculate_new_frame_rotation(self, angle):
        # Update the rotation attribute based on the angle
        self.rotation = (self.rotation + angle) % 360

    def draw_label_on_frame(self, frame, label):
        label_text = self.get_label_text(label)
        # Choose position, font, font scale, color, and thickness as per your UI design
        position = (30, 100)  # Starting position of the text
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 3
        text_color = (0, 0, 0)  # Text color in BGR
        background_color = (255, 255, 255)  # White background
        thickness = 5
        margin = 5  # Margin around the text for the background

        # Calculate the width and height of the text box
        text_size = cv2.getTextSize(label_text, font, font_scale, thickness)[0]
        text_width = text_size[0]
        text_height = text_size[1]

        # Calculate the coordinates of the rectangle to be drawn
        box_coords = (
            (position[0], position[1] + 5), (position[0] + text_width + margin, position[1] - text_height - margin))

        # Draw the rectangle (background)
        cv2.rectangle(frame, box_coords[0], box_coords[1], background_color, cv2.FILLED)

        # Draw the text
        cv2.putText(frame, label_text, (position[0], position[1]), font, font_scale, text_color, thickness)

    def get_label_text(self, label):
        # Update this dictionary according to your actual labels
        label_descriptions = {-1: "Unknown", 0: 'Unlabeled', 1: 'Rest up', 2: 'Going Up', 3: 'Rest down',
                              4: 'Going Down', 5: 'Rest up - 2', 6: 'Going Up - 2', 7: 'Rest down - 2',
                              8: 'Going Down - 2', 9: 'Special'}
        return label_descriptions.get(label, "Unknown")

    def rotate_frame(self, frame):
        # Perform the actual rotation on the frame
        if self.rotation == 90:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif self.rotation == 180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif self.rotation == 270:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame

    def get_frame_pixmap(self, frame_num, label=-1):
        frame = self.get_frame(frame_num)
        if frame is not None:
            self.draw_label_on_frame(frame, label)
            height, width, channel = frame.shape
            bytesPerLine = 3 * width
            qImg = QImage(frame.data, width, height, bytesPerLine, QImage.Format_RGB888).rgbSwapped()
            return QPixmap.fromImage(qImg)
        return QPixmap()

    def navigate(self, step, tags=None):
        previous_frame = self.current_frame
        self.current_frame = max(0, min(self.current_frame + step, self.total_frames - 1))
        frame_pixmap = self.get_frame_pixmap(self.current_frame, tags[self.current_frame] if tags else -1)

        if frame_pixmap.isNull():  # Check if the frame is invalid
            # If the frame is invalid, keep the previous valid frame
            self.current_frame = previous_frame
            frame_pixmap = self.get_frame_pixmap(self.current_frame, tags[self.current_frame] if tags else -1)

        return frame_pixmap

    def release(self):
        self.cap.release()
