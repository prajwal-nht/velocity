from PyQt5.QtWidgets import QApplication
from ui import MainWindow
from video_processing import VideoProcessor
from data_management import TagManager
import os
import sys
import pandas as pd


def main():
    app = QApplication(sys.argv)
    main_window = MainWindow()

    video_processor = None
    tag_manager = None

    def load_video(video_path):
        nonlocal video_processor, tag_manager
        video_processor = VideoProcessor(video_path)
        tag_manager = TagManager(video_processor.total_frames, video_path)
        label = tag_manager.tags[0]
        frame_pixmap = video_processor.get_frame_pixmap(0, label)
        main_window.display_frame(frame_pixmap)

    def navigate(step):
        if video_processor:
            frame_pixmap = video_processor.navigate(step, tag_manager.tags)
            main_window.display_frame(frame_pixmap)

    def tag_frame(tag):
        if video_processor and tag_manager:
            tag_manager.tag_frame(video_processor.current_frame, tag)
            frame_pixmap = video_processor.get_frame_pixmap(video_processor.current_frame, tag)
            main_window.display_frame(frame_pixmap)

    def finish_tagging():
        nonlocal video_processor
        if tag_manager:
            tag_manager.finish_tagging()
            main_window.save_signal.emit()
            update_dataset_csv(video_processor.video_path, video_processor.rotation)

    def update_dataset_csv(video_path, rotation):
        # Assuming you've added the QLineEdit for exercise name as self.exercise_name_input in the MainWindow class
        exercise_name = main_window.exercise_name_input.text()  # Capture the exercise name from the UI

        dataset_path = os.path.join(os.path.dirname(__file__), 'dataset.csv')
        video_name = os.path.splitext(os.path.basename(video_processor.video_path))[0]
        tag_path = os.path.join(os.path.dirname(video_processor.video_path), video_name + '.csv')

        # Check if the dataset.csv exists, if not create it with the appropriate headers
        if not os.path.exists(dataset_path):
            df = pd.DataFrame(columns=['Video Path', 'Rotation', 'Tag Path', 'Exercise Name'])
        else:
            df = pd.read_csv(dataset_path)

        # Check if the current video's path is already in the DataFrame
        if not df[df['Video Path'] == video_path].empty:
            # Update the existing entry
            df.loc[df['Video Path'] == video_path, 'Rotation'] = rotation
            df.loc[df['Video Path'] == video_path, 'Tag Path'] = tag_path
            df.loc[df['Video Path'] == video_path, 'Exercise Name'] = exercise_name
            print(f"Updated entry for {video_path} in the dataset.")
        else:
            # Add new entry to the DataFrame
            new_entry = pd.DataFrame([{
                'Video Path': video_path,
                'Rotation': rotation,
                'Tag Path': tag_path,
                'Exercise Name': exercise_name  # Add this line to include the exercise name
            }])
            df = pd.concat([df, new_entry], ignore_index=True)
            print(f"Added entry for {video_path} to the dataset.")

        # Save the DataFrame back to CSV
        df.to_csv(dataset_path, index=False)

    def save_tags():
        if video_processor and tag_manager:
            video_name = os.path.splitext(os.path.basename(video_processor.video_path))[0]
            csv_path = os.path.join(os.path.dirname(video_processor.video_path), video_name + '.csv')
            tag_manager.save_tags_to_csv(csv_path)

    def close_video():
        main_window.video_label.clear()  # This will clear the video display
        main_window.video_label.hide()  # Optionally, hide the video label

    # Define the rotate_video function
    def rotate_video(angle):
        nonlocal video_processor
        if video_processor:
            video_processor.calculate_new_frame_rotation(angle)  # Update the rotation
            label = tag_manager.tags[video_processor.current_frame]
            # Get the current frame pixmap
            frame_pixmap = video_processor.get_frame_pixmap(video_processor.current_frame, label)
            main_window.display_frame(frame_pixmap)  # Display the rotated frame

    # Connect signals
    main_window.rotate_video_signal.connect(rotate_video)
    main_window.load_video_signal.connect(load_video)
    main_window.navigation_signal.connect(navigate)
    main_window.tag_signal.connect(tag_frame)
    main_window.finish_signal.connect(finish_tagging)
    main_window.save_signal.connect(save_tags)

    main_window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
