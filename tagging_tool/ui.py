from PyQt5.QtWidgets import QMainWindow, QWidget, QPushButton, QVBoxLayout, QHBoxLayout, QLabel, \
    QLineEdit, QFileDialog, QComboBox, QSizePolicy
from PyQt5.QtCore import pyqtSignal, Qt, QTimer
import os


class MainWindow(QMainWindow):
    # Signals
    load_video_signal = pyqtSignal(str)
    navigation_signal = pyqtSignal(int)
    tag_signal = pyqtSignal(int, str)  # Include both numeric tag and descriptive text
    finish_signal = pyqtSignal()
    save_signal = pyqtSignal()
    rotate_video_signal = pyqtSignal(int)  # Signal for rotation

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Video Frame Tagger")
        self.setGeometry(100, 100, 800, 600)
        self.setup_ui()
        self.is_playing = False
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.play_next_frame)

    def setup_ui(self):
        layout = QVBoxLayout()

        # Create a horizontal layout for the video path input, browse, and load video buttons
        video_path_layout = QHBoxLayout()

        # Video path input
        self.video_path_input = QLineEdit(self)
        self.video_path_input.setPlaceholderText("Enter path to video")
        video_path_layout.addWidget(self.video_path_input)

        # Browse button
        self.browse_btn = QPushButton("Browse", self)
        self.browse_btn.clicked.connect(self.browse_video)
        video_path_layout.addWidget(self.browse_btn)

        # Load video button
        self.load_video_btn = QPushButton("Load Video", self)
        self.load_video_btn.clicked.connect(self.load_video)
        video_path_layout.addWidget(self.load_video_btn)

        # Add the horizontal layout to the main layout
        layout.addLayout(video_path_layout)

        # Video display label
        self.video_label = QLabel(self)
        self.video_label.setAlignment(Qt.AlignCenter)
        # Remove or comment out the setFixedSize line
        # self.video_label.setFixedSize(640, 480)  # Remove this line
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)  # Allow label to expand

        layout.addWidget(self.video_label)

        # Rotate video buttons in a horizontal layout
        rotate_layout = QHBoxLayout()
        self.rotate_left_btn = QPushButton("Rotate Left", self)
        self.rotate_left_btn.clicked.connect(lambda: self.rotate_video_signal.emit(-90))
        rotate_layout.addWidget(self.rotate_left_btn)

        self.rotate_right_btn = QPushButton("Rotate Right", self)
        self.rotate_right_btn.clicked.connect(lambda: self.rotate_video_signal.emit(90))
        rotate_layout.addWidget(self.rotate_right_btn)

        # Exercise name input
        self.exercise_name_input = QLineEdit(self)
        self.exercise_name_input.setPlaceholderText("Enter exercise name")
        layout.addWidget(self.exercise_name_input)

        # Add the horizontal layout to the main layout
        layout.addLayout(rotate_layout)

        # Navigation and tagging controls
        self.setup_navigation(layout)

        # # Finish and save button
        # self.finish_btn = QPushButton("Finish Tagging", self)
        # self.finish_btn.clicked.connect(lambda: self.finish_signal.emit())
        # layout.addWidget(self.finish_btn)

        # Set the central widget and layout
        central_widget = QWidget()
        central_widget.setLayout(layout)
        self.setCentralWidget(central_widget)

    def setup_navigation(self, layout):
        navigation_layout = QHBoxLayout()

        # Finish and save button
        self.finish_btn = QPushButton("Finish Tagging", self)
        self.finish_btn.clicked.connect(lambda: self.finish_signal.emit())
        navigation_layout.addWidget(self.finish_btn)

        # Button to move back by 5 frames
        self.back_5_frames_btn = QPushButton("<< 5 Frames", self)
        self.back_5_frames_btn.clicked.connect(lambda: self.navigation_signal.emit(-5))
        navigation_layout.addWidget(self.back_5_frames_btn)

        # Button to move back by 1 frame
        self.back_frame_btn = QPushButton("< 1 Frame", self)
        self.back_frame_btn.clicked.connect(lambda: self.navigation_signal.emit(-1))
        navigation_layout.addWidget(self.back_frame_btn)

        # Button to start/pause the video playback
        self.play_pause_btn = QPushButton("Play/Pause", self)
        # The play_pause method should be defined to handle the video playback
        self.play_pause_btn.clicked.connect(self.play_pause)
        navigation_layout.addWidget(self.play_pause_btn)

        # Button to move forward by 1 frame
        self.forward_frame_btn = QPushButton("1 Frame >", self)
        self.forward_frame_btn.clicked.connect(lambda: self.navigation_signal.emit(1))
        navigation_layout.addWidget(self.forward_frame_btn)

        # Button to move forward by 5 frames
        self.forward_5_frames_btn = QPushButton("5 Frames >>", self)
        self.forward_5_frames_btn.clicked.connect(lambda: self.navigation_signal.emit(5))
        navigation_layout.addWidget(self.forward_5_frames_btn)

        # Dropdown menu for selecting tags with descriptive names
        self.tag_descriptions = {0: 'Unlabeled', 1: 'Rest up', 2: 'Going Up', 3: 'Rest down',
                                 4: 'Going Down', 5: 'Rest up - 2', 6: 'Going Up - 2', 7: 'Rest down - 2',
                                 8: 'Going Down - 2', 9: 'Special'}
        self.tag_selector = QComboBox(self)
        self.tag_selector.addItems(self.tag_descriptions.values())  # Add descriptive names to the combo box
        navigation_layout.addWidget(self.tag_selector)

        # Button for tagging the current frame
        self.tag_btn = QPushButton("Tag Frame", self)
        # When clicked, send the numeric tag value and the descriptive text
        self.tag_btn.clicked.connect(lambda: self.tag_signal.emit(
            list(self.tag_descriptions.keys())[self.tag_selector.currentIndex()],  # Numeric tag
            self.tag_selector.currentText()  # Descriptive text
        ))
        navigation_layout.addWidget(self.tag_btn)

        layout.addLayout(navigation_layout)

    def browse_video(self):
        # Open a QFileDialog to browse for video files
        # Set the default directory to the project directory or a subdirectory like 'data'
        default_dir = os.path.abspath(os.path.join(os.path.dirname(__file__)))
        if not os.path.exists(default_dir):
            default_dir = os.path.expanduser("~")  # Fallback to the user's home directory

        video_path, _ = QFileDialog.getOpenFileName(
            self, "Open Video", default_dir,
            "Video Files (*.mp4 *.MP4 *.avi *.AVI *.mov *.MOV);;All Files (*)",
            options=QFileDialog.DontUseNativeDialog
        )
        print("Default directory:", default_dir)  # Add this line for debugging

        if video_path:
            # Use os.path.realpath to get the canonical path, resolving any symbolic links
            real_path = os.path.realpath(video_path)
            self.video_path_input.setText(real_path)

    def load_video(self):
        video_path = self.video_path_input.text()
        if not video_path:
            video_path = QFileDialog.getOpenFileName(self, "Open Video", "", "Video Files (*.mp4 *.avi)")[0]
        if video_path:
            self.load_video_signal.emit(video_path)

    def display_frame(self, frame_pixmap):
        self.video_label.setPixmap(
            frame_pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    # Method to toggle video playback (start/pause)
    def play_pause(self):
        # This method should toggle a boolean variable that controls playback
        # and then use a QTimer to advance frames when in "play" mode
        if self.is_playing:
            self.timer.stop()
            self.play_pause_btn.setText("Play")
        else:
            self.timer.start(30)  # Adjust the time interval as needed
            self.play_pause_btn.setText("Pause")
        self.is_playing = not self.is_playing

    def play_next_frame(self):
        self.navigation_signal.emit(1)

    # Method to update the displayed frame
    def display_frame(self, frame_pixmap):
        # This method will be called from the main script to update the UI with the current frame
        self.video_label.setPixmap(
            frame_pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    # Method to trigger the saving process
    def save_tags(self):
        # This method will emit a signal to tell the main script to save the tags
        self.save_signal.emit()

    # Method to trigger the finish tagging process
    def finish_tagging(self):
        # This method will emit a signal to tell the main script to finalize the tagging
        self.finish_signal.emit()
