import pandas as pd
import os


class TagManager:
    def __init__(self, total_frames, video_path):
        self.tags = [-1] * total_frames  # Initialize all frames with the default tag -1
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        tag_file_path = os.path.join(os.path.dirname(video_path), video_name + '.csv')
        if os.path.exists(tag_file_path):
            self.load_tags_from_csv(tag_file_path)

    def load_tags_from_csv(self, csv_path):
        df = pd.read_csv(csv_path)
        if 'Tag' in df.columns:
            self.tags = df['Tag'].tolist()

    def tag_frame(self, frame_num, tag):
        self.tags[frame_num] = tag

    def finish_tagging(self):
        # Fill in tags between marked frames
        last_known_tag = -1
        for i in range(len(self.tags)):
            if self.tags[i] != -1:
                last_known_tag = self.tags[i]
            else:
                self.tags[i] = last_known_tag

    def save_tags_to_csv(self, csv_path):
        df = pd.DataFrame(self.tags, columns=['Tag'])
        df.to_csv(csv_path, index_label='Frame')
