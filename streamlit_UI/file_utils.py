import uuid
import os

TEMP_DIR = "streamlit_UI/tmp"

os.makedirs(TEMP_DIR, exist_ok=True)


def save_uploaded_video(uploaded_file):

    file_id = str(uuid.uuid4())
    ext = uploaded_file.name.split(".")[-1]

    save_path = os.path.join(TEMP_DIR, f"{file_id}.{ext}")

    with open(save_path, "wb") as f:
        f.write(uploaded_file.read())

    return save_path