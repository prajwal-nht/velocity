# SmartPose Streamlit UI

Simple web interface for exercise rep counting with video upload and live camera support.

## Quick Start (Windows)

### 1. Install Streamlit
```powershell
pip install streamlit streamlit-webrtc av
```

### 2. Run the App
```powershell
cd D:\motivision\SmartPoseEdge_Motivision
.\venv\Scripts\Activate.ps1
$env:PYTHONPATH = "D:\motivision\SmartPoseEdge_Motivision"
streamlit run streamlit_UI/app.py
```

The app opens at `http://localhost:8501`

---

## Features

### Upload Video
1. Select exercise type (deadlift, squat, bench_press)
2. Enter your height in cm
3. Upload video (mp4, mov, avi)
4. Click "Run Analysis"
5. View results and download processed video

### Camera Recording (In Browser)
1. Select "Use Camera" mode
2. Set recording duration
3. Click "Start Recording"
4. See live preview while recording
5. Process the recorded video

### Live Camera (Standalone)
For real-time rep counting with live feedback:

```powershell
python streamlit_UI/camera_live.py --exercise deadlift --height 180
```

Controls:
- Press `r` to reset rep count
- Press `q` to quit

---

## Important Notes

**Always run from the main directory:**
```powershell
cd D:\motivision\SmartPoseEdge_Motivision  # ← Must be here
streamlit run streamlit_UI/app.py
```

**Don't run from streamlit_UI folder** - paths won't work correctly.

---

## Files

- `app.py` - Main Streamlit web interface
- `pipeline.py` - Video processing pipeline
- `camera_live.py` - Standalone live camera script
- `camera_processor.py` - Frame-by-frame processing
- `file_utils.py` - File handling utilities

---

**Wrong rep count?**
- Ensure good lighting
- Stand 6-8 feet from camera
- Full body should be visible




