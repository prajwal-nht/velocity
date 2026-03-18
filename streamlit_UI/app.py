import sys
from pathlib import Path
import os
import subprocess

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode

from file_utils import save_uploaded_video
from pipeline import run_pose_pipeline


# ----------------------------
# Helper: Re-encode for browser
# ----------------------------
def reencode_for_browser(input_path: str) -> str:
    """
    Re-encode video with H.264 + yuv420p so browsers can display it inline.
    OpenCV's VideoWriter uses 'mp4v' by default which browsers cannot play.
    """
    output_path = input_path.replace(".mp4", "_web.mp4")
    try:
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", input_path,
                "-vcodec", "libx264",
                "-acodec", "aac",
                "-pix_fmt", "yuv420p",
                output_path
            ],
            check=True,
            capture_output=True
        )
        return output_path
    except subprocess.CalledProcessError as e:
        st.error(f"FFmpeg re-encoding failed: {e.stderr.decode()}")
        return input_path  # Fall back to original if ffmpeg fails
    except FileNotFoundError:
        st.warning("FFmpeg not found. Install it for better video compatibility.")
        return input_path


# ----------------------------
# Streamlit Page Config
# ----------------------------

st.set_page_config(
    page_title="SmartPose Rep Counter",
    layout="wide"
)

# Add CSS to control video sizes
st.markdown("""
<style>
/* Control webrtc video size to match recording preview */
video {
    max-width: 700px !important;
    width: 700px !important;
    height: auto !important;
    margin: 0 auto !important;
    display: block !important;
}

/* Target streamlit-webrtc container */
.stApp iframe, 
.stApp video,
[data-testid="stVideo"] video,
.element-container video {
    max-width: 700px !important;
    width: 700px !important;
    margin-left: auto !important;
    margin-right: auto !important;
}
</style>
""", unsafe_allow_html=True)

st.title("🏋️ SmartPose Exercise Rep Counter")

st.markdown(
"""
Upload a workout video or record from your camera.

The AI will:
- detect the athlete
- track pose
- analyze motion
- count repetitions
"""
)

# ----------------------------
# Exercise Configuration
# ----------------------------

col_ex, col_height = st.columns(2)

with col_ex:
    exercise = st.selectbox(
        "Select Exercise Type",
        ["deadlift", "shoulder", "squat", "bench_press"],
        index=0
    )

with col_height:
    user_height = st.number_input(
        "Your Height (cm)",
        min_value=100,
        max_value=250,
        value=180,
        step=1
    )

# ----------------------------
# Input Mode
# ----------------------------

mode = st.radio(
    "Select Input Mode",
    ["Upload Video", "Use Camera"]
)

video_path = None


# ----------------------------
# Upload Video
# ----------------------------

if mode == "Upload Video":

    uploaded_file = st.file_uploader(
        "Upload workout video",
        type=["mp4", "mov", "avi"]
    )

    if uploaded_file:

        video_path = save_uploaded_video(uploaded_file)

        st.success("Video uploaded successfully!")


# ----------------------------
# Camera Input - WITH REAL-TIME!
# ----------------------------

if mode == "Use Camera":

    # Add tabs for different camera modes
    camera_tab1, camera_tab2 = st.tabs(["🔴 Live Analysis (Real-Time)", "📹 Record & Process"])
    
    # ============================================
    # TAB 1: REAL-TIME ANALYSIS
    # ============================================
    with camera_tab1:
        st.info("💡 Real-time pose analysis with live rep counting. See your reps update instantly!")
        
        from webrtc_processor import RealtimePoseProcessor
        
        # Create real-time video stream
        webrtc_ctx = webrtc_streamer(
            key="realtime-pose",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=lambda: RealtimePoseProcessor(
                exercise=exercise,
                user_height=user_height
            ),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
        
        st.markdown("---")
        
        # Controls
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 Reset Rep Count", key="reset_realtime"):
                if webrtc_ctx.video_processor:
                    webrtc_ctx.video_processor.reset()
                    st.success("Rep count reset!")
        
        with col2:
            if webrtc_ctx.video_processor:
                st.metric("Current Reps", webrtc_ctx.video_processor.rep_count)
        
        st.info("👆 Click 'START' above to begin real-time analysis. Click 'STOP' when done.")
    
    # ============================================
    # TAB 2: RECORD & PROCESS
    # ============================================
    with camera_tab2:
        st.info("💡 Click 'Start Recording' to begin, then click 'Stop Recording' when you're done with your reps.")
        
        # Initialize session state for recording
        if 'recording' not in st.session_state:
            st.session_state.recording = False
        if 'recorded_frames' not in st.session_state:
            st.session_state.recorded_frames = []
        
        col1, col2 = st.columns(2)
        
        with col1:
            if not st.session_state.recording:
                if st.button("🎥 Start Recording", type="primary", key="start_rec"):
                    st.session_state.recording = True
                    st.session_state.recorded_frames = []
                    st.rerun()
        
        with col2:
            if st.session_state.recording:
                if st.button("⏹️ Stop Recording", type="secondary", key="stop_rec"):
                    st.session_state.recording = False
                    
                    # Save the recorded video
                    if len(st.session_state.recorded_frames) > 0:
                        import cv2
                        import time
                        
                        output_dir = ROOT_DIR / "streamlit_UI" / "tmp"
                        output_dir.mkdir(exist_ok=True)
                        timestamp = int(time.time())
                        camera_video_path = str(output_dir / f"camera_recording_{timestamp}.mp4")
                        
                        # Get frame dimensions from first frame
                        first_frame = st.session_state.recorded_frames[0]
                        height, width = first_frame.shape[:2]
                        
                        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                        out = cv2.VideoWriter(camera_video_path, fourcc, 30, (width, height))
                        
                        for frame in st.session_state.recorded_frames:
                            out.write(frame)
                        
                        out.release()
                        
                        st.session_state['camera_video'] = camera_video_path
                        st.session_state.recorded_frames = []
                        st.success(f"✅ Recording saved!")
                        st.rerun()
        
        # Recording loop
        if st.session_state.recording:
            import cv2
            
            st.markdown("### 📹 Recording in Progress")
            st.warning("⏺️ Recording... Click 'Stop Recording' when done")
            
            cap = cv2.VideoCapture(0)
            
            if cap.isOpened():
                video_preview = st.empty()
                frame_counter = st.empty()
                
                # Capture frames while recording
                frame_count = 0
                max_frames = 1800  # 60 seconds at 30fps safety limit
                
                while st.session_state.recording and frame_count < max_frames:
                    ret, frame = cap.read()
                    if ret:
                        st.session_state.recorded_frames.append(frame.copy())
                        frame_count += 1
                        
                        # Show preview every 5 frames
                        if frame_count % 5 == 0:
                            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            video_preview.image(frame_rgb, channels="RGB", width=700)
                            frame_counter.text(f"📊 Frames captured: {frame_count}")
                        
                        # Small delay to prevent blocking
                        import time
                        time.sleep(0.01)
                    else:
                        break
                
                cap.release()
                
                if frame_count >= max_frames:
                    st.session_state.recording = False
                    st.warning("⚠️ Maximum recording length reached (60 seconds). Stopping automatically.")
                    st.rerun()
            else:
                st.error("❌ Could not open camera")
                st.session_state.recording = False
        
        # Check if we have a recorded video to process
        if 'camera_video' in st.session_state:
            video_path = st.session_state['camera_video']
            st.success("Camera video ready for processing!")
            st.info("Scroll down and click 'Run Analysis' to process your recording.")


# ----------------------------
# Run Analysis
# ----------------------------

if video_path:

    if st.button("Run Analysis", type="primary"):

        try:
            with st.spinner("Processing video... This may take a while."):

                output_video, reps = run_pose_pipeline(
                    video_path, 
                    exercise=exercise, 
                    user_height=user_height
                )
                
                # Re-encode output for browser playback (fixes blank/black video issue)
                if output_video and os.path.exists(output_video):
                    with st.spinner("Re-encoding video for browser compatibility..."):
                        output_video = reencode_for_browser(output_video)

            st.success("✅ Processing complete!")

            st.subheader(f"🏆 Rep Count: {reps}")

            # ----------------------------
            # Side-by-side layout
            # ----------------------------

            col1, col2 = st.columns(2)

            # ----------------------------
            # Input Video
            # ----------------------------

            with col1:

                st.markdown("### Input Video")

                if os.path.exists(video_path):

                    with open(video_path, "rb") as f:
                        video_bytes = f.read()

                    st.video(video_bytes)

                else:
                    st.warning("Input video not found.")

            # ----------------------------
            # Output Video
            # ----------------------------

            with col2:

                st.markdown("### Output Video")

                if output_video and os.path.exists(output_video):

                    with open(output_video, "rb") as f:
                        video_bytes = f.read()

                    st.video(video_bytes)

                else:
                    st.error(f"Output video not found at: {output_video}")
                    st.info("Check the console for error messages.")

            # ----------------------------
            # Download Button
            # ----------------------------

            if output_video and os.path.exists(output_video):

                with open(output_video, "rb") as f:

                    st.download_button(
                        label="⬇ Download Output Video",
                        data=f,
                        file_name=f"{exercise}_processed.mp4",
                        mime="video/mp4"
                    )
        
        except FileNotFoundError as e:
            st.error(f"❌ File not found: {str(e)}")
            st.info("Make sure all model files and configs are in the correct location.")
        
        except Exception as e:
            st.error(f"❌ Error during processing: {str(e)}")
            st.info("Check the console for detailed error messages.")
            import traceback
            with st.expander("Show detailed error"):
                st.code(traceback.format_exc())
