import streamlit as st
import cv2
from deepface import DeepFace
import pandas as pd
import datetime

st.set_page_config(page_title="AI Study Mood Detector", page_icon="🎓")

st.title("🎓 AI Study Mood Detector")
st.write("Detects your current mood (Focused / Distracted / Stressed) from webcam in real time.")

run = st.checkbox('Start Camera')

FRAME_WINDOW = st.image([])
camera = cv2.VideoCapture(0)
if st.button("📈 View Focus Log"):
    try:
        df = pd.read_csv(log_file)
        st.line_chart(df['Mood'].value_counts())
    except:
        st.warning("No log data found yet!")


# CSV log file
log_file = "focus_log.csv"

if run:
    st.write("Camera running... Press the checkbox again to stop.")
    while run:
        ret, frame = camera.read()
        if not ret:
            st.warning("Camera not accessible!")
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        FRAME_WINDOW.image(frame)

        try:
            analysis = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
            emotion = analysis[0]['dominant_emotion']

            if emotion in ['happy', 'neutral']:
                mood = "Focused 😐"
            elif emotion in ['sad', 'angry', 'fear']:
                mood = "Stressed 😣"
            else:
                mood = "Distracted 😵"

            st.markdown(f"### Current Mood: **{mood}**")

            # Log data
            now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            data = pd.DataFrame([[now, mood]], columns=['Timestamp', 'Mood'])
            data.to_csv(log_file, mode='a', header=not pd.io.common.file_exists(log_file), index=False)

        except Exception as e:
            st.warning("Face not detected.")
else:
    camera.release()
    st.success("Camera stopped.")
