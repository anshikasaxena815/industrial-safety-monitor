import os
import time
import tempfile
import cv2
import streamlit as st
from src.database import init_db, fetch_violations, clear_violations
from src.safety_engine import SafetyMonitorEngine

st.set_page_config(page_title="Industrial Safety Monitor", page_icon="🦺", layout="wide")
init_db()

st.title("🦺 Industrial & Construction Safety Monitor")
st.caption("Real-Time PPE Compliance Detection, Polygon Geofencing & Automated Violation Auditing")

# Sidebar Configuration
st.sidebar.header("⚙️ System Configuration")
model_format = st.sidebar.radio(
    "Inference Engine",
    ["ONNX Runtime (models/ppe_yolo11n.onnx)", "PyTorch (models/ppe_yolo11n.pt)"]
)
model_path = "models/ppe_yolo11n.onnx" if "ONNX" in model_format else "models/ppe_yolo11n.pt"
if not os.path.exists(model_path):
    model_path = "models/ppe_yolo11n.pt"

conf_threshold = st.sidebar.slider("Confidence Threshold", 0.25, 0.85, 0.45, 0.05)
enable_zone = st.sidebar.checkbox("Enable Restricted Danger Zone", value=True)
cooldown_sec = st.sidebar.number_input("Alert Cooldown (sec)", min_value=3, max_value=60, value=10)

if st.sidebar.button("🗑️ Reset Violation Logs"):
    clear_violations()
    st.sidebar.success("Logs cleared!")

# Video Source Selection
st.sidebar.header("📹 Video Input")
source_type = st.sidebar.selectbox("Select Source", ["Upload Construction Video (.mp4)", "Sample Video (data/)"])

video_path = None
if source_type == "Upload Construction Video (.mp4)":
    uploaded = st.sidebar.file_uploader("Upload Video", type=["mp4", "avi", "mov"])
    if uploaded:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded.read())
        video_path = tfile.name
else:
    sample_files = [f for f in os.listdir("data") if f.endswith((".mp4", ".avi", ".mov"))] if os.path.exists("data") else []
    if sample_files:
        chosen = st.sidebar.selectbox("Choose Sample", sample_files)
        video_path = os.path.join("data", chosen)
    else:
        st.sidebar.warning("No videos found in data/ folder. Upload a video above.")

# Tabs for Live Monitoring & Audit Evidence
tab_live, tab_audit = st.tabs(["🎥 Live Safety Feed", "🚨 Violation Evidence & Audit Log"])

with tab_live:
    col1, col2, col3, col4, col5 = st.columns(5)
    m_persons = col1.empty()
    m_helmets = col2.empty()
    m_no_helmets = col3.empty()
    m_zones = col4.empty()
    m_compliance = col5.empty()

    m_persons.metric("Workers Detected", 0)
    m_helmets.metric("With Helmet", 0)
    m_no_helmets.metric("No Helmet Alerts", 0)
    m_zones.metric("Zone Breaches", 0)
    m_compliance.metric("Compliance Rate", "100%")

    start_btn = st.button("▶️ Start Safety Monitoring", type="primary", disabled=(video_path is None))
    stop_btn = st.button("⏹️ Stop")
    frame_placeholder = st.empty()

    if start_btn and video_path:
        engine = SafetyMonitorEngine(model_path=model_path, conf_threshold=conf_threshold, cooldown_sec=cooldown_sec)
        cap = cv2.VideoCapture(video_path)
        prev_time = time.time()

        while cap.isOpened() and not stop_btn:
            ret, frame = cap.read()
            if not ret:
                break

            annotated, stats = engine.process_frame(frame, enable_zone=enable_zone)

            curr_time = time.time()
            fps = 1.0 / max(curr_time - prev_time, 1e-5)
            prev_time = curr_time

            cv2.putText(annotated, f"FPS: {fps:.1f} | Engine: {'ONNX' if 'onnx' in model_path else 'PT'}",
                        (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            m_persons.metric("Workers Detected", stats["persons"])
            m_helmets.metric("With Helmet", stats["helmets"])
            m_no_helmets.metric("No Helmet Alerts", stats["no_helmets"])
            m_zones.metric("Zone Breaches", stats["zone_breaches"])
            m_compliance.metric("Compliance Rate", f"{stats['compliance_rate']}%")

            rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb_frame, channels="RGB", width="stretch")

        cap.release()
        st.success("Video processing completed. Check 'Violation Evidence & Audit Log' tab!")

with tab_audit:
    df = fetch_violations(limit=50)
    if df.empty:
        st.info("No safety violations logged yet.")
    else:
        st.subheader("Captured Violation Snapshots")
        recent_with_imgs = df[df["image_path"].apply(lambda p: os.path.exists(str(p)))].head(6)
        if not recent_with_imgs.empty:
            img_cols = st.columns(3)
            for idx, (_, row) in enumerate(recent_with_imgs.iterrows()):
                with img_cols[idx % 3]:
                    st.image(row["image_path"], caption=f"{row['violation_type']} | ID #{row['track_id']} | {row['timestamp']}", width="stretch")

        st.subheader("SQLite Compliance Audit Table")
        st.dataframe(df, width="stretch")
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("📥 Export Audit Report (CSV)", data=csv, file_name="safety_audit_report.csv", mime="text/csv")
