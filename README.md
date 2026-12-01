# Industrial & Construction Safety Monitor (PPE & Geofencing Pipeline)

A real-time computer vision safety compliance system built with a custom-trained **YOLO11** model, **Supervision** polygon geofencing, **ONNX Runtime** edge optimization, and an interactive **Streamlit** audit dashboard.



https://github.com/user-attachments/assets/f2de7249-c0bd-428e-997f-453742f032f5



## Key Features
- **Custom PPE Detection:** Fine-tuned **YOLO11n** model achieving **0.948 mAP@50** across 7 safety classes (Helmet, Non-Helmet, Person, Vest, Gloves, Shoes, are-arms).
- **Restricted Zone Geofencing:** Virtual PolygonZone boundary detection that triggers CRITICAL alerts when workers enter hazardous machinery zones.
- **Automated Evidence & Cooldown Auditing:** Captures timestamped violation snapshots with configurable cooldown logic and logs incidents to **SQLite3** with one-click CSV report export.
- **Dual Inference Engine:** Supports seamless switching between **ONNX Runtime** (CPU-optimized) and **PyTorch** weights.

## Model Performance
![Training Metrics](assets/results.png)

| Class | Precision | Recall | mAP@50 |
| :--- | :---: | :---: | :---: |
| **All Classes** | **0.949** | **0.895** | **0.948** |
| **Helmet** | 0.975 | 0.904 | 0.960 |
| **Non-Helmet** | 0.913 | 0.878 | 0.951 |
| **Vest** | 0.948 | 0.924 | 0.971 |
| **Person** | 0.964 | 0.967 | 0.983 |

## Tech Stack
- **CV & Deep Learning:** Ultralytics YOLO11, Supervision, OpenCV, ONNX Runtime
- **Backend & Storage:** Python, SQLite3, Pandas
- **Frontend:** Streamlit

## Quick Start
1. Clone the repository: git clone https://github.com/anshikasaxena815/industrial-safety-monitor.git
2. Navigate to folder: cd industrial-safety-monitor
3. Create virtual environment: python -m venv venv and activate .env\Scriptsctivate
4. Install dependencies: pip install -r requirements.txt
5. Run dashboard: streamlit run app.py
