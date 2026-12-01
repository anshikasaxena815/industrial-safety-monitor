import sqlite3
from datetime import datetime
import pandas as pd

DB_PATH = "safety_violations.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS violations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            track_id INTEGER,
            violation_type TEXT,
            severity TEXT,
            image_path TEXT
        )
    ''')
    conn.commit()
    conn.close()

def log_violation(track_id: int, violation_type: str, severity: str, image_path: str):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        "INSERT INTO violations (timestamp, track_id, violation_type, severity, image_path) VALUES (?, ?, ?, ?, ?)",
        (ts, track_id, violation_type, severity, image_path)
    )
    conn.commit()
    conn.close()

def fetch_violations(limit: int = 50) -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(f"SELECT * FROM violations ORDER BY id DESC LIMIT {limit}", conn)
    conn.close()
    return df

def clear_violations():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM violations")
    conn.commit()
    conn.close()
