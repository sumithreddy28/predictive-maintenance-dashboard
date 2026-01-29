import sqlite3
import os
from datetime import datetime

DB_DIR = os.path.join(os.path.dirname(__file__), "logs")
if not os.path.exists(DB_DIR):
    os.makedirs(DB_DIR)

DB_PATH = os.path.join(DB_DIR, "predictive_maintenance.db")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Table for predictions
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        engine_id INTEGER,
        cycle INTEGER,
        predicted_rul REAL,
        status TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    ''')
    
    # Table for alerts
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        engine_id INTEGER,
        rul REAL,
        status TEXT,
        sent_to TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    ''')
    
    conn.commit()
    conn.close()

def log_prediction(engine_id, cycle, rul, status):
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute('''
        INSERT INTO predictions (engine_id, cycle, predicted_rul, status)
        VALUES (?, ?, ?, ?)
        ''', (engine_id, cycle, rul, status))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Error logging prediction: {e}")

def log_alert(engine_id, rul, status, sent_to):
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute('''
        INSERT INTO alerts (engine_id, rul, status, sent_to)
        VALUES (?, ?, ?, ?)
        ''', (engine_id, rul, status, sent_to))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Error logging alert: {e}")

def get_alert_history(limit=50):
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM alerts ORDER BY timestamp DESC LIMIT ?', (limit,))
        rows = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return rows
    except Exception as e:
        print(f"Error getting alert history: {e}")
        return []

def get_system_stats():
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(DISTINCT engine_id) FROM predictions')
        total_engines = cursor.fetchone()[0]
        
        cursor.execute('SELECT status, COUNT(*) FROM predictions WHERE id IN (SELECT MAX(id) FROM predictions GROUP BY engine_id) GROUP BY status')
        status_counts = dict(cursor.fetchall())
        
        conn.close()
        return {
            "total_engines": total_engines,
            "counts": status_counts
        }
    except Exception as e:
        print(f"Error getting system stats: {e}")
        return {"total_engines": 0, "counts": {}}

# Initialize on import
init_db()
