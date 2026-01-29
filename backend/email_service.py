import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import os
import json

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "alert_config.json")

def load_config():
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r") as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading alert config: {e}")
    return {
        "smtp_server": "smtp.gmail.com",
        "smtp_port": 587,
        "sender_email": "",
        "sender_password": "",
        "recipient_email": "",
        "enabled": False
    }

def save_config(config):
    try:
        with open(CONFIG_PATH, "w") as f:
            json.dump(config, f, indent=4)
        return True
    except Exception as e:
        print(f"Error saving alert config: {e}")
        return False

def send_critical_alert(engine_id, rul, status="CRITICAL"):
    config = load_config()
    if not config.get("enabled"):
        print("Alerts are disabled in config.")
        return False

    if not all([config.get("sender_email"), config.get("sender_password"), config.get("recipient_email")]):
        print("SMTP credentials or recipient missing.")
        return False

    msg = MIMEMultipart()
    msg['From'] = config['sender_email']
    msg['To'] = config['recipient_email']
    msg['Subject'] = f"PREDICTIVE MAINTENANCE: {status} Alert - Engine {engine_id}"

    body = f"""
    Engine {engine_id} has reached a {status} state.
    
    Current Predicted RUL: {rul:.2f} cycles
    Status: {status}
    
    Please schedule maintenance immediately.
    """
    msg.attach(MIMEText(body, 'plain'))

    try:
        server = smtplib.SMTP(config['smtp_server'], config['smtp_port'])
        server.starttls()
        server.login(config['sender_email'], config['sender_password'])
        text = msg.as_string()
        server.sendmail(config['sender_email'], config['recipient_email'], text)
        server.quit()
        print(f"✅ Alert email sent for Engine {engine_id}")
        return True
    except Exception as e:
        print(f"❌ Failed to send alert email: {e}")
        return False
