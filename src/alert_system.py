"""
Alert System Module for Predictive Maintenance
Handles alert generation, management, and notification based on RUL predictions
"""

import json
import logging
from datetime import datetime
from typing import Dict, List, Optional
from enum import Enum

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AlertSeverity(Enum):
    """Alert severity levels"""
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"
    OK = "OK"


class AlertThreshold:
    """Manages alert thresholds based on RUL values"""
    
    def __init__(self, critical: int = 20, warning: int = 50, info: int = 100):
        """
        Initialize alert thresholds
        
        Args:
            critical: RUL threshold for critical alerts (cycles)
            warning: RUL threshold for warning alerts (cycles)
            info: RUL threshold for info alerts (cycles)
        """
        self.critical = critical
        self.warning = warning
        self.info = info
    
    def get_severity(self, rul: float) -> AlertSeverity:
        """
        Determine alert severity based on RUL value
        
        Args:
            rul: Remaining Useful Life in cycles
            
        Returns:
            AlertSeverity level
        """
        if rul <= self.critical:
            return AlertSeverity.CRITICAL
        elif rul <= self.warning:
            return AlertSeverity.WARNING
        elif rul <= self.info:
            return AlertSeverity.INFO
        else:
            return AlertSeverity.OK
    
    def to_dict(self) -> Dict:
        """Convert thresholds to dictionary"""
        return {
            "critical": self.critical,
            "warning": self.warning,
            "info": self.info
        }


class Alert:
    """Represents a single alert"""
    
    def __init__(
        self,
        engine_id: int,
        rul: float,
        severity: AlertSeverity,
        cycle: Optional[int] = None,
        message: Optional[str] = None
    ):
        """
        Initialize an alert
        
        Args:
            engine_id: Equipment/engine identifier
            rul: Remaining Useful Life value
            severity: Alert severity level
            cycle: Operating cycle when alert was generated
            message: Custom alert message
        """
        self.engine_id = engine_id
        self.rul = rul
        self.severity = severity
        self.cycle = cycle
        self.timestamp = datetime.now().isoformat()
        self.message = message or self._generate_message()
        self.acknowledged = False
    
    def _generate_message(self) -> str:
        """Generate default alert message based on severity"""
        messages = {
            AlertSeverity.CRITICAL: f"CRITICAL: Engine {self.engine_id} requires immediate maintenance (RUL: {self.rul:.1f} cycles)",
            AlertSeverity.WARNING: f"WARNING: Engine {self.engine_id} needs maintenance soon (RUL: {self.rul:.1f} cycles)",
            AlertSeverity.INFO: f"INFO: Engine {self.engine_id} should be monitored (RUL: {self.rul:.1f} cycles)",
            AlertSeverity.OK: f"OK: Engine {self.engine_id} operating normally (RUL: {self.rul:.1f} cycles)"
        }
        return messages.get(self.severity, "Unknown alert")
    
    def to_dict(self) -> Dict:
        """Convert alert to dictionary"""
        return {
            "engine_id": self.engine_id,
            "rul": self.rul,
            "severity": self.severity.value,
            "cycle": self.cycle,
            "timestamp": self.timestamp,
            "message": self.message,
            "acknowledged": self.acknowledged
        }
    
    def acknowledge(self) -> None:
        """Mark alert as acknowledged"""
        self.acknowledged = True
        logger.info(f"Alert acknowledged: {self.message}")


class AlertManager:
    """Manages alerts for the predictive maintenance system"""
    
    def __init__(self, thresholds: Optional[AlertThreshold] = None):
        """
        Initialize alert manager
        
        Args:
            thresholds: Custom alert thresholds (uses defaults if None)
        """
        self.thresholds = thresholds or AlertThreshold()
        self.alerts: Dict[int, List[Alert]] = {}  # {engine_id: [alerts]}
        self.active_alerts: List[Alert] = []
    
    def generate_alert(
        self,
        engine_id: int,
        rul: float,
        cycle: Optional[int] = None
    ) -> Optional[Alert]:
        """
        Generate alert based on RUL prediction
        
        Args:
            engine_id: Equipment identifier
            rul: Remaining Useful Life value
            cycle: Operating cycle
            
        Returns:
            Alert object if severity > OK, None otherwise
        """
        severity = self.thresholds.get_severity(rul)
        
        # Only create alerts for non-OK severity
        if severity == AlertSeverity.OK:
            return None
        
        alert = Alert(
            engine_id=engine_id,
            rul=rul,
            severity=severity,
            cycle=cycle
        )
        
        # Store alert
        if engine_id not in self.alerts:
            self.alerts[engine_id] = []
        
        self.alerts[engine_id].append(alert)
        self.active_alerts.append(alert)
        
        # Log alert
        logger.warning(f"Alert generated: {alert.message}")
        
        return alert
    
    def get_active_alerts(self) -> List[Alert]:
        """
        Get all unacknowledged alerts
        
        Returns:
            List of active alerts
        """
        return [a for a in self.active_alerts if not a.acknowledged]
    
    def get_alerts_by_engine(self, engine_id: int) -> List[Alert]:
        """
        Get alerts for specific engine
        
        Args:
            engine_id: Equipment identifier
            
        Returns:
            List of alerts for the engine
        """
        return self.alerts.get(engine_id, [])
    
    def get_critical_alerts(self) -> List[Alert]:
        """
        Get all critical alerts
        
        Returns:
            List of critical alerts
        """
        return [a for a in self.active_alerts 
                if not a.acknowledged and a.severity == AlertSeverity.CRITICAL]
    
    def acknowledge_alert(self, alert: Alert) -> None:
        """
        Acknowledge an alert
        
        Args:
            alert: Alert to acknowledge
        """
        alert.acknowledge()
    
    def clear_acknowledged(self) -> None:
        """Remove acknowledged alerts from active list"""
        self.active_alerts = [a for a in self.active_alerts if not a.acknowledged]
    
    def get_alert_summary(self) -> Dict:
        """
        Get summary of current alerts
        
        Returns:
            Dictionary with alert counts by severity
        """
        active = self.get_active_alerts()
        
        summary = {
            "total_active": len(active),
            "critical": sum(1 for a in active if a.severity == AlertSeverity.CRITICAL),
            "warning": sum(1 for a in active if a.severity == AlertSeverity.WARNING),
            "info": sum(1 for a in active if a.severity == AlertSeverity.INFO),
            "acknowledged": sum(1 for a in self.active_alerts if a.acknowledged),
            "timestamp": datetime.now().isoformat()
        }
        
        return summary
    
    def update_thresholds(self, critical: int = None, warning: int = None, info: int = None) -> None:
        """
        Update alert thresholds
        
        Args:
            critical: New critical threshold
            warning: New warning threshold
            info: New info threshold
        """
        if critical is not None:
            self.thresholds.critical = critical
        if warning is not None:
            self.thresholds.warning = warning
        if info is not None:
            self.thresholds.info = info
        
        logger.info(f"Thresholds updated: {self.thresholds.to_dict()}")
    
    def export_alerts_json(self, filepath: str) -> None:
        """
        Export alerts to JSON file
        
        Args:
            filepath: Path to save JSON file
        """
        data = {
            "exported_at": datetime.now().isoformat(),
            "summary": self.get_alert_summary(),
            "thresholds": self.thresholds.to_dict(),
            "alerts": [a.to_dict() for a in self.active_alerts]
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Alerts exported to {filepath}")
    
    def load_alerts_json(self, filepath: str) -> None:
        """
        Load alerts from JSON file
        
        Args:
            filepath: Path to JSON file
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        # Update thresholds
        thresholds = data.get("thresholds", {})
        self.update_thresholds(
            critical=thresholds.get("critical", 20),
            warning=thresholds.get("warning", 50),
            info=thresholds.get("info", 100)
        )
        
        logger.info(f"Alerts loaded from {filepath}")


class AlertNotifier:
    """Handles alert notifications (extensible for email, SMS, etc.)"""
    
    def __init__(self):
        """Initialize notifier"""
        self.notification_log = []
    
    def notify(self, alert: Alert, method: str = "log") -> bool:
        """
        Send notification for alert
        
        Args:
            alert: Alert to notify about
            method: Notification method ("log", "email", "sms", etc.)
            
        Returns:
            True if notification sent successfully
        """
        if method == "log":
            return self._notify_log(alert)
        elif method == "email":
            return self._notify_email(alert)
        elif method == "sms":
            return self._notify_sms(alert)
        else:
            logger.warning(f"Unknown notification method: {method}")
            return False
    
    def _notify_log(self, alert: Alert) -> bool:
        """Log notification"""
        logger.warning(f"NOTIFICATION: {alert.message}")
        self.notification_log.append({
            "alert": alert.to_dict(),
            "method": "log",
            "timestamp": datetime.now().isoformat()
        })
        return True
    
    def _notify_email(self, alert: Alert) -> bool:
        """Email notification (placeholder)"""
        # TODO: Implement email sending
        logger.info(f"[EMAIL] Would send email: {alert.message}")
        return True
    
    def _notify_sms(self, alert: Alert) -> bool:
        """SMS notification (placeholder)"""
        # TODO: Implement SMS sending
        logger.info(f"[SMS] Would send SMS: {alert.message}")
        return True
    
    def get_notification_log(self) -> List[Dict]:
        """Get notification log"""
        return self.notification_log


# Example usage
if __name__ == "__main__":
    # Create alert manager
    manager = AlertManager()
    notifier = AlertNotifier()
    
    # Simulate predictions and generate alerts
    predictions = [
        {"engine_id": 1, "rul": 15, "cycle": 100},
        {"engine_id": 2, "rul": 45, "cycle": 150},
        {"engine_id": 3, "rul": 75, "cycle": 120},
        {"engine_id": 4, "rul": 150, "cycle": 80},
    ]
    
    print("=== Predictive Maintenance Alert System ===\n")
    
    # Generate alerts
    for pred in predictions:
        alert = manager.generate_alert(
            engine_id=pred["engine_id"],
            rul=pred["rul"],
            cycle=pred["cycle"]
        )
        if alert:
            notifier.notify(alert, method="log")
    
    # Display summary
    print("\n=== Alert Summary ===")
    summary = manager.get_alert_summary()
    for key, value in summary.items():
        print(f"{key}: {value}")
    
    # Display critical alerts
    print("\n=== Critical Alerts ===")
    for alert in manager.get_critical_alerts():
        print(f"  - {alert.message}")
