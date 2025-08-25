import time
import random
import numpy as np
from datetime import datetime, timedelta
import json
import threading
from collections import deque
from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
from sklearn.ensemble import IsolationForest

app = Flask(__name__)
CORS(app)

# Global system state
system_state = {
    'sensor_data': {
        'heart_rate': 72,
        'eeg_activity': 0.24,
        'skin_conductance': 0.18,
        'motion': 0.12
    },
    'vns_status': {
        'active': True,
        'level': 2
    },
    'drug_status': {
        'armed': False,
        'doses_remaining': 9
    },
    'seizure_risk': {
        'value': 12,
        'status': 'Low Risk'
    },
    'alerts': [],
    'logs': []
}

# Simulated Biosensor Data Generator
class BiosensorSimulator:
    def __init__(self):
        self.ecg_data = deque(maxlen=1000)
        self.eeg_data = deque(maxlen=1000)
        self.gsr_data = deque(maxlen=1000)
        self.motion_data = deque(maxlen=1000)
        self.is_running = False
        self.current_mode = "normal"  # normal, pre_ictal, ictal, post_ictal
        
    def generate_normal_data(self):
        """Generate normal physiological data"""
        # Simulate normal ECG (heart rate 60-100 bpm)
        heart_rate = random.randint(60, 100)
        t = np.linspace(0, 2*np.pi, 100)
        ecg = np.sin(t) * 0.5 + random.random() * 0.1
        
        # Simulate normal EEG (alpha waves 8-12 Hz)
        eeg = np.sin(np.linspace(0, 4*np.pi, 100)) * 0.3 + random.random() * 0.05
        
        # Simulate normal GSR (low skin conductance)
        gsr = random.random() * 0.2 + 0.1
        
        # Simulate normal motion (mostly still with occasional movement)
        motion = random.random() * 0.3
        
        return ecg, eeg, gsr, motion, heart_rate
    
    def generate_pre_ictal_data(self):
        """Generate data simulating pre-seizure activity"""
        # Simulate slightly elevated heart rate
        heart_rate = random.randint(90, 110)
        
        # Simulate slightly abnormal ECG pattern
        t = np.linspace(0, 2*np.pi, 100)
        ecg = np.sin(t) * 0.6 + random.random() * 0.15
        
        # Simulate pre-ictal EEG (increased amplitude, some spikes)
        eeg = np.sin(np.linspace(0, 6*np.pi, 100)) * 0.5
        eeg[random.randint(0, 99)] += random.random() * 0.8  # Add random spike
        
        # Simulate elevated GSR (stress response)
        gsr = random.random() * 0.3 + 0.2
        
        # Simulate increased motion (restlessness)
        motion = random.random() * 0.5 + 0.2
        
        return ecg, eeg, gsr, motion, heart_rate
    
    def generate_ictal_data(self):
        """Generate data simulating seizure activity"""
        # Simulate significantly elevated heart rate
        heart_rate = random.randint(110, 140)
        
        # Simulate abnormal ECG pattern
        t = np.linspace(0, 2*np.pi, 100)
        ecg = np.sin(t) * 0.8 + random.random() * 0.3
        
        # Simulate ictal EEG (high amplitude, rhythmic spikes)
        eeg = np.sin(np.linspace(0, 8*np.pi, 100)) * 0.8
        for _ in range(5):  # Add multiple spikes
            eeg[random.randint(0, 99)] += random.random() * 1.0
        
        # Simulate significantly elevated GSR
        gsr = random.random() * 0.4 + 0.4
        
        # Simulate violent motion (convulsions)
        motion = random.random() * 0.8 + 0.5
        
        return ecg, eeg, gsr, motion, heart_rate
    
    def generate_post_ictal_data(self):
        """Generate data simulating post-seizure recovery"""
        # Simulate recovering heart rate
        heart_rate = random.randint(80, 100)
        
        # Simulate recovering ECG pattern
        t = np.linspace(0, 2*np.pi, 100)
        ecg = np.sin(t) * 0.5 + random.random() * 0.1
        
        # Simulate post-ictal EEG (suppressed activity)
        eeg = np.sin(np.linspace(0, 3*np.pi, 100)) * 0.2 + random.random() * 0.05
        
        # Simulate recovering GSR
        gsr = random.random() * 0.2 + 0.15
        
        # Simulate reduced motion (fatigue)
        motion = random.random() * 0.2
        
        return ecg, eeg, gsr, motion, heart_rate
    
    def get_sensor_readings(self):
        """Get current sensor readings based on current mode"""
        if self.current_mode == "normal":
            ecg, eeg, gsr, motion, heart_rate = self.generate_normal_data()
        elif self.current_mode == "pre_ictal":
            ecg, eeg, gsr, motion, heart_rate = self.generate_pre_ictal_data()
        elif self.current_mode == "ictal":
            ecg, eeg, gsr, motion, heart_rate = self.generate_ictal_data()
        elif self.current_mode == "post_ictal":
            ecg, eeg, gsr, motion, heart_rate = self.generate_post_ictal_data()
        
        # Add to data buffers
        self.ecg_data.extend(ecg)
        self.eeg_data.extend(eeg)
        self.gsr_data.extend([gsr] * 100)
        self.motion_data.extend([motion] * 100)
        
        return {
            'heart_rate': heart_rate,
            'eeg_activity': np.mean(eeg),
            'skin_conductance': gsr,
            'motion': motion
        }
    
    def transition_state(self):
        """Randomly transition between states to simulate seizure events"""
        transitions = {
            "normal": ["normal", "normal", "normal", "pre_ictal"],
            "pre_ictal": ["pre_ictal", "pre_ictal", "ictal"],
            "ictal": ["ictal", "ictal", "post_ictal"],
            "post_ictal": ["post_ictal", "normal"]
        }
        
        self.current_mode = random.choice(transitions[self.current_mode])

# Seizure Detection and Prediction System
class SeizureDetector:
    def __init__(self):
        self.model = IsolationForest(contamination=0.1, random_state=42)
        self.history = deque(maxlen=100)
        self.anomaly_scores = deque(maxlen=50)
        self.is_fitted = False
        
    def extract_features(self, sensor_data):
        """Extract features from sensor data for anomaly detection"""
        features = [
            sensor_data['heart_rate'],
            sensor_data['eeg_activity'] * 100,
            sensor_data['skin_conductance'] * 100,
            sensor_data['motion'] * 100,
            abs(sensor_data['heart_rate'] - 72),  # Deviation from baseline
            sensor_data['eeg_activity'] * sensor_data['skin_conductance']  # Interaction term
        ]
        return np.array(features).reshape(1, -1)
    
    def predict_risk(self, sensor_data):
        """Predict seizure risk based on current sensor data"""
        features = self.extract_features(sensor_data)
        
        if not self.is_fitted or len(self.history) < 20:
            # Not enough data yet, return baseline risk
            self.history.append(features.flatten())
            if len(self.history) >= 20 and not self.is_fitted:
                X_train = np.array(self.history)
                self.model.fit(X_train)
                self.is_fitted = True
            return 10  # Baseline risk
        
        # Calculate anomaly score
        anomaly_score = self.model.score_samples(features)[0]
        self.anomaly_scores.append(anomaly_score)
        
        # Convert anomaly score to risk percentage (0-100)
        risk = max(0, min(100, int(50 - anomaly_score * 25)))
        
        # Add trend analysis
        if len(self.anomaly_scores) >= 5:
            recent_trend = np.mean(list(self.anomaly_scores)[-5:]) - np.mean(list(self.anomaly_scores)[-10:-5])
            risk = min(100, max(0, risk + int(recent_trend * 20)))
        
        self.history.append(features.flatten())
        return risk

# Initialize components
biosensor_simulator = BiosensorSimulator()
seizure_detector = SeizureDetector()

# Vagus Nerve Stimulation Controller
class VNSController:
    def __init__(self):
        self.current_level = 2
        self.is_active = True
        self.stimulation_patterns = {
            1: {"frequency": 20, "pulse_width": 250, "amplitude": 0.5},
            2: {"frequency": 30, "pulse_width": 500, "amplitude": 1.0},
            3: {"frequency": 30, "pulse_width": 500, "amplitude": 1.5},
            4: {"frequency": 30, "pulse_width": 500, "amplitude": 2.0},
            5: {"frequency": 30, "pulse_width": 500, "amplitude": 2.5}
        }
    
    def set_level(self, level):
        """Set VNS stimulation level (0-5, where 0 is off)"""
        if 0 <= level <= 5:
            self.current_level = level
            self.is_active = (level > 0)
            
            # Log the change
            if level > 0:
                add_log("vns", f"VNS stimulation level set to {level}")
            else:
                add_log("vns", "VNS stimulation turned off")
            
            return True
        return False
    
    def get_current_parameters(self):
        """Get current stimulation parameters"""
        if self.current_level == 0:
            return {"frequency": 0, "pulse_width": 0, "amplitude": 0}
        return self.stimulation_patterns[self.current_level]

# Midazolam Auto-Injector Controller
class DrugDeliveryController:
    def __init__(self):
        self.doses_remaining = 9
        self.is_armed = False
        self.dose_levels = {
            1: {"volume_ml": 0.5, "concentration_mg_ml": 5},
            2: {"volume_ml": 1.0, "concentration_mg_ml": 5},
            3: {"volume_ml": 1.5, "concentration_mg_ml": 5}
        }
    
    def arm_system(self):
        """Arm the drug delivery system"""
        if self.doses_remaining > 0:
            self.is_armed = True
            add_log("drug", "Drug delivery system armed")
            return True
        add_alert("warning", "Cannot arm system: No doses remaining")
        return False
    
    def deliver_dose(self, dose_level=1):
        """Deliver a dose of midazolam"""
        if not self.is_armed:
            add_alert("warning", "System not armed. Cannot deliver dose.")
            return False
        
        if self.doses_remaining <= 0:
            add_alert("danger", "No doses remaining. Please refill.")
            return False
        
        if dose_level not in self.dose_levels:
            add_alert("warning", f"Invalid dose level: {dose_level}")
            return False
        
        # Simulate dose delivery
        self.doses_remaining -= 1
        self.is_armed = False
        
        dose_info = self.dose_levels[dose_level]
        add_log("drug", f"Dose delivered: {dose_info['volume_ml']}ml ({dose_info['volume_ml'] * dose_info['concentration_mg_ml']}mg)")
        add_alert("danger", f"Emergency dose administered: {dose_info['volume_ml'] * dose_info['concentration_mg_ml']}mg")
        
        return True
    
    def refill(self):
        """Refill the drug reservoir"""
        self.doses_remaining = 10
        add_log("drug", "Drug reservoir refilled")
        return True

# Initialize controllers
vns_controller = VNSController()
drug_controller = DrugDeliveryController()

# Alert and Log Management
def add_alert(alert_type, message):
    """Add a new alert to the system"""
    alert = {
        "type": alert_type,
        "message": message,
        "timestamp": datetime.now().isoformat()
    }
    system_state['alerts'].append(alert)
    
    # Keep only the last 20 alerts
    if len(system_state['alerts']) > 20:
        system_state['alerts'] = system_state['alerts'][-20:]
    
    # Also add to logs
    add_log("alert", f"ALERT: {message}")

def add_log(log_type, message):
    """Add a new log entry"""
    log_entry = {
        "type": log_type,
        "message": message,
        "timestamp": datetime.now().isoformat()
    }
    system_state['logs'].append(log_entry)
    
    # Keep only the last 100 logs
    if len(system_state['logs']) > 100:
        system_state['logs'] = system_state['logs'][-100:]

# Flask Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/system-data')
def get_system_data():
    """Get current system data including sensor readings and status"""
    # Update sensor data
    sensor_data = biosensor_simulator.get_sensor_readings()
    system_state['sensor_data'] = sensor_data
    
    # Update seizure risk
    risk_value = seizure_detector.predict_risk(sensor_data)
    system_state['seizure_risk']['value'] = risk_value
    
    # Update risk status
    if risk_value < 20:
        system_state['seizure_risk']['status'] = 'Low Risk'
    elif risk_value < 50:
        system_state['seizure_risk']['status'] = 'Medium Risk'
    else:
        system_state['seizure_risk']['status'] = 'High Risk'
    
    # Update VNS status
    system_state['vns_status']['active'] = vns_controller.is_active
    system_state['vns_status']['level'] = vns_controller.current_level
    
    # Update drug delivery status
    system_state['drug_status']['armed'] = drug_controller.is_armed
    system_state['drug_status']['doses_remaining'] = drug_controller.doses_remaining
    
    return jsonify(system_state)

@app.route('/api/control/vns', methods=['POST'])
def control_vns():
    """Control the VNS stimulation"""
    data = request.get_json()
    level = data.get('level', 0)
    
    if vns_controller.set_level(level):
        return jsonify({"success": True, "message": f"VNS level set to {level}"})
    else:
        return jsonify({"success": False, "message": "Invalid VNS level"}), 400

@app.route('/api/control/drug', methods=['POST'])
def control_drug():
    """Control the drug delivery system"""
    data = request.get_json()
    action = data.get('action')
    
    if action == 'arm':
        if drug_controller.arm_system():
            return jsonify({"success": True, "message": "System armed"})
        else:
            return jsonify({"success": False, "message": "Cannot arm system"}), 400
    
    elif action == 'deliver':
        dose_level = data.get('dose_level', 1)
        if drug_controller.deliver_dose(dose_level):
            return jsonify({"success": True, "message": f"Dose {dose_level} delivered"})
        else:
            return jsonify({"success": False, "message": "Cannot deliver dose"}), 400
    
    elif action == 'refill':
        if drug_controller.refill():
            return jsonify({"success": True, "message": "System refilled"})
        else:
            return jsonify({"success": False, "message": "Refill failed"}), 400
    
    else:
        return jsonify({"success": False, "message": "Invalid action"}), 400

# Background task to simulate state transitions
def simulate_seizure_events():
    """Background task to simulate random seizure events"""
    while True:
        time.sleep(random.randint(30, 120))  # Wait 30-120 seconds between state changes
        biosensor_simulator.transition_state()
        
        # If transitioning to ictal state, generate a seizure alert
        if biosensor_simulator.current_mode == "ictal":
            add_alert("danger", "SEIZURE DETECTED! Emergency protocol activated.")
            
            # Auto-activate VNS at maximum level
            vns_controller.set_level(5)
            
            # Auto-arm drug delivery system
            drug_controller.arm_system()

# Start background tasks
def start_background_tasks():
    """Start all background simulation tasks"""
    seizure_simulator_thread = threading.Thread(target=simulate_seizure_events, daemon=True)
    seizure_simulator_thread.start()

if __name__ == '__main__':
    # Add initial logs
    add_log("system", "Dual Therapeutic System initialized")
    add_log("system", "Vagus Nerve Stimulation module ready")
    add_log("system", "Midazolam Auto-Injector module ready")
    add_log("system", "Seizure detection algorithm calibrated")
    
    # Start background tasks
    start_background_tasks()
    
    # Run the Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)