"""
Simulateur IoT multi-capteurs publiant sur MQTT
Repond a l'exigence: PLUSIEURS objets IoT avec correlations
"""

import paho.mqtt.client as mqtt
import pandas as pd
import json
import time
from datetime import datetime
import os
from dotenv import load_dotenv

# Ne pas utiliser colorama si non installe
try:
    from colorama import Fore, Style, init
    init(autoreset=True)
    USE_COLORS = True
except ImportError:
    USE_COLORS = False
    # Definir des classes vides si colorama n'est pas installe
    class Fore:
        GREEN = RED = YELLOW = CYAN = ""
    class Style:
        RESET_ALL = ""

load_dotenv()


class MultiSensorSimulator:
    """
    Simule plusieurs objets IoT:
    1. Capteurs patient (wearable)
    2. Capteurs environnement (chambre)
    3. Equipements medicaux (pompe, lit)
    """
    
    def __init__(self, broker_host="localhost", broker_port=1883):
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.client = mqtt.Client(client_id="smart_vitals_simulator")
        self.connected = False
        
        # Topics MQTT pour chaque type de capteur
        self.topics = {
            "patient": "hospital/room_12/patient/vitals",
            "environment": "hospital/room_12/environment/sensors",
            "equipment": "hospital/room_12/equipment/status",
            "alerts": "hospital/room_12/alerts"
        }
        
        # Chargement des donnees
        self.data_dir = "data/synthetic/"
        self.load_datasets()
        
    def load_datasets(self):
        """Charge les datasets generes"""
        try:
            self.df_patient = pd.read_csv(f"{self.data_dir}patient_vitals.csv")
            self.df_env = pd.read_csv(f"{self.data_dir}environment.csv")
            self.df_equip = pd.read_csv(f"{self.data_dir}equipment.csv")
            
            with open(f"{self.data_dir}patient_profile.json", "r") as f:
                self.patient_profile = json.load(f)
            
            print(f"[OK] Donnees chargees: {len(self.df_patient)} echantillons")
        except FileNotFoundError as e:
            print(f"[ERREUR] Fichier non trouve: {e}")
            print("[INFO] Executez d'abord: python simulators/data_generator.py")
            raise
    
    def connect(self):
        """Connexion au broker MQTT"""
        def on_connect(client, userdata, flags, rc):
            if rc == 0:
                self.connected = True
                print(f"[OK] Connecte au broker MQTT {self.broker_host}:{self.broker_port}")
            else:
                self.connected = False
                print(f"[ERREUR] Echec connexion MQTT, code: {rc}")
                if rc == 1:
                    print("  Code 1: Version du protocole incorrecte")
                elif rc == 2:
                    print("  Code 2: Identifiant client invalide")
                elif rc == 3:
                    print("  Code 3: Serveur indisponible")
                elif rc == 4:
                    print("  Code 4: Nom d'utilisateur/mot de passe incorrect")
                elif rc == 5:
                    print("  Code 5: Non autorise")
        
        def on_publish(client, userdata, mid):
            """Callback quand un message est publie"""
            pass  # Silencieux pour ne pas polluer la console
        
        def on_disconnect(client, userdata, rc):
            """Callback de deconnexion"""
            self.connected = False
            if rc != 0:
                print(f"[ATTENTION] Deconnexion inattendue, code: {rc}")
        
        self.client.on_connect = on_connect
        self.client.on_publish = on_publish
        self.client.on_disconnect = on_disconnect
        
        try:
            print(f"[INFO] Connexion au broker {self.broker_host}:{self.broker_port}...")
            self.client.connect(self.broker_host, self.broker_port, 60)
            self.client.loop_start()
            
            # Attendre la connexion
            timeout = 5
            start_time = time.time()
            while not self.connected and (time.time() - start_time) < timeout:
                time.sleep(0.1)
            
            if not self.connected:
                print("[ERREUR] Timeout de connexion MQTT")
                print("[INFO] Verifiez que Mosquitto est lance: mosquitto -v")
                raise ConnectionError("Impossible de se connecter au broker MQTT")
                
        except Exception as e:
            print(f"[ERREUR] Erreur connexion broker: {e}")
            print("[INFO] Assurez-vous que Mosquitto est lance: mosquitto -v")
            print("[INFO] Ou utilisez un broker cloud dans .env: MQTT_BROKER=test.mosquitto.org")
            raise
    
    def publish_sensor_data(self, index):
        """
        Publie les donnees de TOUS les capteurs pour un instant donne
        Simule plusieurs objets IoT en parallele
        """
        timestamp = datetime.now().isoformat()
        
        # 1. CAPTEUR PATIENT (Objet IoT #1)
        patient_data = {
            "device_id": "wearable_001",
            "patient_id": self.patient_profile["patient_id"],
            "timestamp": timestamp,
            "vitals": {
                "heart_rate": float(self.df_patient.iloc[index]['heart_rate']),
                "spo2": float(self.df_patient.iloc[index]['spo2']),
                "body_temperature": float(self.df_patient.iloc[index]['body_temperature']),
                "respiratory_rate": float(self.df_patient.iloc[index]['respiratory_rate']),
                "blood_pressure": {
                    "systolic": float(self.df_patient.iloc[index]['blood_pressure_systolic']),
                    "diastolic": float(self.df_patient.iloc[index]['blood_pressure_diastolic'])
                }
            }
        }
        
        # 2. CAPTEURS ENVIRONNEMENT (Objets IoT #2-6)
        env_data = {
            "device_id": "env_sensor_hub",
            "room_id": "room_12",
            "timestamp": timestamp,
            "sensors": {
                "thermostat": {
                    "device_id": "thermo_001",
                    "temperature": float(self.df_env.iloc[index]['room_temperature']),
                    "humidity": float(self.df_env.iloc[index]['humidity'])
                },
                "air_quality": {
                    "device_id": "air_001",
                    "co2_ppm": float(self.df_env.iloc[index]['co2_level'])
                },
                "ambient": {
                    "device_id": "ambient_001",
                    "light_lux": float(self.df_env.iloc[index]['light_intensity']),
                    "noise_db": float(self.df_env.iloc[index]['noise_level'])
                },
                "motion": {
                    "device_id": "pir_001",
                    "movement_detected": bool(self.df_env.iloc[index]['movement_detected'])
                }
            }
        }
        
        # 3. EQUIPEMENTS MEDICAUX (Objets IoT #7-8)
        equip_data = {
            "room_id": "room_12",
            "timestamp": timestamp,
            "devices": {
                "infusion_pump": {
                    "device_id": "pump_001",
                    "rate_ml_per_hour": float(self.df_equip.iloc[index]['infusion_rate']),
                    "volume_infused": float(index * 2.5),
                    "status": "running" if self.df_equip.iloc[index]['infusion_rate'] > 0 else "idle"
                },
                "smart_bed": {
                    "device_id": "bed_001",
                    "angle_degrees": float(self.df_equip.iloc[index]['bed_angle']),
                    "weight_kg": 75.5,
                    "occupancy": True
                }
            }
        }
        
        # Publication sur les topics
        result1 = self.client.publish(self.topics["patient"], json.dumps(patient_data), qos=0)
        result2 = self.client.publish(self.topics["environment"], json.dumps(env_data), qos=0)
        result3 = self.client.publish(self.topics["equipment"], json.dumps(equip_data), qos=0)
        
        # Verification des publications
        if result1.rc != mqtt.MQTT_ERR_SUCCESS:
            print(f"[ERREUR] Echec publication patient, code: {result1.rc}")
        if result2.rc != mqtt.MQTT_ERR_SUCCESS:
            print(f"[ERREUR] Echec publication environnement, code: {result2.rc}")
        if result3.rc != mqtt.MQTT_ERR_SUCCESS:
            print(f"[ERREUR] Echec publication equipement, code: {result3.rc}")
        
        # Detection et publication d'alertes
        self._check_and_publish_alerts(index, patient_data, env_data)
        
        # Log
        hr = patient_data["vitals"]["heart_rate"]
        spo2 = patient_data["vitals"]["spo2"]
        temp_body = patient_data["vitals"]["body_temperature"]
        temp_room = env_data["sensors"]["thermostat"]["temperature"]
        co2 = env_data["sensors"]["air_quality"]["co2_ppm"]
        
        # Indicateurs d'alerte
        hr_alert = "[!]" if hr > 100 or hr < 50 else "   "
        spo2_alert = "[!]" if spo2 < 90 else "   "
        temp_alert = "[!]" if temp_body > 38 else "   "
        
        print(f"[{datetime.now().strftime('%H:%M:%S')}] "
              f"{hr_alert} HR:{hr:5.0f} bpm | "
              f"{spo2_alert} SpO2:{spo2:5.1f}% | "
              f"{temp_alert} T:{temp_body:4.1f}C | "
              f"Tamb:{temp_room:4.1f}C | "
              f"CO2:{co2:4.0f}ppm | "
              f"Index:{index:5d}/{len(self.df_patient)}")
    
    def _check_and_publish_alerts(self, index, patient_data, env_data):
        """
        Analyse correlations et genere des alertes
        """
        vitals = patient_data["vitals"]
        alerts = []
        
        # Alerte hypoxie
        if vitals["spo2"] < 90:
            alert = {
                "timestamp": patient_data["timestamp"],
                "level": "critical" if vitals["spo2"] < 85 else "warning",
                "type": "hypoxia",
                "message": f"SpO2 critique: {vitals['spo2']:.1f}%",
                "correlated_data": {
                    "heart_rate": vitals["heart_rate"],
                    "respiratory_rate": vitals["respiratory_rate"],
                    "co2_level": env_data["sensors"]["air_quality"]["co2_ppm"]
                }
            }
            alerts.append(alert)
        
        # Alerte tachycardie avec correlation temperature
        if vitals["heart_rate"] > 100:
            alert = {
                "timestamp": patient_data["timestamp"],
                "level": "warning",
                "type": "tachycardia",
                "message": f"Rythme cardiaque eleve: {vitals['heart_rate']:.0f} BPM",
                "correlated_data": {
                    "body_temperature": vitals["body_temperature"],
                    "room_temperature": env_data["sensors"]["thermostat"]["temperature"],
                    "possible_cause": "hyperthermia" if vitals["body_temperature"] > 38 else "stress"
                }
            }
            alerts.append(alert)
        
        # Alerte bradycardie
        if vitals["heart_rate"] < 50:
            alert = {
                "timestamp": patient_data["timestamp"],
                "level": "critical",
                "type": "bradycardia",
                "message": f"Bradycardie critique: {vitals['heart_rate']:.0f} BPM",
                "correlated_data": {
                    "spo2": vitals["spo2"],
                    "blood_pressure": vitals["blood_pressure"]
                }
            }
            alerts.append(alert)
        
        # Publier les alertes
        for alert in alerts:
            self.client.publish(self.topics["alerts"], json.dumps(alert), qos=0)
            print(f"[ALERTE {alert['level'].upper()}] {alert['message']}")
    
    def simulate(self, speed_factor=1.0, loop=False):
        """
        Lance la simulation
        
        Args:
            speed_factor: Vitesse (1.0 = temps reel, 10.0 = 10x plus rapide)
            loop: Boucler les donnees indefiniment
        """
        self.connect()
        time.sleep(1)
        
        print(f"\n{'='*80}")
        print(f"SMART-VITALS - SIMULATEUR IoT MULTI-CAPTEURS")
        print(f"{'='*80}")
        print(f"Patient      : {self.patient_profile['name']} (ID: {self.patient_profile['patient_id']})")
        print(f"Age          : {self.patient_profile['age']} ans")
        print(f"Vitesse      : x{speed_factor}")
        print(f"Mode         : {'Boucle continue' if loop else 'Une seule passe'}")
        print(f"Echantillons : {len(self.df_patient)}")
        print(f"\nTopics MQTT:")
        for name, topic in self.topics.items():
            print(f"  - {topic}")
        print(f"{'='*80}\n")
        
        if not self.connected:
            print("[ERREUR] Non connecte au broker MQTT. Arret.")
            return
        
        try:
            iteration = 0
            while True:
                iteration += 1
                if loop:
                    print(f"\n[INFO] Iteration #{iteration}\n")
                
                for i in range(len(self.df_patient)):
                    self.publish_sensor_data(i)
                    time.sleep(5 / speed_factor)
                
                if not loop:
                    break
                
                print(f"\n[INFO] Fin de l'iteration #{iteration}. Redemarrage...\n")
                
        except KeyboardInterrupt:
            print(f"\n\n[INFO] Simulation arretee par l'utilisateur")
        except Exception as e:
            print(f"\n[ERREUR] Erreur pendant la simulation: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.client.loop_stop()
            self.client.disconnect()
            print(f"[OK] Deconnexion MQTT reussie")


if __name__ == "__main__":
    # Configuration depuis .env
    BROKER = os.getenv("MQTT_BROKER", "localhost")
    PORT = int(os.getenv("MQTT_PORT", 1883))
    
    print(f"SMART-VITALS - Simulateur IoT\n")
    print(f"Configuration MQTT:")
    print(f"  Broker: {BROKER}")
    print(f"  Port  : {PORT}\n")
    
    # Creer simulateur
    try:
        simulator = MultiSensorSimulator(broker_host=BROKER, broker_port=PORT)
    except Exception as e:
        print(f"\n[ERREUR FATALE] Impossible de creer le simulateur: {e}")
        exit(1)
    
    # Options de lancement
    print(f"Options de simulation:")
    print("  1. Simulation 10x rapide (mode demo - recommande)")
    print("  2. Simulation temps reel (5 secondes par echantillon)")
    print("  3. Simulation 10x rapide en boucle continue")
    print("  4. Simulation 100x rapide (tres rapide, pour tests)")
    
    choice = input("\nChoisissez une option (1-4) [1]: ").strip() or "1"
    
    print()
    
    if choice == "1":
        simulator.simulate(speed_factor=10.0, loop=False)
    elif choice == "2":
        simulator.simulate(speed_factor=1.0, loop=False)
    elif choice == "3":
        simulator.simulate(speed_factor=10.0, loop=True)
    elif choice == "4":
        simulator.simulate(speed_factor=100.0, loop=False)
    else:
        print(f"[ATTENTION] Option invalide. Utilisation de l'option 1.")
        simulator.simulate(speed_factor=10.0, loop=False)