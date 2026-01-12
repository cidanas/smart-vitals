"""
Générateur de données AVEC ANOMALIES CRITIQUES GARANTIES
Ce script génère des données réalistes avec des zones d'anomalies VISIBLES
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import os

class SmartVitalsDataGeneratorWithCriticalEvents:
    def __init__(self, duration_hours=24, frequency_seconds=5):
        self.duration = duration_hours
        self.freq = frequency_seconds
        self.n_samples = int((duration_hours * 3600) / frequency_seconds)
        self.timestamps = self._generate_timestamps()
        self.anomaly_zones = []  # Pour tracker où sont les anomalies
        
        print(f"Générateur initialisé : {self.n_samples} échantillons sur {duration_hours}h")
        
    def _generate_timestamps(self):
        start = datetime.now() - timedelta(hours=self.duration)
        return [start + timedelta(seconds=i*self.freq) for i in range(self.n_samples)]
    
    def generate_patient_vitals_with_critical_zones(self):
        """
        Génère les données vitales du patient avec PLUSIEURS zones d'anomalies
        """
        print("\nGénération des constantes vitales...")
        
        # Initialisation avec valeurs NORMALES
        heart_rate = np.full(self.n_samples, 72.0)
        spo2 = np.full(self.n_samples, 98.0)
        body_temperature = np.full(self.n_samples, 37.0)
        respiratory_rate = np.full(self.n_samples, 16.0)
        bp_systolic = np.full(self.n_samples, 120.0)
        bp_diastolic = np.full(self.n_samples, 80.0)
        
        # Ajouter variations normales (petites)
        heart_rate += np.random.normal(0, 3, self.n_samples)
        spo2 += np.random.normal(0, 0.5, self.n_samples)
        body_temperature += np.random.normal(0, 0.2, self.n_samples)
        respiratory_rate += np.random.normal(0, 1, self.n_samples)
        bp_systolic += np.random.normal(0, 5, self.n_samples)
        bp_diastolic += np.random.normal(0, 3, self.n_samples)
        
        print("Valeurs normales générées")
        print(f"   HR: {heart_rate[0]:.1f} BPM | SpO2: {spo2[0]:.1f}% | Temp: {body_temperature[0]:.1f}°C")
        
        # ===== ZONE 1 : HYPOXIE CRITIQUE (30% du temps) =====
        zone1_start = int(self.n_samples * 0.30)
        zone1_duration = 200
        zone1_end = zone1_start + zone1_duration
        
        print(f"\nZONE 1 - HYPOXIE CRITIQUE")
        print(f"   Position: {zone1_start} à {zone1_end}")
        print(f"   Temps: ~{int(0.30*24)}h00 à ~{int((0.30*24) + (zone1_duration/self.n_samples*24))}h00")
        
        # Chute dramatique SpO2
        spo2[zone1_start:zone1_end] = np.linspace(98, 82, zone1_duration)
        # Compensation respiratoire
        respiratory_rate[zone1_start:zone1_end] = np.linspace(16, 28, zone1_duration)
        # Tachycardie compensatoire
        heart_rate[zone1_start:zone1_end] = np.linspace(72, 115, zone1_duration)
        
        self.anomaly_zones.append({
            "name": "Hypoxie Critique",
            "start": zone1_start,
            "end": zone1_end,
            "time_pct": 30,
            "severity": "CRITIQUE",
            "values": f"SpO2: 82%, HR: 115 BPM"
        })
        
        # ===== ZONE 2 : TACHYCARDIE + HYPERTHERMIE (55% du temps) =====
        zone2_start = int(self.n_samples * 0.55)
        zone2_duration = 150
        zone2_end = zone2_start + zone2_duration
        
        print(f"\nZONE 2 - TACHYCARDIE + HYPERTHERMIE")
        print(f"   Position: {zone2_start} à {zone2_end}")
        print(f"   Temps: ~{int(0.55*24)}h00 à ~{int((0.55*24) + (zone2_duration/self.n_samples*24))}h00")
        
        # Fièvre
        body_temperature[zone2_start:zone2_end] = np.linspace(37, 39.2, zone2_duration)
        # Tachycardie
        heart_rate[zone2_start:zone2_end] = np.linspace(75, 125, zone2_duration)
        
        self.anomaly_zones.append({
            "name": "Tachycardie + Hyperthermie",
            "start": zone2_start,
            "end": zone2_end,
            "time_pct": 55,
            "severity": "ATTENTION",
            "values": f"Temp: 39.2°C, HR: 125 BPM"
        })
        
        # ===== ZONE 3 : BRADYCARDIE (75% du temps) =====
        zone3_start = int(self.n_samples * 0.75)
        zone3_duration = 120
        zone3_end = zone3_start + zone3_duration
        
        print(f"\nZONE 3 - BRADYCARDIE CRITIQUE")
        print(f"   Position: {zone3_start} à {zone3_end}")
        print(f"   Temps: ~{int(0.75*24)}h00 à ~{int((0.75*24) + (zone3_duration/self.n_samples*24))}h00")
        
        # Chute rythme cardiaque
        heart_rate[zone3_start:zone3_end] = np.linspace(72, 42, zone3_duration)
        # SpO2 baisse aussi
        spo2[zone3_start:zone3_end] = np.linspace(98, 88, zone3_duration)
        
        self.anomaly_zones.append({
            "name": "Bradycardie Critique",
            "start": zone3_start,
            "end": zone3_end,
            "time_pct": 75,
            "severity": "CRITIQUE",
            "values": f"HR: 42 BPM, SpO2: 88%"
        })
        
        # Créer DataFrame
        df = pd.DataFrame({
            'timestamp': self.timestamps,
            'heart_rate': np.clip(heart_rate, 35, 150),
            'spo2': np.clip(spo2, 75, 100),
            'body_temperature': np.clip(body_temperature, 35, 41),
            'respiratory_rate': np.clip(respiratory_rate, 8, 35),
            'blood_pressure_systolic': np.clip(bp_systolic, 80, 180),
            'blood_pressure_diastolic': np.clip(bp_diastolic, 50, 120)
        })
        
        return df
    
    def generate_environment_with_correlations(self):
        """
        Génère les données environnementales CORRÉLÉES aux anomalies patient
        """
        print("\nGénération des capteurs environnement...")
        
        # Valeurs de base
        room_temp = np.full(self.n_samples, 21.5)
        humidity = np.full(self.n_samples, 45.0)
        co2 = np.full(self.n_samples, 600.0)
        light = np.full(self.n_samples, 150.0)
        noise = np.full(self.n_samples, 40.0)
        movement = np.zeros(self.n_samples)
        
        # Variations jour/nuit
        for i in range(self.n_samples):
            hour = (i / self.n_samples) * 24
            # Température suit cycle jour/nuit
            room_temp[i] += 2 * np.sin(2 * np.pi * hour / 24)
            # Lumière jour/nuit
            if 6 < hour < 20:
                light[i] = 300 + np.random.normal(0, 50)
            else:
                light[i] = 20 + np.random.normal(0, 10)
        
        # CORRÉLATIONS avec anomalies patient
        for zone in self.anomaly_zones:
            start, end = zone['start'], zone['end']
            
            if "Hypoxie" in zone['name']:
                # CO2 élevé corrélé à l'hypoxie
                co2[start:end] = np.linspace(600, 1200, end-start)
                # Mouvement (agitation)
                movement[start:int(start+30)] = 1
                    print(f"   Corrélation: CO2 élevé (1200 ppm) pendant hypoxie")
                
            elif "Hyperthermie" in zone['name']:
                # Température ambiante élevée
                room_temp[start:end] += 3
                print(f"   Corrélation: Température ambiante élevée (+3°C)")
        # Bruit aléatoire
        room_temp += np.random.normal(0, 0.3, self.n_samples)
        humidity += np.random.normal(0, 2, self.n_samples)
        co2 += np.random.normal(0, 30, self.n_samples)
        noise += np.random.exponential(3, self.n_samples)
        
        df = pd.DataFrame({
            'timestamp': self.timestamps,
            'room_temperature': np.clip(room_temp, 18, 28),
            'humidity': np.clip(humidity, 30, 70),
            'co2_level': np.clip(co2, 400, 1500),
            'light_intensity': np.clip(light, 10, 500),
            'noise_level': np.clip(noise, 25, 80),
            'movement_detected': movement.astype(int)
        })
        
        return df
    
    def generate_equipment_data(self):
        """
        Génère les données des équipements médicaux
        """
        print("\nGénération des équipements médicaux...")
        
        infusion_rate = np.random.choice([0, 50, 100], self.n_samples, p=[0.3, 0.5, 0.2])
        bed_angle = 30 + np.random.normal(0, 5, self.n_samples)
        alarm_state = np.zeros(self.n_samples)
        
        # Alarmes pendant les zones critiques
        for zone in self.anomaly_zones:
            if zone['severity'] == "CRITIQUE":
                alarm_state[zone['start']:zone['end']] = 2  # Critical alarm
        
        df = pd.DataFrame({
            'timestamp': self.timestamps,
            'infusion_rate': infusion_rate,
            'bed_angle': np.clip(bed_angle, 0, 90),
            'alarm_state': alarm_state,
            'equipment_status': ['operational'] * self.n_samples
        })
        
        return df
    
    def save_all_datasets(self, output_dir="data/synthetic/"):
        """
        Sauvegarde tous les datasets avec rapport détaillé
        """
        os.makedirs(output_dir, exist_ok=True)
        
        print("\n" + "="*70)
        print("GÉNÉRATION DES DATASETS AVEC ANOMALIES CRITIQUES")
        print("="*70)
        
        # Génération
        df_patient = self.generate_patient_vitals_with_critical_zones()
        df_env = self.generate_environment_with_correlations()
        df_equip = self.generate_equipment_data()
        
        # Sauvegarde
        df_patient.to_csv(f"{output_dir}patient_vitals.csv", index=False)
        df_env.to_csv(f"{output_dir}environment.csv", index=False)
        df_equip.to_csv(f"{output_dir}equipment.csv", index=False)
        
        # Profil patient
        patient_info = {
            "patient_id": "P001",
            "name": "Jean Dupont",
            "age": 68,
            "sex": "M",
            "diagnosis": "Post-opératoire chirurgie cardiaque",
            "allergies": ["Pénicilline"],
            "medications": ["Aspirine 100mg", "Métoprolol 50mg"],
            "admission_date": "2025-12-15"
        }
        
        with open(f"{output_dir}patient_profile.json", "w") as f:
            json.dump(patient_info, f, indent=2, ensure_ascii=False)
        
        # Rapport des anomalies
        report = {
            "generation_date": datetime.now().isoformat(),
            "total_samples": self.n_samples,
            "duration_hours": self.duration,
            "frequency_seconds": self.freq,
            "anomaly_zones": self.anomaly_zones
        }
        
        with open(f"{output_dir}anomalies_report.json", "w") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        # Affichage du rapport
        print("\n" + "="*70)
        print("GÉNÉRATION TERMINÉE AVEC SUCCÈS!")
        print("="*70)
        print(f"\nStatistiques:")
        print(f"   • Total échantillons: {self.n_samples}")
        print(f"   • Durée: {self.duration} heures")
        print(f"   • Fréquence: Toutes les {self.freq} secondes")
        
        print(f"\nZONES D'ANOMALIES GÉNÉRÉES: {len(self.anomaly_zones)}")
        print("="*70)
        
        for i, zone in enumerate(self.anomaly_zones, 1):
            print(f"\n{i}. {zone['name']} [{zone['severity']}]")
            print(f"   📍 Position slider: {zone['start']} à {zone['end']}")
            print(f"   Heure: ~{int(zone['time_pct']/100*24)}h00 ({zone['time_pct']}% du temps)")
            print(f"   Valeurs: {zone['values']}")
        
        print("\n" + "="*70)
        print("FICHIERS GÉNÉRÉS:")
        print("="*70)
        print(f"   {output_dir}patient_vitals.csv")
        print(f"   {output_dir}environment.csv")
        print(f"   {output_dir}equipment.csv")
        print(f"   {output_dir}patient_profile.json")
        print(f"   {output_dir}anomalies_report.json  ← RAPPORT DES ANOMALIES")
        
        print("\n" + "="*70)
        print("COMMENT VOIR LES ANOMALIES DANS STREAMLIT:")
        print("="*70)
        print("1. Lancez: streamlit run frontend/app.py")
        print("2. Dans la sidebar, trouvez 'Position temporelle'")
        print("3. Déplacez le slider vers ces positions:")
        for zone in self.anomaly_zones:
            print(f"   Position {zone['start']} (~{zone['time_pct']}%) → {zone['name']}")
        
        print("\n" + "="*70)
        
        # Vérification des anomalies
        print("\nVÉRIFICATION DES ANOMALIES:")
        print("="*70)
        for zone in self.anomaly_zones:
            mid_point = (zone['start'] + zone['end']) // 2
            hr = df_patient.iloc[mid_point]['heart_rate']
            spo2 = df_patient.iloc[mid_point]['spo2']
            temp = df_patient.iloc[mid_point]['body_temperature']
            print(f"\n{zone['name']} (position {mid_point}):")
            print(f"   HR: {hr:.1f} BPM | SpO2: {spo2:.1f}% | Temp: {temp:.1f}°C")
            
            # Vérifier si critique
            is_critical = False
            if spo2 < 90:
                print(f"   SpO2 CRITIQUE détecté: {spo2:.1f}% < 90%")
                is_critical = True
            if hr > 110 or hr < 50:
                print(f"   Rythme cardiaque ANORMAL: {hr:.1f} BPM")
                is_critical = True
            if temp > 38.5:
                print(f"   HYPERTHERMIE détectée: {temp:.1f}°C")
                is_critical = True
            
            if not is_critical:
                print(f"   ATTENTION: Les valeurs ne sont pas assez critiques!")
        
        print("\n" + "="*70)
        print("Génération terminée!")
        print("="*70 + "\n")


# EXÉCUTION PRINCIPALE
if __name__ == "__main__":
    generator = SmartVitalsDataGeneratorWithCriticalEvents(
        duration_hours=24,
        frequency_seconds=5
    )
    generator.save_all_datasets()