"""
Détecteur d'anomalies ML pour Smart-Vitals
Utilise Isolation Forest pour détecter les anomalies dans les constantes vitales
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import os


class AnomalyDetector:
    """
    Détecteur d'anomalies pour données médicales multi-capteurs
    Combine données patient + environnement pour détection contextuelle
    """
    
    def __init__(self, contamination=0.05):
        """
        Args:
            contamination: Proportion d'anomalies attendues (5% par défaut)
        """
        self.contamination = contamination
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.is_trained = False
        
    def prepare_features(self, df_patient, df_environment=None):
        """
        Prépare les features pour le modèle ML
        Combine patient + environnement pour détection contextuelle
        
        Args:
            df_patient: DataFrame avec constantes vitales
            df_environment: DataFrame avec capteurs environnementaux (optionnel)
        
        Returns:
            DataFrame avec features normalisées
        """
        # Features patient
        features = df_patient[[
            'heart_rate',
            'spo2',
            'body_temperature',
            'respiratory_rate',
            'blood_pressure_systolic',
            'blood_pressure_diastolic'
        ]].copy()
        
        # Ajouter features dérivées
        features['pulse_pressure'] = features['blood_pressure_systolic'] - features['blood_pressure_diastolic']
        features['hr_rr_ratio'] = features['heart_rate'] / features['respiratory_rate']
        
        # Ajouter contexte environnemental si disponible
        if df_environment is not None:
            features['room_temperature'] = df_environment['room_temperature']
            features['co2_level'] = df_environment['co2_level']
            features['noise_level'] = df_environment['noise_level']
            
            # Feature de corrélation température
            features['temp_diff'] = features['body_temperature'] - features['room_temperature']
        
        self.feature_columns = features.columns.tolist()
        return features
    
    def train(self, df_patient, df_environment=None, save_path='ai_engine/models/'):
        """
        Entraîne le modèle de détection d'anomalies
        
        Args:
            df_patient: DataFrame d'entraînement (constantes vitales)
            df_environment: DataFrame environnement (optionnel)
            save_path: Chemin pour sauvegarder le modèle
        """
        print("Préparation des données d'entraînement...")
        
        # Préparer features
        X = self.prepare_features(df_patient, df_environment)
        
        # Normalisation
        X_scaled = self.scaler.fit_transform(X)
        
        print(f"Features utilisées: {self.feature_columns}")
        print(f"Nombre d'échantillons: {len(X)}")
        
        # Entraînement Isolation Forest
        print("Entraînement du modèle Isolation Forest...")
        self.model = IsolationForest(
            contamination=self.contamination,
            random_state=42,
            n_estimators=100,
            max_samples='auto'
        )
        
        self.model.fit(X_scaled)
        self.is_trained = True
        
        # Évaluation sur données d'entraînement
        predictions = self.model.predict(X_scaled)
        n_anomalies = np.sum(predictions == -1)
        pct_anomalies = (n_anomalies / len(predictions)) * 100
        
        print(f"Modèle entraîné!")
        print(f"Anomalies détectées: {n_anomalies} ({pct_anomalies:.2f}%)")
        
        # Sauvegarder le modèle
        if save_path:
            os.makedirs(save_path, exist_ok=True)
            model_file = os.path.join(save_path, 'anomaly_detector.pkl')
            scaler_file = os.path.join(save_path, 'scaler.pkl')
            
            joblib.dump(self.model, model_file)
            joblib.dump(self.scaler, scaler_file)
            
            # Sauvegarder config
            config = {
                'feature_columns': self.feature_columns,
                'contamination': self.contamination
            }
            import json
            with open(os.path.join(save_path, 'config.json'), 'w') as f:
                json.dump(config, f, indent=2)
            
            print(f"Modèle sauvegardé dans {save_path}")
    
    def load(self, model_path='ai_engine/models/'):
        """
        Charge un modèle pré-entraîné
        
        Args:
            model_path: Chemin du modèle
        """
        try:
            model_file = os.path.join(model_path, 'anomaly_detector.pkl')
            scaler_file = os.path.join(model_path, 'scaler.pkl')
            config_file = os.path.join(model_path, 'config.json')
            
            self.model = joblib.load(model_file)
            self.scaler = joblib.load(scaler_file)
            
            import json
            with open(config_file, 'r') as f:
                config = json.load(f)
            
            self.feature_columns = config['feature_columns']
            self.contamination = config['contamination']
            self.is_trained = True
            
            print(f"Modèle chargé depuis {model_path}")
            
        except FileNotFoundError:
            print(f"Modèle non trouvé dans {model_path}")
            print("Entraînez d'abord le modèle avec .train()")
    
    def detect(self, df_patient, df_environment=None):
        """
        Détecte les anomalies dans de nouvelles données
        
        Args:
            df_patient: DataFrame avec nouvelles constantes vitales
            df_environment: DataFrame environnement (optionnel)
        
        Returns:
            dict avec résultats de détection
        """
        if not self.is_trained:
            raise ValueError("Modèle non entraîné! Appelez .train() d'abord.")
        
        # Préparer features
        X = self.prepare_features(df_patient, df_environment)
        X_scaled = self.scaler.transform(X)
        
        # Prédictions (-1 = anomalie, 1 = normal)
        predictions = self.model.predict(X_scaled)
        
        # Scores d'anomalie (plus négatif = plus anormal)
        anomaly_scores = self.model.decision_function(X_scaled)
        
        # Normaliser scores entre 0-100 (100 = très anormal)
        scores_normalized = -anomaly_scores  # Inverser (plus positif = plus anormal)
        scores_normalized = (scores_normalized - scores_normalized.min()) / \
                           (scores_normalized.max() - scores_normalized.min()) * 100
        
        # Créer DataFrame de résultats
        results = pd.DataFrame({
            'is_anomaly': predictions == -1,
            'anomaly_score': scores_normalized,
            'risk_level': pd.cut(scores_normalized, 
                                bins=[0, 33, 66, 100],
                                labels=['Faible', 'Moyen', 'Élevé'])
        })
        
        # Ajouter constantes vitales pour contexte
        results['heart_rate'] = df_patient['heart_rate'].values
        results['spo2'] = df_patient['spo2'].values
        results['body_temperature'] = df_patient['body_temperature'].values
        
        return results
    
    def get_anomaly_details(self, df_patient, df_environment, index):
        """
        Obtient les détails d'une anomalie spécifique
        
        Args:
            df_patient: DataFrame patient
            df_environment: DataFrame environnement
            index: Index de l'anomalie à analyser
        
        Returns:
            dict avec détails de l'anomalie
        """
        # Préparer données
        X = self.prepare_features(df_patient, df_environment)
        row = X.iloc[index]
        
        # Comparer aux valeurs normales (médiane)
        normal_values = X.median()
        
        details = {
            'timestamp': index,
            'anomaly_score': self.detect(
                df_patient.iloc[[index]], 
                df_environment.iloc[[index]] if df_environment is not None else None
            )['anomaly_score'].values[0],
            'deviations': {}
        }
        
        # Identifier les features les plus déviantes
        for col in self.feature_columns:
            deviation = abs(row[col] - normal_values[col]) / normal_values[col] * 100
            if deviation > 10:  # Plus de 10% de déviation
                details['deviations'][col] = {
                    'value': float(row[col]),
                    'normal': float(normal_values[col]),
                    'deviation_pct': float(deviation)
                }
        
        return details


# Exemple d'utilisation
if __name__ == "__main__":
    print("Test du Détecteur d'Anomalies\n")
    
    # Charger données
    try:
        df_patient = pd.read_csv("data/synthetic/patient_vitals.csv")
        df_env = pd.read_csv("data/synthetic/environment.csv")
        
        print(f"Données chargées: {len(df_patient)} échantillons\n")
        
        # Créer et entraîner le détecteur
        detector = AnomalyDetector(contamination=0.05)
        detector.train(df_patient, df_env)
        
        print("\n" + "="*60)
        print("DÉTECTION D'ANOMALIES")
        print("="*60 + "\n")
        
        # Détecter anomalies
        results = detector.detect(df_patient, df_env)
        
        # Afficher statistiques
        n_anomalies = results['is_anomaly'].sum()
        print(f"Total anomalies: {n_anomalies}")
        print(f"Pourcentage: {n_anomalies/len(results)*100:.2f}%\n")
        
        # Afficher top 5 anomalies
        top_anomalies = results.nlargest(5, 'anomaly_score')
        print("Top 5 anomalies les plus critiques:\n")
        
        for idx, row in top_anomalies.iterrows():
            print(f"Index {idx}:")
            print(f"  Score: {row['anomaly_score']:.1f}/100")
            print(f"  Risque: {row['risk_level']}")
            print(f"  HR: {row['heart_rate']:.0f} BPM | SpO2: {row['spo2']:.1f}% | T°: {row['body_temperature']:.1f}°C")
            print()
        
        # Analyse détaillée d'une anomalie
        if n_anomalies > 0:
            anomaly_idx = results[results['is_anomaly']].index[0]
            details = detector.get_anomaly_details(df_patient, df_env, anomaly_idx)
            
            print("\n" + "="*60)
            print(f"ANALYSE DÉTAILLÉE - Anomalie #{anomaly_idx}")
            print("="*60 + "\n")
            print(f"Score d'anomalie: {details['anomaly_score']:.1f}/100\n")
            print("Déviations significatives:")
            for feature, info in details['deviations'].items():
                print(f"  • {feature}:")
                print(f"    Valeur: {info['value']:.2f}")
                print(f"    Normal: {info['normal']:.2f}")
                print(f"    Déviation: +{info['deviation_pct']:.1f}%")
        
    except FileNotFoundError:
        print("Données non trouvées. Exécutez d'abord: python simulators/data_generator.py")