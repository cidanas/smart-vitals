# Smart-Vitals : Système de Surveillance Médicale Intelligente

Système IoT de surveillance médicale en temps réel avec analyse par intelligence artificielle, combinant multiples capteurs corrélés (patient, environnement, équipements médicaux) et un assistant conversationnel basé sur LLM.

## Table des Matières

- [Vue d'ensemble](#vue-densemble)
- [Caractéristiques principales](#caractéristiques-principales)
- [Architecture technique](#architecture-technique)
- [Technologies utilisées](#technologies-utilisées)
- [Prérequis](#prérequis)
- [Installation](#installation)
- [Configuration](#configuration)
- [Utilisation](#utilisation)
- [Fonctionnalités avancées](#fonctionnalités-avancées)
- [Guide de test](#guide-de-test)
- [Dépannage](#dépannage)
- [Documentation technique](#documentation-technique)

## Vue d'ensemble

Smart-Vitals est un projet académique démontrant l'intégration de plusieurs technologies IoT et IA pour la surveillance médicale :

- **Multi-capteurs IoT** : 7+ capteurs distincts avec corrélations physiologiques
- **Intelligence Artificielle** : Agent LLM médical conversationnel (LangChain + Groq)
- **Machine Learning** : Détection d'anomalies prédictive
- **Visualisation temps réel** : Dashboard interactif avec Streamlit
- **Architecture distribuée** : Communication MQTT standard avec Node-RED
- **Base de connaissances** : RAG médical avec ChromaDB

## Caractéristiques principales

### Capteurs et objets IoT

#### 1. Capteurs Patient (Wearable/Moniteur)
- Rythme cardiaque (HR) : 40-160 BPM
- Saturation en oxygène (SpO2) : 75-100%
- Température corporelle : 35.5-40°C
- Fréquence respiratoire (RR) : 8-30 respirations/min
- Pression artérielle systolique/diastolique : 80-180 / 50-120 mmHg

#### 2. Capteurs Environnementaux (5 capteurs distincts)
- **Thermostat intelligent** : Température ambiante (18-26°C), Humidité (30-70%)
- **Capteur qualité de l'air** : CO2 (400-2000 ppm)
- **Capteur ambiance** : Luminosité (0-1000 lux), Niveau sonore (30-80 dB)
- **Détecteur de mouvement** : Capteur PIR (présence/absence)

#### 3. Équipements Médicaux Connectés
- **Pompe à perfusion** : Débit (0-999 mL/h), Volume administré
- **Lit intelligent** : Angle d'inclinaison (0-60°), Distribution du poids

### Corrélations Multi-Capteurs

Le système génère et analyse des corrélations physiologiques réalistes :

- **Température corporelle ↔ Rythme cardiaque** (+0.45) : Chaque degré au-dessus de 37°C augmente le rythme de ~10 BPM
- **SpO2 ↔ Fréquence respiratoire** (-0.40) : Compensation respiratoire lors d'hypoxie
- **SpO2 ↔ CO2 ambiant** (-0.30) : Impact de la qualité de l'air sur l'oxygénation
- **Température corporelle ↔ Température ambiante** (+0.35) : Influence environnementale
- **Rythme cardiaque ↔ Température ambiante** (+0.25) : Stress thermique

### Intelligence Artificielle

- **Agent LLM médical** : Assistant conversationnel capable d'analyser les données, détecter les anomalies et recommander des actions
- **Détection d'anomalies ML** : Algorithme Isolation Forest pour identifier les patterns anormaux
- **RAG médical** : Recherche dans une base de connaissances vectorielle pour réponses contextualisées
- **Analyse temps réel** : Traitement continu des flux de données MQTT

## Architecture technique

```
┌─────────────────────────────────────────────────────────────┐
│                    COUCHE GÉNÉRATION                        │
│  data_generator.py → Génère 24h de données corrélées       │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                     COUCHE IoT                              │
│  patient_simulator.py → Publie sur topics MQTT              │
│  Topics: hospital/room_12/{patient|environment|equipment}   │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                  COUCHE COMMUNICATION                       │
│  Mosquitto MQTT Broker (localhost:1883)                     │
│  Node-RED (optionnel) → Routage et transformation          │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                   COUCHE INTELLIGENCE                       │
│  llm_agent.py → Analyse contextuelle avec Groq LLM          │
│  anomaly_detector.py → Détection ML d'anomalies             │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                  COUCHE PRÉSENTATION                        │
│  Streamlit Dashboard (localhost:8501)                       │
│  - Visualisation temps réel                                 │
│  - Graphiques interactifs                                   │
│  - Chat IA médical                                          │
│  - Matrice de corrélations                                  │
└─────────────────────────────────────────────────────────────┘
```

## Technologies utilisées

| Catégorie | Technologie | Usage |
|-----------|-------------|-------|
| **Langage** | Python 3.9+ | Développement principal |
| **IoT** | MQTT (Paho) | Communication inter-objets |
| **Orchestration** | Node-RED | Routage de flux de données |
| **IA Générative** | Groq API | LLM (Llama 3.1 70B) |
| **Framework IA** | LangChain | Orchestration d'agents |
| **Machine Learning** | Scikit-learn | Isolation Forest |
| **Base vectorielle** | ChromaDB | RAG médical |
| **Frontend** | Streamlit | Interface utilisateur |
| **Visualisation** | Plotly | Graphiques interactifs |
| **Data Science** | Pandas, NumPy | Traitement de données |
| **Stockage** | InfluxDB (optionnel) | Base de données temporelles |

## Prérequis

### Logiciels requis

- **Python 3.9 ou supérieur**
- **Mosquitto MQTT Broker**
- **Node.js 14+** (optionnel, pour Node-RED)

### Installation Mosquitto

**Ubuntu/Debian :**
```bash
sudo apt-get update
sudo apt-get install mosquitto mosquitto-clients
sudo systemctl start mosquitto
sudo systemctl enable mosquitto
```

**macOS (avec Homebrew) :**
```bash
brew install mosquitto
brew services start mosquitto
```

**Windows :**
Télécharger depuis https://mosquitto.org/download/ et suivre l'installateur.

**Alternative : Broker cloud gratuit**
Pour les tests sans installation locale, utilisez `test.mosquitto.org` dans la configuration.

## Installation

### Étape 1 : Préparation de l'environnement

```bash
# Cloner ou télécharger le projet
cd smart-vitals

# Créer un environnement virtuel Python
python3 -m venv venv

# Activer l'environnement
# Linux/Mac :
source venv/bin/activate
# Windows :
venv\Scripts\activate

# Mettre à jour pip
pip install --upgrade pip

# Installer les dépendances
pip install -r requirements.txt
```

### Étape 2 : Vérification de l'installation

```bash
# Vérifier la version Python
python --version  # Doit afficher 3.9 ou supérieur

# Vérifier les packages installés
pip list | grep -E "langchain|groq|paho-mqtt|streamlit"

# Tester Mosquitto
mosquitto -v
# Devrait afficher "mosquitto version X.X.X starting"
```

## Configuration

### Fichier .env

Créer un fichier `.env` à la racine du projet avec le contenu suivant :

```env
# API Groq (OBLIGATOIRE)
# Obtenir gratuitement sur : https://console.groq.com/keys
GROQ_API_KEY=gsk_votre_cle_api_ici

# Configuration MQTT
MQTT_BROKER=localhost
MQTT_PORT=1883
# Alternative pour tests : test.mosquitto.org
# MQTT_BROKER=test.mosquitto.org

# Configuration InfluxDB (optionnel)
INFLUXDB_URL=http://localhost:8086
INFLUXDB_TOKEN=votre_token_influxdb
INFLUXDB_ORG=smart-vitals
INFLUXDB_BUCKET=sensor_data

# Configuration Streamlit
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_ADDRESS=localhost
```

### Obtenir une clé API Groq

1. Créer un compte gratuit sur https://console.groq.com
2. Aller dans "API Keys"
3. Cliquer sur "Create API Key"
4. Copier la clé et la coller dans `.env`

**Modèles Groq disponibles :**
- `llama-3.1-70b-versatile` (Recommandé - meilleur équilibre performance/qualité)
- `mixtral-8x7b-32768` (Rapide)
- `llama-3.1-8b-instant` (Tests rapides)

**Limites gratuites :**
- 30 requêtes par minute
- Pas de limite mensuelle

### Test de la configuration

```bash
# Tester la clé Groq
curl -X POST "https://api.groq.com/openai/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $GROQ_API_KEY" \
  -d '{
    "model": "llama-3.1-70b-versatile",
    "messages": [{"role": "user", "content": "Test"}],
    "max_tokens": 100
  }'

# Vérifier la variable d'environnement
echo $GROQ_API_KEY  # Ne doit pas être vide
```

## Utilisation

### Workflow complet de démarrage

#### 1. Génération des données synthétiques

```bash
# Générer 24 heures de données avec anomalies
python simulators/data_generator.py
```

**Sortie attendue :**
```
Génération des données synthétiques...
Dataset patient généré : 17280 échantillons (24h, 5s intervalle)
Dataset environnement généré : 17280 échantillons
Dataset équipements généré : 17280 échantillons
Profil patient créé

ZONES D'ANOMALIES GÉNÉRÉES : 3

1. Hypoxie Critique [CRITIQUE]
   Position slider : 5184 à 5384
   Heure : ~7h00 (30% du temps)
   Valeurs : SpO2: 82%, HR: 115 BPM

2. Tachycardie + Hyperthermie [ATTENTION]
   Position slider : 9504 à 9654
   Heure : ~13h00 (55% du temps)
   Valeurs : Temp: 39.2°C, HR: 125 BPM

3. Bradycardie Critique [CRITIQUE]
   Position slider : 12960 à 13080
   Heure : ~18h00 (75% du temps)
   Valeurs : HR: 42 BPM, SpO2: 88%

Fichiers générés dans : data/synthetic/
```

**Note :** Notez bien ces positions pour les tests ultérieurs.

#### 2. Démarrage du broker MQTT

```bash
# Terminal 1
mosquitto -v
```

**Sortie attendue :**
```
1735689600: mosquitto version 2.0.x starting
1735689600: Using default config
1735689600: Starting in local only mode
1735689600: Opening ipv4 listen socket on port 1883
```

#### 3. Lancement du simulateur IoT

```bash
# Terminal 2
python simulators/mqtt_simulator.py
```

**Sortie attendue :**
```
Connexion au broker MQTT : localhost:1883
Chargement des données depuis data/synthetic/
Démarrage de la simulation...
[12:34:56] Publié : hospital/room_12/patient/vitals
[12:34:56] Publié : hospital/room_12/environment/sensors
[12:34:56] Publié : hospital/room_12/equipment/status
```

#### 4. Lancement de l'interface Streamlit

```bash
# Terminal 3
streamlit run frontend/app.py
```

**Accès :** http://localhost:8501

### Installation Node-RED (optionnel)

```bash
# Installation globale
npm install -g --unsafe-perm node-red

# Démarrage
node-red

# Accès
# Interface : http://localhost:1880
```

**Importation des flows :**
1. Ouvrir http://localhost:1880
2. Menu (≡) → Import
3. Copier le contenu de `node-red/flows.json`
4. Deploy

## Fonctionnalités avancées

### Interface Streamlit - Guide d'utilisation

#### Onglet "Surveillance Temps Réel"

**Contrôles principaux :**

1. **Position Temporelle (Slider)** : 0 - 17280
   - Représente OÙ vous êtes dans les 24 heures
   - 0 = 00h00 (minuit)
   - 8640 = 12h00 (midi)
   - 17280 = 23h59

2. **Fenêtre Temporelle** : 50 - 500 points
   - Représente COMBIEN de données vous visualisez
   - 50 = Zoom fort (détails)
   - 100 = Équilibre recommandé
   - 500 = Vue d'ensemble large

**Graphiques disponibles :**
- Constantes vitales patient (HR, SpO2, Température, RR, PA)
- Capteurs environnementaux (Température, CO2, Humidité, Luminosité, Bruit)
- État des équipements (Pompe perfusion, Lit intelligent)
- Alertes et seuils critiques

#### Onglet "Corrélations Multi-Capteurs"

**Graphique 1 : Nuage de points (Scatter Plot)**
- Axe X : Température corporelle
- Axe Y : Rythme cardiaque
- Couleur : Température ambiante
- **Interprétation :** Visualise la corrélation positive entre fièvre et tachycardie

**Graphique 2 : Matrice de corrélations (Heatmap)**
- Coefficient de Pearson entre toutes les variables
- Valeurs : -1 (corrélation négative parfaite) à +1 (corrélation positive parfaite)

**Corrélations clés à observer :**

| Variables | Coefficient | Signification clinique |
|-----------|-------------|------------------------|
| HR ↔ T_corp | +0.45 | Fièvre augmente le rythme cardiaque |
| SpO2 ↔ RR | -0.40 | Hypoxie provoque tachypnée compensatoire |
| SpO2 ↔ CO2 | -0.30 | CO2 élevé réduit l'oxygénation |
| T_corp ↔ T_amb | +0.35 | Chaleur ambiante affecte thermorégulation |
| HR ↔ T_amb | +0.25 | Stress thermique augmente le rythme |

#### Onglet "Chat IA Médical"

**Capacités de l'agent :**
- Analyse contextuelle des données actuelles
- Détection et explication des anomalies
- Recommandations cliniques
- Réponses aux questions médicales
- Références à la base de connaissances médicale

**Exemples de questions :**
```
"Analyse l'état actuel du patient"
"Pourquoi l'alarme SpO2 s'est déclenchée ?"
"Quelle est la corrélation entre température et rythme cardiaque ?"
"Recommande des actions pour cette situation"
```

### Agent LLM - Utilisation programmatique

```python
from ai_engine.llm_agent import MedicalLLMAgent

# Initialiser l'agent
agent = MedicalLLMAgent()

# Analyser des données
patient_data = {
    "heart_rate": 125,
    "spo2": 92,
    "temperature": 38.5,
    "respiratory_rate": 24
}

response = agent.chat(
    "Le patient a une fréquence cardiaque à 125 BPM et une température de 38.5°C. Analyse la situation."
)

print(response)
```

### Détection d'anomalies ML

```python
from ai_engine.anomaly_detector import AnomalyDetector
import pandas as pd

# Charger les données
df = pd.read_csv('data/synthetic/patient_vitals.csv')

# Initialiser et entraîner le détecteur
detector = AnomalyDetector()
detector.train(df[['heart_rate', 'spo2', 'temperature', 'respiratory_rate']])

# Détecter les anomalies
anomalies = detector.detect(df)
print(f"Anomalies détectées : {anomalies.sum()}")
```

## Guide de test

### Tests de base

#### 1. Vérifier l'installation

```bash
# Test des composants Python
python -c "import langchain, groq, paho.mqtt.client, streamlit; print('OK')"

# Test Mosquitto
mosquitto_sub -h localhost -t test -C 1 &
mosquitto_pub -h localhost -t test -m "Test OK"
# Devrait afficher "Test OK"
```

#### 2. Test du flux MQTT

```bash
# Terminal 1 : Écouter tous les topics
mosquitto_sub -h localhost -t "hospital/#" -v

# Terminal 2 : Lancer le simulateur
python simulators/patient_simulator.py

# Vous devriez voir des messages comme :
# hospital/room_12/patient/vitals {"heart_rate": 72, "spo2": 98, ...}
```

#### 3. Test de l'agent IA

```bash
python ai_engine/llm_agent.py
```

**Sortie attendue :**
```
Initialisation de l'agent médical...
Agent prêt. Modèle : llama-3.1-70b-versatile

Test de conversation :
User: Explique-moi ce qu'est le SpO2
Assistant: Le SpO2 (Saturation pulsée en Oxygène)...
```

### Tests des anomalies dans Streamlit

#### Zone 1 : Hypoxie critique (Position ~5200, 30% du temps)

**Navigation :**
1. Déplacer le slider de position à **5200**
2. Fenêtre temporelle : **100**

**Observations attendues :**
- SpO2 : ~82% (ROUGE - critique)
- HR : ~115 BPM (légèrement élevé)
- Alerte "HYPOXIE DÉTECTÉE"
- CO2 ambiant élevé (~1200 ppm)

**Questions à poser au chatbot :**
```
"Que se passe-t-il avec le patient ?"
"Pourquoi l'alarme SpO2 s'est déclenchée ?"
"Est-ce que le CO2 dans la chambre a un impact ?"
"Quelles actions recommandes-tu ?"
```

**Réponse IA attendue :**
- Identification de l'hypoxie critique
- Mention du CO2 élevé comme facteur aggravant
- Recommandations : Oxygénothérapie + Ventilation de la chambre

#### Zone 2 : Hyperthermie + Tachycardie (Position ~9600, 55% du temps)

**Navigation :**
1. Position : **9600**
2. Fenêtre : **100**

**Observations attendues :**
- Température corporelle : ~39°C (ROUGE)
- HR : ~125 BPM (ROUGE - tachycardie)
- Température ambiante élevée (~24°C)

**Questions au chatbot :**
```
"Analyse l'état du patient"
"Quel est le lien entre température et rythme cardiaque ?"
"La température ambiante joue-t-elle un rôle ?"
```

**Réponse IA attendue :**
- Corrélation température/rythme (+10 BPM par degré)
- Impact de la chaleur ambiante
- Recommandations : Antipyrétique + Climatisation

#### Zone 3 : Bradycardie critique (Position ~13000, 75% du temps)

**Navigation :**
1. Position : **13000**
2. Fenêtre : **100**

**Observations attendues :**
- HR : ~42 BPM (ROUGE - critique)
- SpO2 : ~88% (anormal)
- Alertes multiples

**Questions au chatbot :**
```
"Le rythme cardiaque est très bas, c'est grave ?"
"Pourquoi le SpO2 baisse également ?"
"Quelles sont les actions urgentes ?"
```

**Réponse IA attendue :**
- Urgence vitale
- Risque d'arrêt cardiaque
- Nécessité d'intervention médicale immédiate

### Tests des corrélations

**Accéder à l'onglet "Corrélations"**

**Questions au chatbot :**
```
"Explique les corrélations entre les capteurs"
"Comment la température ambiante affecte-t-elle le patient ?"
"Quel est l'impact du CO2 sur l'oxygénation ?"
"Montre-moi les interactions patient-environnement"
```

**Vérifications visuelles :**
- Scatter plot : Points alignés en diagonale (corrélation positive)
- Heatmap : Valeurs +0.45 (HR/T_corp), -0.40 (SpO2/RR), -0.30 (SpO2/CO2)

## Dépannage

### Problèmes courants

#### Erreur "GROQ_API_KEY not found"

**Solution :**
```bash
# Vérifier le fichier .env
cat .env | grep GROQ_API_KEY

# Vérifier la variable d'environnement
echo $GROQ_API_KEY

# Recharger l'environnement
source venv/bin/activate
```

#### Erreur connexion MQTT

**Solution 1 : Vérifier Mosquitto**
```bash
sudo systemctl status mosquitto
# Ou
mosquitto -v
```

**Solution 2 : Utiliser un broker cloud**
```env
# Dans .env
MQTT_BROKER=test.mosquitto.org
MQTT_PORT=1883
```

#### Erreur "No data files found"

**Solution :**
```bash
# Vérifier l'existence des fichiers
ls -la data/synthetic/

# Régénérer les données
python simulators/data_generator.py
```

#### Streamlit ne démarre pas

**Solution :**
```bash
# Vérifier l'installation
pip show streamlit

# Réinstaller si nécessaire
pip install --upgrade streamlit

# Vérifier le port
lsof -i :8501  # Vérifier si le port est occupé
```

#### Agent IA ne répond pas

**Solution :**
```bash
# Tester directement l'API Groq
curl -X POST "https://api.groq.com/openai/v1/chat/completions" \
  -H "Authorization: Bearer $GROQ_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"llama-3.1-70b-versatile","messages":[{"role":"user","content":"Test"}]}'

# Vérifier les limites de taux
# Attendre 1 minute si limite atteinte
```

### Nettoyage et réinitialisation

```bash
# Supprimer les fichiers cache Python
find . -type d -name "__pycache__" -exec rm -r {} +
find . -type f -name "*.pyc" -delete

# Régénérer les données
rm data/synthetic/*.csv data/synthetic/*.json
python simulators/data_generator.py

# Réinstaller les dépendances
pip install --force-reinstall -r requirements.txt
```

## Documentation technique

### Structure des topics MQTT

```
hospital/
├── room_12/
│   ├── patient/
│   │   └── vitals              # Constantes vitales
│   ├── environment/
│   │   └── sensors             # Capteurs environnementaux
│   ├── equipment/
│   │   └── status              # État équipements
│   └── alerts                  # Alertes système
```

### Format des messages MQTT

**Topic : hospital/room_12/patient/vitals**
```json
{
  "timestamp": "2026-01-11T14:30:00Z",
  "patient_id": "P12345",
  "heart_rate": 72,
  "spo2": 98,
  "temperature": 36.8,
  "respiratory_rate": 16,
  "blood_pressure_sys": 120,
  "blood_pressure_dia": 80
}
```

**Topic : hospital/room_12/environment/sensors**
```json
{
  "timestamp": "2026-01-11T14:30:00Z",
  "room_id": "12",
  "temperature": 22.0,
  "humidity": 45,
  "co2": 650,
  "light_level": 300,
  "noise_level": 45,
  "motion_detected": true
}
```

### API de l'agent LLM

**Méthodes disponibles :**

```python
class MedicalLLMAgent:
    def __init__(self, model="llama-3.1-70b-versatile")
    def chat(self, message: str) -> str
    def analyze_vitals(self, vitals_data: dict) -> dict
    def detect_anomalies(self, data: pd.DataFrame) -> list
    def get_recommendations(self, context: dict) -> list
```

## Objectifs académiques démontrés

Ce projet répond aux exigences suivantes :

1. **Architecture IoT distribuée** avec communication MQTT standard
2. **Multiples objets IoT corrélés** (7+ capteurs distincts)
3. **Analyse multi-capteurs** combinant données patient et environnement
4. **Intelligence Artificielle avancée** : LLM conversationnel + ML prédictif
5. **Visualisation temps réel** avec dashboard interactif
6. **Corrélations démontrables** entre capteurs patient et environnement
7. **Détection d'anomalies** avec explications contextuelles

## Ressources et références

- **Groq API** : https://console.groq.com/docs
- **LangChain** : https://python.langchain.com/docs
- **MQTT Protocol** : https://mqtt.org/
- **Streamlit** : https://docs.streamlit.io/
- **Node-RED** : https://nodered.org/docs/
- **InfluxDB** : https://docs.influxdata.com/

## Licence

Anas BENCHARKI - Projet académique_MsTI_UPPA

---

**Dernière mise à jour** : Janvier 2026  
**Contact** : anasbencherki@gamil.com