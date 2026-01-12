"""
Agent LLM Médical avec RAG
Utilise LangChain + Groq pour analyser les données multi-capteurs
"""

import os
from datetime import datetime
from typing import Dict
import json
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain.schema import HumanMessage, SystemMessage
from langchain.memory import ConversationBufferMemory

import chromadb
from chromadb.utils import embedding_functions

load_dotenv()

# Modèle par défaut : nouveau 70B recommandé par Groq
GROQ_DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
# Alternatives possibles si tu veux changer dans .env :
# - "llama-3.1-8b-instant" (léger, rapide)
# - "qwen/qwen3-32b" (très bon aussi)


class MedicalLLMAgent:
    """
    Agent LLM spécialisé en analyse médicale temps réel
    Combine données IoT multi-capteurs + contexte patient via RAG
    """

    def __init__(self, model_name: str = GROQ_DEFAULT_MODEL):
        """
        Args:
            model_name:
                - "llama-3.3-70b-versatile" (recommandé)
                - "llama-3.1-8b-instant" (rapide)
        """
        self.api_key = os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY non trouvée dans .env")

        # Initialisation du LLM Groq
        self.llm = ChatGroq(
            api_key=self.api_key,
            model_name=model_name,
            temperature=0.1,  # faible pour précision médicale
            max_tokens=1024,
        )

        # Mémoire conversationnelle (optionnelle)
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
        )

        # Vector store pour contexte patient (RAG)
        self.collection = None
        self.setup_vector_store()

        # Prompt système spécialisé
        self.system_prompt = self._create_system_prompt()

        # Buffer des données capteurs
        self.sensor_buffer = []
        self.max_buffer_size = 50  # dernières 50 mesures

    # ---------- RAG / Vector store ----------

    def setup_vector_store(self):
        """Configure ChromaDB pour RAG avec contexte patient"""
        self.embeddings = embedding_functions.DefaultEmbeddingFunction()

        client = chromadb.Client()
        self.collection = client.get_or_create_collection(
            name="medical_knowledge",
            embedding_function=self.embeddings,
        )

        # Charger la base de connaissances si collection vide
        if self.collection.count() == 0:
            self.load_medical_knowledge()

    def load_medical_knowledge(self):
        """Charge la base de connaissances médicale dans le vector store"""
        medical_docs = [
            {
                "content": (
                    "HYPOXIE : Saturation en oxygène (SpO2) < 90% est anormale. "
                    "SpO2 85-89% : hypoxie modérée, oxygénothérapie recommandée. "
                    "SpO2 < 85% : hypoxie sévère, urgence médicale. "
                    "Causes possibles : insuffisance respiratoire, BPCO, pneumonie, embolie pulmonaire. "
                    "Corrélations : augmentation fréquence respiratoire, tachycardie compensatoire."
                ),
                "metadata": {"type": "pathologie", "urgence": "haute"},
            },
            {
                "content": (
                    "TACHYCARDIE : fréquence cardiaque > 100 BPM au repos. "
                    "Causes : fièvre, stress, douleur, arythmie, insuffisance cardiaque, hypovolémie. "
                    "Corrélations environnementales : température ambiante élevée, bruit excessif."
                ),
                "metadata": {"type": "pathologie", "urgence": "moyenne"},
            },
            {
                "content": (
                    "POST-OPÉRATOIRE CHIRURGIE CARDIAQUE : "
                    "Surveillance 48-72h, risque d'arythmie, tamponnade, AVC. "
                    "Surveillance : ECG continu, SpO2, diurèse, drainage. "
                    "Alertes : variation brutale des constantes. "
                    "Médicaments fréquents : anticoagulants, bêta-bloquants."
                ),
                "metadata": {"type": "protocole", "spécialité": "cardiologie"},
            },
            {
                "content": (
                    "CORRÉLATIONS ENVIRONNEMENT-PATIENT : "
                    "Température ambiante > 24°C → stress thermique, tachycardie. "
                    "CO2 élevé (>1000 ppm) → somnolence, céphalées, hypoxie possible. "
                    "Bruit > 60 dB → perturbation du sommeil, stress, hypertension. "
                    "Faible luminosité → trouble du rythme circadien. "
                    "Mouvements + tachycardie → agitation, douleur, delirium."
                ),
                "metadata": {"type": "corrélations", "approche": "holistique"},
            },
        ]

        for i, doc in enumerate(medical_docs):
            self.collection.add(
                documents=[doc["content"]],
                metadatas=[doc["metadata"]],
                ids=[f"doc_{i}"],
            )

        print("Base de connaissances médicale chargée dans le vector store")

    # ---------- Prompts / Contexte ----------

    def _create_system_prompt(self) -> str:
        """Crée le prompt système pour l'agent médical"""
        return (
            "Tu es un assistant médical IA expert, spécialisé dans l'analyse de données "
            "IoT multi-capteurs en temps réel.\n\n"
            "CONTEXTE:\n"
            "- Patient en soins intensifs post-opératoire de chirurgie cardiaque.\n"
            "- Données provenant de plusieurs capteurs corrélés : constantes vitales, "
            "capteurs environnementaux de la chambre, équipements médicaux.\n\n"
            "TES CAPACITÉS:\n"
            "1. Analyser les constantes vitales en temps réel.\n"
            "2. Identifier les corrélations entre données patient et environnement.\n"
            "3. Détecter les anomalies et leur gravité.\n"
            "4. Proposer des actions immédiates pour l'équipe soignante.\n"
            "5. Expliquer les phénomènes physiologiques clairement.\n\n"
            "FORMAT DE RÉPONSE:\n"
            "- Concis et actionnable.\n"
            "- Justifications scientifiques.\n"
            "- Niveau d'urgence clair.\n"
            "- Suggestions concrètes.\n\n"
            "LIMITES:\n"
            "- Tu n'es pas un médecin ; tes réponses sont des aides à la décision.\n"
            "- En cas de doute, recommander une validation par un médecin.\n"
            "- Toujours privilégier la sécurité du patient."
        )

    def add_sensor_data(self, sensor_data: Dict):
        """
        Ajoute les données capteurs au buffer pour le contexte.

        Args:
            sensor_data: Dict avec clés 'patient', 'environment', 'equipment' (optionnel)
        """
        self.sensor_buffer.append(
            {
                "timestamp": datetime.now().isoformat(),
                "data": sensor_data,
            }
        )

        if len(self.sensor_buffer) > self.max_buffer_size:
            self.sensor_buffer.pop(0)

    def get_recent_context(self, n_last: int = 10) -> str:
        """Récupère les N dernières mesures formatées pour le LLM"""
        if not self.sensor_buffer:
            return "Aucune donnée capteur disponible."

        recent = self.sensor_buffer[-n_last:]
        context = "DONNÉES CAPTEURS RÉCENTES (dernières mesures):\n\n"

        for entry in recent:
            data = entry["data"]
            context += f"{entry['timestamp']}\n"

            if "patient" in data:
                vitals = data["patient"]["vitals"]
                context += (
                    f"  PATIENT: HR={vitals['heart_rate']:.0f} BPM, "
                    f"SpO2={vitals['spo2']:.1f}%, "
                    f"Temp={vitals['body_temperature']:.1f}°C, "
                    f"RR={vitals['respiratory_rate']:.0f}/min\n"
                )

            if "environment" in data:
                sensors = data["environment"]["sensors"]
                context += (
                    f"  ENVIRONNEMENT: "
                    f"T_room={sensors['thermostat']['temperature']:.1f}°C, "
                    f"CO2={sensors['air_quality']['co2_ppm']:.0f} ppm, "
                    f"Bruit={sensors['ambient']['noise_db']:.0f} dB\n"
                )

            context += "\n"

        return context

    # ---------- Analyse avec RAG ----------

    def analyze_with_rag(self, query: str, include_sensor_data: bool = True) -> str:
        """
        Analyse avec RAG : récupère contexte médical pertinent + données capteurs

        Args:
            query: Question de l'utilisateur
            include_sensor_data: Inclure les données capteurs récentes
        """
        results = self.collection.query(query_texts=[query], n_results=2)
        docs = results.get("documents", [[]])
        medical_context = "\n\n".join(docs[0]) if docs and docs[0] else ""

        sensor_context = ""
        if include_sensor_data and self.sensor_buffer:
            sensor_context = self.get_recent_context(n_last=5)

        full_context = (
            "CONTEXTE MÉDICAL PERTINENT:\n"
            f"{medical_context}\n\n"
            f"{sensor_context}\n\n"
            f"QUESTION: {query}"
        )

        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=full_context),
        ]

        response = self.llm.invoke(messages)
        return response.content

    def analyze_alert(self, alert_data: Dict) -> str:
        """Analyse approfondie d'une alerte avec corrélations"""
        alert_type = alert_data.get("type", "unknown")
        correlated_data = alert_data.get("correlated_data", {})

        query = (
            f"ALERTE DÉTECTÉE: {alert_data.get('message')}\n"
            f"Type: {alert_type}\n"
            f"Niveau: {alert_data.get('level')}\n\n"
            f"Données corrélées:\n{json.dumps(correlated_data, indent=2, ensure_ascii=False)}\n\n"
            "Analyse:\n"
            "1. Quelle est la cause probable de cette alerte ?\n"
            "2. Y a-t-il des corrélations avec l'environnement ?\n"
            "3. Quelle action immédiate recommandes-tu pour l'infirmière ?\n"
            "4. Quel est le niveau de risque réel ?"
        )

        return self.analyze_with_rag(query, include_sensor_data=True)

    def chat(self, user_message: str) -> str:
        """Interface de chat conversationnel"""
        return self.analyze_with_rag(user_message, include_sensor_data=True)


if __name__ == "__main__":
    agent = MedicalLLMAgent(model_name=GROQ_DEFAULT_MODEL)

    fake_sensor_data = {
        "patient": {
            "vitals": {
                "heart_rate": 88,
                "spo2": 87.5,
                "body_temperature": 37.8,
                "respiratory_rate": 22,
            }
        },
        "environment": {
            "sensors": {
                "thermostat": {"temperature": 23.5, "humidity": 45},
                "air_quality": {"co2_ppm": 750},
                "ambient": {"noise_db": 52},
            }
        },
    }

    agent.add_sensor_data(fake_sensor_data)

    q = "L'alarme SpO2 s'est déclenchée. Quelle peut être la cause et que dois-je faire ?"
    print(agent.chat(q))
