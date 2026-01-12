"""
Moteur IA Smart-Vitals
Module pour analyse intelligente des données médicales
"""

__version__ = "1.0.0"

from .llm_agent import MedicalLLMAgent
from .anomaly_detector import AnomalyDetector

__all__ = ['MedicalLLMAgent', 'AnomalyDetector']