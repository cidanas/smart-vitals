"""
Simulateurs IoT Smart-Vitals
Module pour générer et publier des données multi-capteurs
"""

__version__ = "1.0.0"

from .data_generator import SmartVitalsDataGenerator
from .mqtt_simulator import MultiSensorSimulator

__all__ = ['SmartVitalsDataGenerator', 'MultiSensorSimulator']