"""
Configuration centralisée pour génération de dossiers patients synthétiques.
Facilement extensible pour ajouter d'autres classes/régions/paramètres.
"""

import random
from datetime import datetime

# ============================================================================
# CONFIGURATION GLOBALE
# ============================================================================

NUM_PATIENTS = 100_000  # Nombre total de dossiers à générer
SEED = 42
PERIODE_DEBUT = 2020
PERIODE_FIN = 2024

# Régions du Togo avec pondération
REGIONS = {
    "Centrale": 0.20,
    "Kara": 0.15,
    "Maritime": 0.27,
    "Plateaux": 0.18,
    "Savanes": 0.20,

}

# Type de zone
ZONE_TYPES = {
    "rural": 0.55,
    "periurbain": 0.30,
    "urbain": 0.15,
}

# ============================================================================
# CLASSES MÉDICALES (3 pour démarrer, extensible)
# ============================================================================

PATHOLOGIES = {
    "paludisme": {
        "code": "PAL",
        "prevalence": 0.35,  # 35% des patients
        "symptoms_templates": [
            "fièvre depuis {days} jours, frissons, maux de tête",
            "fièvre élevée, courbatures, malaise général",
            "accès fébrile périodique, transpiration nocturne",
            "fièvre avec vomissements et diarrhée",
            "fievre avec fatigue dans tout le corps"
        ],
        "vital_ranges": {  # Distribution des signes vitaux pour cette classe
            "temperature_C": (39.0, 41.5),  # (min, max)
            "spo2_pct": (94, 99),
            "freq_resp": (20, 30),
        },
        "urgence_distrib": {"haute": 0.40, "moyenne": 0.50, "basse": 0.10},
    },
    "dermatoses": {
        "code": "DERM",
        "prevalence": 0.30, #30% des patients 
        "symptoms_templates": [
            "lésions cutanées étendues, démangeaisons intenses",
            "plaques rouges prurigineuses depuis {days} jours",
            "éruption pustuleuse, croûtes infectées",
            "plaques suintantes, odeur désagréable",
        ],
        "vital_ranges": {
            "temperature_C": (36.5, 38.5),
            "spo2_pct": (96, 100),
            "freq_resp": (16, 24),
        },
        "urgence_distrib": {"haute": 0.05, "moyenne": 0.35, "basse": 0.60},
    },
    "diabete": {
        "code": "DIA",
        "prevalence": 0.35,
        "symptoms_templates": [
            "asthénie, soif intense, urines fréquentes depuis {days} jours",
            "fatigue chronique, amaigrissement malgré appétit",
            "vision floue, fatigue extrême",
            "blessures qui cicatrisent mal, fatigue persistante",
        ],
        "vital_ranges": {
            "temperature_C": (36.5, 37.5),
            "spo2_pct": (97, 100),
            "freq_resp": (14, 22),
        },
        "urgence_distrib": {"haute": 0.15, "moyenne": 0.50, "basse": 0.35},
    },
}

# Vérifier que la somme des prévalences = 1.0
_total_prev = sum(p["prevalence"] for p in PATHOLOGIES.values())
assert abs(_total_prev - 1.0) < 0.01, f"Prevalence sum must be 1.0, got {_total_prev}"
 
# ============================================================================
# PARAMÈTRES DÉMOGRAPHIQUES
# ============================================================================

AGE_DISTRIBUTION = {
    # (min_age, max_age): weight
    (0, 5): 0.25,     # Enfants < 5 ans (cible de santé prioritaire)
    (5, 18): 0.20,
    (18, 40): 0.30,
    (40, 60): 0.15,
    (60, 100): 0.10,
}

SEXE = {"M": 0.52, "F": 0.48}

# ============================================================================
# SAISONNALITÉ ET ÉPIDÉMIOLOGIE
# ============================================================================

# Modulation saisonnière de la prévalence des pathologies
# Saison des pluies (mai-oct) = pic paludisme au Togo
SEASONAL_MODIFIERS = {
    "paludisme": {
        1: 0.4,   # Jan faible
        2: 0.4,
        3: 0.5,
        4: 0.7,   # Avr montée
        5: 1.3,   # Mai-Oct = pics (rainy season)
        6: 1.3,
        7: 1.3,
        8: 1.2,
        9: 1.2,
        10: 1.1,
        11: 0.6,  # Nov baisse
        12: 0.4,  # Dec baisse
    },
    "dermatoses": {
        1: 1.0,
        2: 1.0,
        3: 1.1,
        4: 1.1,
        5: 1.2,  # Rainy season = conditions humides = + dermatoses
        6: 1.2,
        7: 1.3,
        8: 1.3,
        9: 1.2,
        10: 1.1,
        11: 0.9,
        12: 0.8,
    },
    "diabete": {
        # Moins saisonnier, mais stress saisonnier peut affecter
        1: 1.0,
        2: 1.0,
        3: 1.0,
        4: 1.0,
        5: 1.0,
        6: 1.0,
        7: 1.0,
        8: 1.0,
        9: 1.0,
        10: 1.0,
        11: 1.0,
        12: 1.0,
    },
}

# ============================================================================
# ANTÉCÉDENTS MÉDICAUX (à inclure dans data synthétique)
# ============================================================================

ANTECEDENTS_POOL = [
    "paludisme récurrent",
    "hypertension",
    "asthme",
    "malnutrition chronique",
    "VIH",
    "hépatite B",
    None,  # Pas d'antécédent
]

ANTECEDENTS_WEIGHTS = [0.25, 0.15, 0.10, 0.15, 0.05, 0.05, 0.25]

# ============================================================================
# NIVEAUX D'URGENCE
# ============================================================================

URGENCE_LEVELS = ["basse", "moyenne", "haute"]

# ============================================================================
# OUTPUT CONFIGURATION
# ============================================================================

OUTPUT_PARQUET_PATH = "data/processed/patients"
OUTPUT_FORMAT = "parquet"
PARTITIONING_COLS = ["annee", "mois", "region"]  # Pour scalabilité Spark

COMPRESSION = "snappy"  # Options: "snappy", "gzip", "lz4", None
