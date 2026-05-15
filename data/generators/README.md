# Générateur de Dossiers Patients Synthétiques
## DiagnoAssist Togo

Ce sous-module génère 100K dossiers patients synthétiques cohérents et réalistes pour la phase de développement/test du système.

### 📁 Fichiers

- **`config.py`** — Configuration centralisée (pathologies, régions, distributions, paramètres)
- **`generate_patients.py`** — Générateur principal (100K patients cohérents)
- **`validate_data.py`** — Contrôle qualité et validation des données

### 🚀 Utilisation rapide

```bash
# 1. Se placer dans le répertoire
cd data/generators

# 2. Générer les 100K patients (Parquet)
python generate_patients.py

# 3. Valider les données (optionnel mais recommandé)
python validate_data.py
```

### 📊 Output

Les données sont générées dans **`data/processed/patients/`** en format Parquet partitionné par:
- Année (annee)
- Mois (mois)  
- Région (region)

Cela permet une scalabilité optimale pour des analyses Big Data (PySpark).

### 🔧 Customisation

Tous les paramètres de génération sont dans `config.py`:

#### Ajouter une nouvelle pathologie

```python
# Dans PATHOLOGIES
"nouvelle_maladie": {
    "code": "NOU",
    "prevalence": 0.15,  # 15% des patients
    "symptoms_templates": [
        "symptôme 1...",
        "symptôme 2...",
    ],
    "vital_ranges": {
        "temperature_C": (36.5, 38.0),
        "spo2_pct": (96, 100),
        "freq_resp": (14, 22),
    },
    "urgence_distrib": {"haute": 0.10, "moyenne": 0.40, "basse": 0.50},
}

# Ajouter aussi la saisonnalité dans SEASONAL_MODIFIERS
```

#### Changer le nombre de patients

```python
NUM_PATIENTS = 50_000  # ou 500_000, etc.
```

#### Ajouter une région

```python
REGIONS = {
    "nouvelle_region": 0.05,  # 5% des patients
    # ... autres régions
}
```

### 📈 Caractéristiques des données

- **Cohérence interne**: signes vitaux, symptômes et diagnostic sont liés
- **Saisonnalité**: prévalence des maladies varie par mois (ex: paludisme augmente en saison des pluies)
- **Distribution démographique**: âge, sexe, poids/taille réalistes pour Togo
- **Antécédents médicaux**: inclus dans les données
- **Triages**: niveaux d'urgence et orientations de soin associés

### ✅ Validation

Le script `validate_data.py` vérifie:
- Aucune valeur manquante
- Plages de valeurs réalistes
- Cohérence anthropométrique (IMC = poids/(taille²))
- Distribution diagnostics et urgences
- Corrélations pathologie-urgence réalistes

### 🔄 Intégration aux notebooks

Une fois générées, les données peuvent être chargées facilement:

```python
import pandas as pd

# Charger tous les patients
df = pd.read_parquet("data/processed/patients/")

# Ou charger partiellement (ex: région Maritime, année 2023)
df = pd.read_parquet(
    "data/processed/patients/",
    filters=[
        ("region", "==", "Maritime"),
        ("annee", "==", 2023),
    ]
)
```

### 🎯 Prochaines étapes

Une fois les données générées et validées:
1. **Notebooks EDA** (exploratory data analysis) dans `notebooks/`
2. **Feature engineering** pour le modèle XGBoost
3. **Entraînement des modèles** (XGBoost, CNN, NLP)

### 📝 Notes

- Les données sont **synthétiques et pseudo-anonymes** (pas de données réelles)
- Reproductibilité garantie via `SEED = 42`
- Extensible modulairement pour ajouts futurs
