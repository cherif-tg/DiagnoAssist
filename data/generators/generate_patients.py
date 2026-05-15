"""
Générateur de dossiers patients synthétiques pour DiagnoAssist Togo.
Génère 100K patients avec cohérence interne (diagnostic compatible avec signes vitaux).
Export en Parquet partitionné pour scalabilité.
"""

import os
import random
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import pandas as pd
import numpy as np

from config import (
    NUM_PATIENTS,
    SEED,
    PERIODE_DEBUT,
    PERIODE_FIN,
    REGIONS,
    ZONE_TYPES,
    PATHOLOGIES,
    AGE_DISTRIBUTION,
    SEXE,
    SEASONAL_MODIFIERS,
    ANTECEDENTS_POOL,
    ANTECEDENTS_WEIGHTS,
    URGENCE_LEVELS,
    OUTPUT_PARQUET_PATH,
    PARTITIONING_COLS,
    COMPRESSION,
)


class PatientGenerator:
    """Générateur modulaire de patients synthétiques."""

    def __init__(self, seed=SEED):
        random.seed(seed)
        np.random.seed(seed)
        self.seed = seed
        self.patient_counter = 0

    def _generate_patient_id(self, region: str, year: int) -> str:
        """Génère un ID patient pseudo-anonyme."""
        self.patient_counter += 1
        return f"PAT-{region[:3].upper()}-{year}-{self.patient_counter:06d}"

    def _sample_age(self) -> int:
        """Échantillonne un âge selon la distribution togolaise."""
        ranges = list(AGE_DISTRIBUTION.keys())
        weights = list(AGE_DISTRIBUTION.values())
        range_selected = random.choices(ranges, weights=weights, k=1)[0]
        return random.randint(range_selected[0], range_selected[1])

    def _sample_vital_signs(self, pathologie: str) -> Dict[str, float]:
        """
        Génère des signes vitaux réalistes selon la pathologie.
        Ajoute du bruit pour réalisme.
        """
        path_config = PATHOLOGIES[pathologie]
        vital_ranges = path_config["vital_ranges"]

        temp_min, temp_max = vital_ranges["temperature_C"]
        spo2_min, spo2_max = vital_ranges["spo2_pct"]
        resp_min, resp_max = vital_ranges["freq_resp"]

        # Distribution normale avec limites
        temp = np.clip(
            np.random.normal((temp_min + temp_max) / 2, 0.5),
            temp_min,
            temp_max,
        )
        spo2 = np.clip(
            np.random.normal((spo2_min + spo2_max) / 2, 1.0),
            spo2_min,
            spo2_max,
        )
        freq_resp = np.clip(
            np.random.normal((resp_min + resp_max) / 2, 2.0),
            resp_min,
            resp_max,
        )

        return {
            "temperature_C": round(temp, 1),
            "spo2_pct": int(spo2),
            "freq_respiratoire": int(freq_resp),
        }

    def _sample_anthropometric(self, age: int, sexe: str) -> Dict[str, float]:
        """
        Génère poids, taille, IMC réalistes selon âge et sexe togolais.
        Inclut variation pour malnutrition.
        """
        # Modèles simples (centiles médians + variance)
        if age < 5:
            poids_base = 15 + age * 2.5  # Croissance rapide enfant
            taille_base = 50 + age * 12
            poids_std = 1.5
        elif age < 18:
            poids_base = 40 + (age - 5) * 3
            taille_base = 100 + (age - 5) * 5
            poids_std = 4
        else:
            if sexe == "M":
                poids_base = 70
                taille_base = 170
            else:
                poids_base = 62
                taille_base = 160
            poids_std = 8

        poids = max(5, np.random.normal(poids_base, poids_std))
        taille = max(50, np.random.normal(taille_base, 5))
        imc = poids / ((taille / 100) ** 2)

        return {
            "poids_kg": round(poids, 1),
            "taille_cm": round(taille, 1),
            "imc": round(imc, 1),
        }

    def _sample_symptoms_text(
        self, pathologie: str, duree_jours: int) -> str:
        """Génère un texte de symptômes cohérent avec la pathologie."""
        templates = PATHOLOGIES[pathologie]["symptoms_templates"]
        template = random.choice(templates)
        return template.format(days=duree_jours)

    def _assign_urgence(self, pathologie: str) -> str:
        """Assigne un niveau d'urgence selon la pathologie."""
        distrib = PATHOLOGIES[pathologie]["urgence_distrib"]
        levels = list(distrib.keys())
        weights = list(distrib.values())
        return random.choices(levels, weights=weights, k=1)[0]

    def generate_patient(
        self,
        region: str,
        year: int,
        mois: int,) -> Dict:
        """
        Génère un dossier patient complet et cohérent.
        """
        # Démographie
        age = self._sample_age()
        sexe = random.choices(list(SEXE.keys()), weights=list(SEXE.values()))[0]
        zone = random.choices(
            list(ZONE_TYPES.keys()), weights=list(ZONE_TYPES.values())
        )[0]

        # Sélection pathologie selon saisonnalité
        patho_probs = {}
        for patho_name, patho_config in PATHOLOGIES.items():
            base_prev = patho_config["prevalence"]
            seasonal_mod = SEASONAL_MODIFIERS[patho_name].get(mois, 1.0)
            patho_probs[patho_name] = base_prev * seasonal_mod

        # Normaliser les probabilités
        total_prob = sum(patho_probs.values())
        patho_probs = {k: v / total_prob for k, v in patho_probs.items()}

        pathologie = random.choices(
            list(patho_probs.keys()), weights=list(patho_probs.values())
        )[0]

        # Signes vitaux
        vitals = self._sample_vital_signs(pathologie)

        # Anthropométrie
        anthro = self._sample_anthropometric(age, sexe)

        # Clinique
        duree_symptoms = random.randint(1, 14)
        symptoms_text = self._sample_symptoms_text(pathologie, duree_symptoms)

        # Antécédents
        antecedent = random.choices(
            ANTECEDENTS_POOL, weights=ANTECEDENTS_WEIGHTS
        )[0]

        # Urgence
        urgence = self._assign_urgence(pathologie)

        # Orientation de soin (selon urgence)
        orientation_map = {
            "basse": "USP (Unité de Soins Périphérique)",
            "moyenne": "Hôpital de district",
            "haute": "CHR (Centre Hospitalier Régional) - Urgences",
        }

        # Construire dossier patient
        patient = {
            "patient_id": self._generate_patient_id(region, year),
            "annee": year,
            "mois": mois,
            "region": region,
            "zone": zone,
            # Démographie
            "age_ans": age,
            "sexe": sexe,
            # Anthropométrie
            "poids_kg": anthro["poids_kg"],
            "taille_cm": anthro["taille_cm"],
            "imc": anthro["imc"],
            # Signes vitaux
            "temperature_C": vitals["temperature_C"],
            "spo2_pct": vitals["spo2_pct"],
            "freq_respiratoire": vitals["freq_respiratoire"],
            # Clinique
            "duree_symptomes_jours": duree_symptoms,
            "symptomes_texte": symptoms_text,
            "antecedents": antecedent,
            # Diagnostic et urgence
            "diagnostic_reel": pathologie,
            "urgence": urgence,
            "orientation": orientation_map[urgence],
            # Métadonnées
            "date_consultation": self._random_date_in_month(year, mois),
        }

        return patient

    def _random_date_in_month(self, year: int, month: int) -> str:
        """Génère une date aléatoire dans le mois."""
        day = random.randint(1, 28)  # Pour simplifier
        return f"{year}-{month:02d}-{day:02d}"

    def generate_all_patients(
        self, num_patients: int = NUM_PATIENTS
    ) -> pd.DataFrame:
        """
        Génère tous les patients selon une distribution réaliste.
        Répartition: régions + années + mois.
        """
        patients = []

        # Répartition patients par région et année
        regions_list = list(REGIONS.keys())
        regions_weights = list(REGIONS.values())
        years = list(range(PERIODE_DEBUT, PERIODE_FIN + 1))

        for i in range(num_patients):
            region = random.choices(regions_list, weights=regions_weights)[0]
            year = random.choice(years)
            mois = random.randint(1, 12)

            patient = self.generate_patient(region, year, mois)
            patients.append(patient)

            if (i + 1) % 10_000 == 0:
                print(f"  ✓ {i+1:,} patients générés...")

        df = pd.DataFrame(patients)
        return df


def main():
    """Point d'entrée principal."""
    print("=" * 70)
    print("GÉNÉRATION DE 100K DOSSIERS PATIENTS SYNTHÉTIQUES")
    print("=" * 70)

    print(f"\nConfiguration:")
    print(f"  • Nombre de patients: {NUM_PATIENTS:,}")
    print(f"  • Pathologies: {', '.join(PATHOLOGIES.keys())}")
    print(f"  • Période: {PERIODE_DEBUT}-{PERIODE_FIN}")
    print(f"  • Régions: {len(REGIONS)} ({', '.join(REGIONS.keys())})")
    print(f"  • Seed: {SEED}")

    # Générer patients
    print("\nGénération en cours...")
    generator = PatientGenerator(seed=SEED)
    df_patients = generator.generate_all_patients(NUM_PATIENTS)

    print(f"\n✓ {len(df_patients):,} patients générés avec succès!")

    # Afficher statistiques rapides
    print("\nStatistiques rapides:")
    print(f"  • Forme: {df_patients.shape}")
    print(f"  • Colonnes: {list(df_patients.columns)}")
    print(f"\n  Diagnostic (distribution):")
    for patho, count in df_patients["diagnostic_reel"].value_counts().items():
        pct = count / len(df_patients) * 100
        print(f"    - {patho}: {count:,} ({pct:.1f}%)")

    print(f"\n  Urgence (distribution):")
    for urgence, count in df_patients["urgence"].value_counts().items():
        pct = count / len(df_patients) * 100
        print(f"    - {urgence}: {count:,} ({pct:.1f}%)")

    print(f"\n  Régions (distribution):")
    for region, count in df_patients["region"].value_counts().items():
        pct = count / len(df_patients) * 100
        print(f"    - {region}: {count:,} ({pct:.1f}%)")

    # Export Parquet
    print(f"\nExport en Parquet partitionné...")
    os.makedirs(OUTPUT_PARQUET_PATH, exist_ok=True)

    # Partition par année, mois, région pour scalabilité Big Data
    df_patients.to_parquet(
        OUTPUT_PARQUET_PATH,
        engine="pyarrow",
        compression=COMPRESSION,
        partition_cols=PARTITIONING_COLS,
        index=False,
    )

    print(f"✓ Export réussi: {OUTPUT_PARQUET_PATH}")
    print(f"  • Partitionnement: {PARTITIONING_COLS}")
    print(f"  • Compression: {COMPRESSION}")

    # Afficher structure Parquet
    parquet_size_mb = sum(
        os.path.getsize(os.path.join(dirpath, filename))
        for dirpath, dirnames, filenames in os.walk(OUTPUT_PARQUET_PATH)
        for filename in filenames
    ) / (1024 * 1024)
    print(f"  • Taille disque: {parquet_size_mb:.1f} MB")

    print("\n" + "=" * 70)
    print("✓ GÉNÉRATION TERMINÉE AVEC SUCCÈS")
    print("=" * 70)

    return df_patients


if __name__ == "__main__":
    df = main()
