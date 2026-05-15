#!/usr/bin/env python
"""
generate_patients.py
====================
Générateur de dossiers patients synthétiques — DiagnoAssist Togo
Projet de Fin de Licence — IA & Big Data — École Polytechnique de Lomé

Génère 100 000 dossiers patients togolais simulés avec corrélations
épidémiologiques réalistes (saisonnalité, régions, tranches d'âge).

Sortie : data/processed/patients_simules.parquet
         data/processed/patients_simules.csv  (optionnel)

Usage :
    python data/generators/generate_patients.py
    python data/generators/generate_patients.py --n 50000 --seed 42 --csv
"""

import argparse
import os
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIGURATION GLOBALE
# ---------------------------------------------------------------------------

OUTPUT_DIR = "data/processed"
OUTPUT_PARQUET = os.path.join(OUTPUT_DIR, "patients_simules.parquet")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "patients_simules.csv")

N_PATIENTS_DEFAULT = 100_000
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# RÉFÉRENTIELS TOGOLAIS
# ---------------------------------------------------------------------------

REGIONS = ["Maritime", "Plateaux", "Centrale", "Kara", "Savanes"]

VILLES_PAR_REGION = {
    "Maritime":  ["Lomé", "Aneho", "Tsévié", "Vogan", "Tabligbo"],
    "Plateaux":  ["Atakpamé", "Kpalimé", "Badou", "Amlamé", "Notsé"],
    "Centrale":  ["Sokodé", "Sotouboua", "Tchamba", "Fazao"],
    "Kara":      ["Kara", "Niamtougou", "Kandé", "Bassar", "Pagouda"],
    "Savanes":   ["Dapaong", "Mango", "Mandouri", "Naki-Est"],
}

# Pondération démographique réelle des régions togolaises (2023)
REGION_WEIGHTS = {
    "Maritime": 0.40,
    "Plateaux": 0.25,
    "Centrale": 0.10,
    "Kara":     0.15,
    "Savanes":  0.10,
}

# 8 classes de pathologies ciblées (ICD-10 simplifié Togo)
PATHOLOGIES = [
    "paludisme",
    "diarrhee",
    "typhoide",
    "infection_respiratoire",
    "malnutrition",
    "dermatose",
    "traumatisme",
    "autre",
]

# Fréquence de base annuelle de chaque pathologie (doit sommer à 1)
PATHOLOGIE_BASE_FREQ = {
    "paludisme":             0.32,
    "diarrhee":              0.18,
    "typhoide":              0.10,
    "infection_respiratoire":0.16,
    "malnutrition":          0.08,
    "dermatose":             0.06,
    "traumatisme":           0.05,
    "autre":                 0.05,
}

# Coefficient de saisonnalité par mois [1..12] pour le paludisme
# Pic en saison des pluies : mai-septembre (Maritime/Plateaux), juin-oct (Nord)
SAISONNALITE_PALUDISME = {
    1: 0.5, 2: 0.5, 3: 0.7, 4: 0.9,
    5: 1.4, 6: 1.6, 7: 1.8, 8: 1.8,
    9: 1.5, 10: 1.2, 11: 0.8, 12: 0.6,
}

# Niveaux d'urgence et leur logique
URGENCES = ["faible", "moderee", "haute", "critique"]

# ---------------------------------------------------------------------------
# TEMPLATES SYMPTÔMES
# ---------------------------------------------------------------------------

SYMPTOMES_PAR_PATHOLOGIE = {
    "paludisme": [
        "fièvre depuis {d} jours, frissons, céphalées",
        "température élevée, vomissements, douleurs musculaires depuis {d} jours",
        "fièvre persistante {d} jours, enfant refuse de manger, tremblements",
        "fièvre, sueurs nocturnes, fatigue intense, maux de tête depuis {d} jours",
        "accès palustre probable : fièvre {d} jours, splénomégalie suspectée",
    ],
    "diarrhee": [
        "diarrhée depuis {d} jours, selles liquides, déshydratation modérée",
        "gastro-entérite : vomissements et diarrhée depuis {d} jours",
        "diarrhée aqueuse fréquente, crampes abdominales, {d} jours d'évolution",
        "enfant diarrhéique {d} jours, yeux enfoncés, pleure sans larmes",
        "diarrhée avec traces de sang depuis {d} jours, fièvre légère",
    ],
    "typhoide": [
        "fièvre en plateau depuis {d} jours, constipation, rose spots",
        "fièvre persistante {d} jours, céphalées, splénomégalie, pouls lent",
        "typhoïde suspectée : fièvre {d} jours, troubles digestifs, prostration",
        "fièvre {d} jours non soulagée par antipaludéens, douleurs abdominales",
    ],
    "infection_respiratoire": [
        "toux sèche depuis {d} jours, rhinorrhée, fièvre modérée",
        "dyspnée, toux productive, fièvre {d} jours, douleur thoracique",
        "enfant : toux {d} jours, stridor, tirage sous-costal",
        "pneumonie probable : fièvre, toux, saturation à {spo2}%",
        "rhinopharyngite fébrile {d} jours, congestion nasale, maux de gorge",
    ],
    "malnutrition": [
        "enfant avec rapport poids/taille < -2 DS, œdèmes aux membres inférieurs",
        "malnutrition aiguë sévère suspectée : PB {pb} cm, apathie",
        "perte de poids rapide {d} semaines, cheveux décolorés, peau sèche",
        "enfant marasme : amaigrissement, irritabilité, refus alimentaire",
        "kwashiorkor probable : œdèmes, cheveux roux, peau desquamante",
    ],
    "dermatose": [
        "lésions cutanées prurigineuses depuis {d} jours, papules érythémateuses",
        "éruption vésiculeuse {d} jours, possible varicelle ou zona",
        "plaie surinfectée {d} jours, pus, rougeur, chaleur locale",
        "gale suspectée : prurit nocturne, lésions interdigitales, {d} jours",
        "tinea capitis : plaques alopéciques squameuses du cuir chevelu",
    ],
    "traumatisme": [
        "traumatisme crânien léger suite à chute, pas de perte de connaissance",
        "fracture suspectée membre inférieur, douleur, impotence fonctionnelle",
        "plaie traumatique {d} cm au niveau du {membre}, saignement contrôlé",
        "brûlure {degre} degré {d} cm², zone {zone}",
        "entorse de la cheville droite suite à accident, tuméfaction",
    ],
    "autre": [
        "céphalées intenses depuis {d} jours sans autre signe associé",
        "douleurs abdominales diffuses, bilan en cours",
        "asthénie profonde, anémie probable, pâleur conjonctivale",
        "hypertension artérielle découverte fortuite, TA {ta} mmHg",
        "diabète probable : polyurie, polydipsie, amaigrissement {d} semaines",
    ],
}

MEMBRES = ["avant-bras gauche", "avant-bras droit", "jambe gauche", "jambe droite", "front", "cuisse"]
ZONES_BRULURE = ["avant-bras", "thorax", "dos", "cuisse", "main"]

# ---------------------------------------------------------------------------
# FONCTIONS DE GÉNÉRATION
# ---------------------------------------------------------------------------

def get_saison(mois: int, region: str) -> str:
    """Retourne la saison selon le mois et la région togolaise."""
    if region in ("Maritime", "Plateaux"):
        # Deux saisons des pluies
        if mois in (4, 5, 6, 7):
            return "grande_saison_pluies"
        elif mois in (10, 11):
            return "petite_saison_pluies"
        elif mois in (12, 1, 2, 3):
            return "grande_saison_seche"
        else:
            return "petite_saison_seche"
    else:
        # Nord (Centrale, Kara, Savanes) : une saison des pluies
        if mois in (5, 6, 7, 8, 9, 10):
            return "saison_pluies"
        else:
            return "saison_seche"


def choisir_pathologie(mois: int, age_ans: int) -> str:
    """
    Tire la pathologie en appliquant les biais saisonniers et démographiques.
    - Paludisme amplifié en saison des pluies
    - Malnutrition plus fréquente chez < 5 ans
    - Traumatismes plus fréquents chez 15-45 ans
    """
    poids = dict(PATHOLOGIE_BASE_FREQ)

    # Biais saisonnier paludisme
    coef_palu = SAISONNALITE_PALUDISME[mois]
    poids["paludisme"] *= coef_palu

    # Biais diarrhée : pic en saison des pluies
    if mois in (5, 6, 7, 8, 9):
        poids["diarrhee"] *= 1.3

    # Biais tyhoïde : saison sèche (eau contaminée concentrée)
    if mois in (1, 2, 3, 11, 12):
        poids["typhoide"] *= 1.4

    # Biais démographiques
    if age_ans < 5:
        poids["malnutrition"] *= 3.0
        poids["diarrhee"]     *= 1.5
        poids["paludisme"]    *= 1.4
        poids["traumatisme"]  *= 0.4
    elif 5 <= age_ans < 15:
        poids["dermatose"]    *= 1.2
        poids["traumatisme"]  *= 1.3
    elif 15 <= age_ans < 50:
        poids["traumatisme"]  *= 2.0
        poids["malnutrition"] *= 0.3
    else:  # >= 50
        poids["autre"]        *= 2.5
        poids["traumatisme"]  *= 0.8
        poids["malnutrition"] *= 0.5

    total = sum(poids.values())
    pathologies = list(poids.keys())
    probas = [poids[p] / total for p in pathologies]

    return np.random.choice(pathologies, p=probas)


def generer_signes_vitaux(pathologie: str, age_ans: int, poids_kg: float):
    """Génère des signes vitaux cohérents avec la pathologie."""
    # Température de base selon pathologie
    if pathologie in ("paludisme", "typhoide"):
        temp = round(np.random.normal(39.2, 0.7), 1)
        temp = np.clip(temp, 37.5, 41.5)
    elif pathologie == "infection_respiratoire":
        temp = round(np.random.normal(38.4, 0.8), 1)
        temp = np.clip(temp, 37.0, 40.5)
    elif pathologie in ("diarrhee", "malnutrition"):
        temp = round(np.random.normal(37.8, 0.9), 1)
        temp = np.clip(temp, 36.0, 40.0)
    else:
        temp = round(np.random.normal(37.2, 0.6), 1)
        temp = np.clip(temp, 36.0, 39.5)

    # SpO2
    if pathologie == "infection_respiratoire":
        spo2 = int(np.clip(np.random.normal(94, 3), 80, 99))
    elif pathologie == "malnutrition":
        spo2 = int(np.clip(np.random.normal(95, 2), 85, 99))
    else:
        spo2 = int(np.clip(np.random.normal(97, 1.5), 88, 100))

    # Fréquence respiratoire (normal adulte : 12-20 / enfant < 5 : 20-40)
    if age_ans < 5:
        fr_base = 28 if pathologie == "infection_respiratoire" else 24
    else:
        fr_base = 22 if pathologie == "infection_respiratoire" else 16
    freq_respi = int(np.clip(np.random.normal(fr_base, 4), 10, 60))

    # Tension artérielle
    if pathologie == "autre" and np.random.random() < 0.3:
        # Sous-groupe HTA dans "autre"
        ta_sys = int(np.clip(np.random.normal(155, 15), 130, 200))
        ta_dia = int(np.clip(np.random.normal(95, 10), 80, 130))
    elif pathologie in ("diarrhee", "paludisme") and np.random.random() < 0.2:
        # Hypotension légère (déshydratation)
        ta_sys = int(np.clip(np.random.normal(95, 10), 75, 115))
        ta_dia = int(np.clip(np.random.normal(62, 8), 45, 78))
    else:
        ta_sys = int(np.clip(np.random.normal(118, 12), 80, 160))
        ta_dia = int(np.clip(np.random.normal(76, 8), 50, 100))

    return temp, spo2, freq_respi, ta_sys, ta_dia


def determiner_urgence(pathologie: str, temp: float, spo2: int,
                        freq_respi: int, ta_sys: int, age_ans: int) -> str:
    """
    Règles cliniques simplifiées pour déterminer le niveau d'urgence.
    Priorité absolue : ne pas rater les urgences critiques.
    """
    score = 0

    # Signes généraux de gravité
    if temp >= 40.0:         score += 3
    elif temp >= 39.0:       score += 2
    elif temp >= 38.0:       score += 1

    if spo2 < 90:            score += 4
    elif spo2 < 94:          score += 2
    elif spo2 < 96:          score += 1

    if freq_respi > 30:      score += 2
    elif freq_respi > 22:    score += 1

    if ta_sys < 80:          score += 4   # Choc
    elif ta_sys < 90:        score += 2

    # Âge pédiatrique = vulnérabilité accrue
    if age_ans < 2:          score += 2
    elif age_ans < 5:        score += 1

    # Pathologies à risque élevé
    if pathologie == "paludisme" and temp >= 39.5:
        score += 2  # Paludisme grave potentiel
    if pathologie == "malnutrition":
        score += 2
    if pathologie == "traumatisme":
        score += 1

    # Mapping score → urgence
    if score >= 7:   return "critique"
    elif score >= 4: return "haute"
    elif score >= 2: return "moderee"
    else:            return "faible"


def generer_symptomes_texte(pathologie: str, duree_j: int,
                             spo2: int, age_ans: int, poids_kg: float) -> str:
    """Génère une description textuelle clinique du patient."""
    templates = SYMPTOMES_PAR_PATHOLOGIE[pathologie]
    tpl = random.choice(templates)

    # Périmètre brachial pour malnutrition (normal > 12.5 cm)
    pb = int(np.clip(np.random.normal(10.5, 1.5), 7, 14))

    texte = tpl.format(
        d=duree_j,
        spo2=spo2,
        pb=pb,
        membre=random.choice(MEMBRES),
        degre=random.choice(["1er", "2ème"]),
        zone=random.choice(ZONES_BRULURE),
        ta=f"{int(np.random.normal(155,10))}/{int(np.random.normal(95,8))}",
    )
    return texte


def generer_antecedents(age_ans: int, pathologie: str) -> str:
    """Génère des antécédents médicaux plausibles."""
    antecedents = []

    if age_ans >= 40 and np.random.random() < 0.25:
        antecedents.append("HTA")
    if age_ans >= 50 and np.random.random() < 0.15:
        antecedents.append("diabète type 2")
    if np.random.random() < 0.08:
        antecedents.append("drépanocytose trait")
    if np.random.random() < 0.05:
        antecedents.append("VIH sous ARV")
    if pathologie == "paludisme" and np.random.random() < 0.40:
        antecedents.append("épisodes palustres répétés")
    if pathologie == "malnutrition" and np.random.random() < 0.30:
        antecedents.append("hospitalisation nutritionnelle antérieure")

    return ", ".join(antecedents) if antecedents else "aucun"


def generer_patient_id(ville: str, annee: int, num: int) -> str:
    """Génère un identifiant patient au format USP-VILLE-ANNEE-NUM."""
    ville_code = ville.upper().replace(" ", "")[:8]
    return f"USP-{ville_code}-{annee}-{num:05d}"


# ---------------------------------------------------------------------------
# FONCTION PRINCIPALE
# ---------------------------------------------------------------------------

def main(n_patients: int = N_PATIENTS_DEFAULT,
         seed: int = RANDOM_SEED,
         export_csv: bool = False) -> pd.DataFrame:
    """
    Génère n_patients dossiers patients synthétiques togolais.

    Returns
    -------
    pd.DataFrame
        DataFrame complet des patients générés.
    """
    np.random.seed(seed)
    random.seed(seed)

    print("=" * 70)
    print("  DiagnoAssist Togo — Générateur de patients synthétiques")
    print("=" * 70)
    print(f"  Nombre de patients cible  : {n_patients:,}")
    print(f"  Graine aléatoire          : {seed}")
    print(f"  Répertoire de sortie      : {OUTPUT_DIR}")
    print("=" * 70)

    # ------------------------------------------------------------------
    # LISTES POUR CONSTRUCTION DU DATAFRAME
    # ------------------------------------------------------------------
    records = []
    annees = [2020, 2021, 2022, 2023, 2024]

    print("\n⏳ Génération en cours...\n")

    for i in range(n_patients):
        # --- Identification ---
        annee   = random.choice(annees)
        mois    = random.randint(1, 12)
        jour    = random.randint(1, 28)
        region  = np.random.choice(
            REGIONS,
            p=[REGION_WEIGHTS[r] for r in REGIONS]
        )
        ville   = random.choice(VILLES_PAR_REGION[region])
        saison  = get_saison(mois, region)

        patient_id = generer_patient_id(ville, annee, i + 1)

        # --- Démographie ---
        # Distribution d'âge togolaise : population jeune
        # 0-4 : 18%, 5-14 : 27%, 15-49 : 44%, 50+ : 11%
        tranche = np.random.choice(
            ["0-4", "5-14", "15-49", "50+"],
            p=[0.18, 0.27, 0.44, 0.11]
        )
        if tranche == "0-4":
            age_ans = random.randint(0, 4)
        elif tranche == "5-14":
            age_ans = random.randint(5, 14)
        elif tranche == "15-49":
            age_ans = random.randint(15, 49)
        else:
            age_ans = random.randint(50, 85)

        sexe = random.choice(["M", "F"])

        # --- Anthropométrie ---
        # Poids selon âge (courbes OMS simplifiées)
        if age_ans < 1:
            poids_kg = round(np.clip(np.random.normal(7.0, 1.2), 2.5, 12.0), 1)
            taille_cm = int(np.clip(np.random.normal(68, 8), 45, 80))
        elif age_ans < 5:
            poids_kg = round(np.clip(np.random.normal(14.0, 2.5), 8.0, 22.0), 1)
            taille_cm = int(np.clip(np.random.normal(95, 12), 65, 115))
        elif age_ans < 15:
            poids_kg = round(np.clip(np.random.normal(30.0, 8.0), 15.0, 55.0), 1)
            taille_cm = int(np.clip(np.random.normal(135, 18), 100, 165))
        elif age_ans < 50:
            poids_kg = round(np.clip(np.random.normal(63.0, 12.0), 38.0, 110.0), 1)
            taille_cm = int(np.clip(np.random.normal(165, 9), 145, 195))
        else:
            poids_kg = round(np.clip(np.random.normal(60.0, 11.0), 38.0, 100.0), 1)
            taille_cm = int(np.clip(np.random.normal(163, 9), 145, 185))

        imc = round(poids_kg / ((taille_cm / 100) ** 2), 1) if taille_cm > 0 else None

        # --- Pathologie et durée ---
        pathologie   = choisir_pathologie(mois, age_ans)
        duree_jours  = int(np.clip(np.random.exponential(3.5), 1, 21))

        # --- Signes vitaux ---
        temp, spo2, freq_respi, ta_sys, ta_dia = generer_signes_vitaux(
            pathologie, age_ans, poids_kg
        )

        # --- Urgence ---
        urgence = determiner_urgence(
            pathologie, temp, spo2, freq_respi, ta_sys, age_ans
        )

        # --- Texte clinique ---
        symptomes_texte = generer_symptomes_texte(
            pathologie, duree_jours, spo2, age_ans, poids_kg
        )

        # --- Antécédents ---
        antecedents = generer_antecedents(age_ans, pathologie)

        # --- Orientation ---
        if urgence == "critique":
            orientation = "Urgences CHR/CHU"
        elif urgence == "haute":
            orientation = "Hôpital de district"
        elif urgence == "moderee":
            orientation = "USP avec référence possible"
        else:
            orientation = "USP — traitement ambulatoire"

        # --- Date de consultation ---
        try:
            date_consultation = datetime(annee, mois, jour).strftime("%Y-%m-%d")
        except ValueError:
            date_consultation = datetime(annee, mois, 1).strftime("%Y-%m-%d")

        records.append({
            "patient_id":        patient_id,
            "date_consultation": date_consultation,
            "annee":             annee,
            "mois":              mois,
            "region":            region,
            "ville":             ville,
            "saison":            saison,
            "sexe":              sexe,
            "age_ans":           age_ans,
            "tranche_age":       tranche,
            "poids_kg":          poids_kg,
            "taille_cm":         taille_cm,
            "imc":               imc,
            "temperature_C":     float(temp),
            "spo2_pct":          spo2,
            "freq_respi_min":    freq_respi,
            "ta_sys_mmHg":       ta_sys,
            "ta_dia_mmHg":       ta_dia,
            "duree_symptomes_j": duree_jours,
            "symptomes_texte":   symptomes_texte,
            "antecedents":       antecedents,
            "diagnostic_reel":   pathologie,
            "urgence":           urgence,
            "orientation":       orientation,
        })

        # Barre de progression tous les 10 000 patients
        if (i + 1) % 10_000 == 0:
            pct = (i + 1) / n_patients * 100
            bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
            print(f"  [{bar}] {pct:5.1f}%  — {i+1:>7,} / {n_patients:,} patients")

    # ------------------------------------------------------------------
    # CONSTRUCTION DU DATAFRAME
    # ------------------------------------------------------------------
    print(f"\n  [{('█' * 20)}] 100.0%  — {n_patients:,} / {n_patients:,} patients")
    print("\n⚙️  Construction du DataFrame...")
    df_patients = pd.DataFrame(records)

    # Optimisation des types mémoire
    df_patients["sexe"]           = df_patients["sexe"].astype("category")
    df_patients["region"]         = df_patients["region"].astype("category")
    df_patients["saison"]         = df_patients["saison"].astype("category")
    df_patients["tranche_age"]    = df_patients["tranche_age"].astype("category")
    df_patients["diagnostic_reel"]= df_patients["diagnostic_reel"].astype("category")
    df_patients["urgence"]        = df_patients["urgence"].astype("category")

    # ------------------------------------------------------------------
    # EXPORT PARQUET
    # ------------------------------------------------------------------
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"💾 Sauvegarde Parquet → {OUTPUT_PARQUET}")
    df_patients.to_parquet(OUTPUT_PARQUET, index=False, engine="pyarrow")

    if export_csv:
        print(f"💾 Sauvegarde CSV     → {OUTPUT_CSV}")
        df_patients.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # RAPPORT DE GÉNÉRATION
    # ------------------------------------------------------------------
    print("\n" + "─" * 70)
    print("📊 RAPPORT DE GÉNÉRATION")
    print("─" * 70)
    print(f"  Lignes générées    : {len(df_patients):>10,}")
    print(f"  Colonnes           : {len(df_patients.columns):>10}")
    print(f"  Mémoire DataFrame  : {df_patients.memory_usage(deep=True).sum() / 1e6:>9.1f} Mo")
    file_size = os.path.getsize(OUTPUT_PARQUET) / 1e6
    print(f"  Taille fichier     : {file_size:>9.1f} Mo  ({OUTPUT_PARQUET})")

    print("\n  Distribution des pathologies :")
    dist = df_patients["diagnostic_reel"].value_counts()
    for pathologie, count in dist.items():
        bar = "▓" * int(count / n_patients * 40)
        print(f"    {pathologie:<25} {count:>7,}  {bar}")

    print("\n  Distribution des urgences :")
    urg_dist = df_patients["urgence"].value_counts()
    for urg, count in urg_dist.items():
        print(f"    {urg:<12} {count:>7,}  ({count/n_patients*100:.1f}%)")

    print("\n  Aperçu des colonnes (structure Parquet) :")
    for col in df_patients.columns:
        print(f"    • {col:<25} {str(df_patients[col].dtype):<12}"
              f"  ex: {str(df_patients[col].iloc[0])[:40]}")

    print("\n" + "=" * 70)
    print("✓ GÉNÉRATION TERMINÉE AVEC SUCCÈS")
    print("=" * 70)

    return df_patients


# ---------------------------------------------------------------------------
# POINT D'ENTRÉE
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Génère les dossiers patients synthétiques — DiagnoAssist Togo"
    )
    parser.add_argument(
        "--n", type=int, default=N_PATIENTS_DEFAULT,
        help=f"Nombre de patients à générer (défaut : {N_PATIENTS_DEFAULT:,})"
    )
    parser.add_argument(
        "--seed", type=int, default=RANDOM_SEED,
        help=f"Graine aléatoire (défaut : {RANDOM_SEED})"
    )
    parser.add_argument(
        "--csv", action="store_true",
        help="Exporter également en CSV en plus du Parquet"
    )
    args = parser.parse_args()

    df = main(n_patients=args.n, seed=args.seed, export_csv=args.csv)
