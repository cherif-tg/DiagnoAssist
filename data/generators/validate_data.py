"""
Script de validation et contrôle de qualité des données patients générées.
Vérifie la cohérence interne, distributions, et crédibilité médicale.
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path

from config import OUTPUT_PARQUET_PATH, PATHOLOGIES


def validate_patient_data(df: pd.DataFrame) -> Dict[str, any]:
    """
    Effectue des contrôles qualité complets sur les données patients.
    Retourne un rapport de validation.
    """
    report = {
        "total_patients": len(df),
        "missing_values": {},
        "data_types_ok": True,
        "value_ranges_ok": True,
        "coherence_checks": {},
        "warnings": [],
    }

    # 1. Vérifier les valeurs manquantes
    print("\n1️⃣ Vérification valeurs manquantes...")
    missing = df.isnull().sum()
    if missing.sum() > 0:
        report["missing_values"] = missing[missing > 0].to_dict()
        report["warnings"].append(
            f"⚠️ Valeurs manquantes détectées: {report['missing_values']}"
        )
    else:
        print("  ✓ Aucune valeur manquante")

    # 2. Vérifier les plages de valeurs
    print("\n2️⃣ Vérification plages de valeurs...")
    checks = {
        "age_ans": (0, 120),
        "temperature_C": (35, 42),
        "spo2_pct": (70, 100),
        "freq_respiratoire": (10, 50),
        "poids_kg": (2, 200),
        "taille_cm": (50, 220),
        "imc": (10, 60),
        "duree_symptomes_jours": (1, 365),
    }

    for col, (min_val, max_val) in checks.items():
        if col in df.columns:
            out_of_range = (df[col] < min_val) | (df[col] > max_val)
            if out_of_range.any():
                count = out_of_range.sum()
                report["warnings"].append(
                    f"⚠️ {col}: {count} valeurs hors plage [{min_val}, {max_val}]"
                )
                report["value_ranges_ok"] = False
            else:
                print(f"  ✓ {col}: OK [{df[col].min():.1f}, {df[col].max():.1f}]")

    # 3. Cohérence âge-poids-IMC
    print("\n3️⃣ Vérification cohérence anthropométrie...")
    df["imc_calc"] = df["poids_kg"] / ((df["taille_cm"] / 100) ** 2)
    imc_diff = abs(df["imc"] - df["imc_calc"]) > 0.1
    if imc_diff.any():
        report["warnings"].append(f"⚠️ IMC: {imc_diff.sum()} incohérences calculées")
    else:
        print("  ✓ Cohérence IMC = poids/(taille²) : OK")

    # 4. Distribution diagnostics
    print("\n4️⃣ Distribution des pathologies...")
    diag_dist = df["diagnostic_reel"].value_counts(normalize=True).sort_values(
        ascending=False
    )
    for patho, pct in diag_dist.items():
        print(f"  • {patho}: {pct*100:.1f}%")

    # 5. Distribution urgence
    print("\n5️⃣ Distribution urgence...")
    urgence_dist = df["urgence"].value_counts(normalize=True).sort_values(
        ascending=False
    )
    for urgence, pct in urgence_dist.items():
        print(f"  • {urgence}: {pct*100:.1f}%")

    # 6. Cohérence pathologie-urgence
    print("\n6️⃣ Vérification cohérence pathologie-urgence...")
    for patho in PATHOLOGIES.keys():
        subset = df[df["diagnostic_reel"] == patho]
        urgence_dist_patho = (
            subset["urgence"].value_counts(normalize=True).sort_values(ascending=False)
        )
        print(f"  {patho}:")
        for urgence, pct in urgence_dist_patho.items():
            print(f"    - {urgence}: {pct*100:.1f}%")

    # 7. Distribution démographique
    print("\n7️⃣ Distribution démographique...")
    print(f"  Âge moyen: {df['age_ans'].mean():.1f} ans")
    print(f"  Sexe - M: {(df['sexe']=='M').sum()/len(df)*100:.1f}%, F: {(df['sexe']=='F').sum()/len(df)*100:.1f}%")
    print(f"  Zone - Rural: {(df['zone']=='rural').sum()/len(df)*100:.1f}%, "
          f"Périurbain: {(df['zone']=='periurbain').sum()/len(df)*100:.1f}%, "
          f"Urbain: {(df['zone']=='urbain').sum()/len(df)*100:.1f}%")

    # 8. Saisonnalité
    print("\n8️⃣ Distribution par mois (saisonnalité)...")
    mois_dist = df["mois"].value_counts(normalize=True).sort_index()
    for mois, pct in mois_dist.items():
        print(f"  Mois {mois:2d}: {pct*100:.1f}%")

    # Résumé
    print("\n" + "=" * 70)
    print("RÉSUMÉ CONTRÔLE QUALITÉ")
    print("=" * 70)
    print(f"Total patients: {report['total_patients']:,}")
    print(f"Valeurs manquantes: {'❌ OUI' if report['missing_values'] else '✓ NON'}")
    print(f"Plages ok: {'✓ OUI' if report['value_ranges_ok'] else '❌ NON'}")
    if report["warnings"]:
        print(f"\n⚠️  {len(report['warnings'])} avertissements:")
        for warning in report["warnings"]:
            print(f"  {warning}")
    else:
        print("\n✅ Aucun problème détecté!")

    return report


def main():
    """Charge et valide les données Parquet."""
    print("=" * 70)
    print("VALIDATION CONTRÔLE QUALITÉ - DOSSIERS PATIENTS")
    print("=" * 70)

    parquet_path = OUTPUT_PARQUET_PATH
    if not os.path.exists(parquet_path):
        print(f"❌ Erreur: {parquet_path} n'existe pas")
        print("   Veuillez d'abord lancer generate_patients.py")
        return

    print(f"\nChargement données depuis: {parquet_path}")
    df = pd.read_parquet(parquet_path)
    print(f"✓ {len(df):,} patients chargés")

    # Valider
    report = validate_patient_data(df)

    print("\n" + "=" * 70)
    print("✓ VALIDATION TERMINÉE")
    print("=" * 70)


if __name__ == "__main__":
    from typing import Dict

    main()
