#!/usr/bin/env python
"""Script de réparation du fichier generate_patients.py"""

with open('data/generators/generate_patients.py', 'r') as f:
    content = f.read()

# Chercher la section fin de la fonction main et nettoyer
# Garder tout jusqu'à la première occurrence de "GÉNÉRATION TERMINÉE"
idx = content.find('print("✓ GÉNÉRATION TERMINÉE WITH SUCCESS")')
if idx == -1:
    idx = content.find('print("✓ GÉNÉRATION TERMINÉE')

if idx != -1:
    # Garder jusqu'après ce print
    idx = content.find('\n', idx) + 1
    # Puis garder jusqu'au prochain print("=" * 70)
    idx2 = content.find('print("=" * 70)', idx)
    if idx2 != -1:
        idx2 = content.find('\n', idx2) + 1
    else:
        idx2 = len(content)
    
    # Reconstruire correctement
    new_end = '''    print("\\n" + "=" * 70)
    print("✓ GÉNÉRATION TERMINÉE AVEC SUCCÈS")
    print("=" * 70)

    return df_patients


if __name__ == "__main__":
    df = main()
'''
    
    # Trouver où commence "print("\n" +" 
    idx_start = content.find('# Afficher structure Parquet')
    if idx_start > 0:
        idx_start = content.rfind('\n', 0, idx_start) + 1
    
    if idx_start > 0:
        # Garder tout avant cela + nouveau fin
        fixed = content[:idx_start].rstrip() + '\n\n' + new_end
        with open('data/generators/generate_patients.py', 'w') as f:
            f.write(fixed)
        print("✓ Fichier réparé avec succès")
    else:
        print("⚠️ Impossible de trouver le point de correction")
else:
    print("⚠️ Impossible de trouver 'GÉNÉRATION TERMINÉE'")
