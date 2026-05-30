# Synthèse Médicale — EDA DiagnoAssist
## Aide au diagnostic différentiel : Paludisme, Diabète, Dermatoses

### 1. Données analysées
- **100 000 patients** simulés (2020-2024), 5 régions du Togo
- 21 variables : signes vitaux, symptômes texte, antécédents, données démographiques

### 2. Variables discriminantes (p<0.0001)

| Variable | Test H | Pouvoir discriminant |
|---|---|---|
| **Température (°C)** | H=71 019 | Très fort |
| **Fréquence respiratoire (/min)** | H=65 215 | Très fort |
| **SpO₂ (%)** | H=43 189 | Fort |

**Variables NON discriminantes** (p>0.05) : âge, IMC, poids, taille, durée des symptômes, sexe, zone, région, antécédents. Ces variables ne permettent pas de différencier les 3 pathologies.

### 3. Profils cliniques par diagnostic

| Indicateur | Paludisme | Diabète | Dermatoses |
|---|---|---|---|
| **Température médiane** | **40,2 °C** (IQR: ~39,5-41,5) | 37,0 °C | 37,5 °C |
| **FR médiane** | **25/min** | 17/min | 19/min |
| **SpO₂ médiane** | **96 %** | 98 % | 98 % |
| **Urgence haute** | 40 % | 15 % | 5 % |
| **Urgence basse** | 10 % | 35 % | 60 % |

→ **Triade palustre** : T°≥39,5 + FR≥22 + SpO₂<97 % identifie le paludisme avec une sensibilité élevée.

### 4. Symptômes textuels discriminants (TF-IDF)

| Pathologie | Mots-clés les plus évocateurs |
|---|---|
| **Paludisme** | fièvre, périodique, nocturne, fébrile, frissons |
| **Diabète** | fatigue, soif intense, vision floue, urines fréquentes |
| **Dermatoses** | plaques, prurigineuses, suintantes, éruption, lésions |

Chaque pathologie a son vocabulaire quasi unique — les nuages de mots ne se chevauchent presque pas.

### 5. Séparabilité des pathologies

- **PCA** : 2 composantes expliquent 67 % de la variance
  - PC1 = profil anthropométrique (taille, poids, âge)
  - PC2 = sévérité clinique (T°, FR, SpO₂)
- **Paludisme** se sépare **nettement** des deux autres sur l'axe clinique
- **Diabète et Dermatoses** sont **quasi-superposés** sur les signes vitaux → la distinction nécessite les symptômes textuels

### 6. Saisonnalité

- **Paludisme** : pic marqué en saison des pluies (juin-octobre), maximum en septembre
- **Diabète / Dermatoses** : distribution uniforme sur l'année

### 7. Clustering & Triage

- **K-Means (k=2)** sépare paludisme vs non-paludisme à **99,4 %** de concordance
- **Règles de triage simples** couvrent 87 % des cas avec 100 % de précision :
  1. T° ≥ 39,5 °C **et** FR ≥ 22 → **Paludisme**
  2. T° ≤ 38,0 °C **et** mots-clés (soif, vision, urines) → **Diabète**
  3. T° ≤ 38,5 °C **et** mots-clés (plaques, prurit, lésions) → **Dermatoses**

### 8. Recommandations médicales

1. **Pour différencier paludisme des autres** : la triade T°≥39,5 + FR≥22 + SpO₂<97 % suffit dans >99 % des cas, sans besoin d'autres variables.

2. **Pour différencier diabète vs dermatoses** : les signes vitaux seuls sont insuffisants. **Obligation d'utiliser les symptômes textuels** (soif/vision/fatigue → diabète ; plaques/prurit → dermatoses).

3. **Urgence et orientation sont redondantes** à 100 % dans ces données. La décision de triage (basse→USP, moyenne→district, haute→CHR) est linéaire. Un patient avec des signes vitaux normaux et symptômes dermatologiques peut être orienté en USP sans risque.

4. **Antécédents, âge, sexe, zone, région** n'ont pas de valeur discriminante pour ces 3 diagnostics. Ne pas les utiliser comme critères de triage.

5. **En saison des pluies (juin-octobre)** : toute fièvre ≥39,5 °C doit être considérée comme palustre jusqu'à preuve du contraire.

6. **Score de sévérité composite** (T° + SpO₂ + FR normalisés, 0-1) :
   - <0,25 → orientation USP
   - 0,25-0,50 → Hôpital de district
   - >0,50 → CHR/Urgences
