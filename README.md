# 🏥 DiagnoAssist Togo — Assistant Intelligent de Triage Médical Multimodal

> **Projet de Fin de Licence — Intelligence Artificielle & Big Data**
> Contexte : Amélioration de l'accès aux soins de santé en milieu rural et périurbain au Togo

---

## 📌 Table des matières

1. [Contexte et problématique](#contexte-et-problématique)
2. [Objectifs du projet](#objectifs-du-projet)
3. [Architecture technique](#architecture-technique)
4. [Composantes techniques couvertes](#composantes-techniques-couvertes)
5. [Structure du repository](#structure-du-repository)
6. [Stack technologique](#stack-technologique)
7. [Plan de réalisation (3 mois)](#plan-de-réalisation-3-mois)
8. [Données utilisées](#données-utilisées)
9. [Modèles et évaluation](#modèles-et-évaluation)
10. [Déploiement](#déploiement)
11. [Considérations éthiques](#considérations-éthiques)
12. [Résultats attendus](#résultats-attendus)
13. [Références et ressources](#références-et-ressources)

---

## 🌍 Contexte et problématique

Le système de santé togolais fait face à des défis structurels majeurs qui compromettent l'accès aux soins pour une large partie de la population :

### Chiffres clés — Togo (OMS, 2023)

| Indicateur                                 | Valeur                                                                |
| ------------------------------------------ | --------------------------------------------------------------------- |
| Couverture en zones rurales                | < 40%                                                                 |
| Ratio médecin/habitants                    | 1 pour ~10 000                                                        |
| Maladies les plus fréquentes               | Paludisme, diarrhée, infections respiratoires, typhoïde, malnutrition |
| Taux de mortalité infantile (< 5 ans)      | 67 pour 1 000 naissances vivantes                                     |
| Délai moyen avant consultation spécialisée | > 3 jours en zone rurale                                              |

### Le problème central

Les **agents de santé communautaires (ASC)** et les infirmiers des **Unités de Soins Périphériques (USP)** prennent en charge des centaines de patients par semaine sans outils d'aide à la décision. Résultat :

- **Patients mal triés** → cas graves non détectés à temps
- **Surcharge des hôpitaux de district** pour des cas bénins
- **Maladies évitables** diagnostiquées tardivement (paludisme grave, tuberculose)
- **Malnutrition infantile** détectée au stade critique

> **Solution proposée** : Un assistant IA de triage accessible sur tablette/smartphone, conçu pour les agents de santé communautaires, capables d'évaluer un patient à partir de ses symptômes (texte), de mesures vitales et de photos cliniques.

---

## 🎯 Objectifs du projet

### Objectif principal

Développer **DiagnoAssist Togo**, un système d'aide au triage médical multimodal, interprétable et adapté aux contraintes du terrain togolais (connexion limitée, utilisateurs non-spécialistes, pathologies locales prioritaires).

### Objectifs secondaires

- Classifier les pathologies fréquentes au Togo parmi 8 catégories : paludisme, diarrhée, fièvre typhoïde, infections respiratoires, malnutrition, dermatoses, traumatismes, autre
- Orienter le patient vers le bon niveau de soin (USP / hôpital de district / CHR / urgences)
- Fournir une **explication visuelle et textuelle** de chaque décision (confiance médicale critique)
- Fonctionner **partiellement hors ligne** (modèles embarqués)

---

## 🏗️ Architecture technique

```
┌──────────────────────────────────────────────────────────────────┐
│                      ENTRÉES PATIENT                             │
│                                                                  │
│  📋 Symptômes décrits     🖼️ Photos cliniques    📊 Signes vitaux│
│     (texte/voix)              (peau, yeux,          (T°, TA,    │
│     en français/Éwé            gorge, frottis)       SpO2, poids)│
└───────────┬──────────────────────┬───────────────────┬──────────┘
            │                      │                   │
            ▼                      ▼                   ▼
┌───────────────────┐  ┌───────────────────────┐  ┌───────────────┐
│   MODULE NLP      │  │  MODULE VISION        │  │  MODULE ML    │
│                   │  │                       │  │               │
│ • Extraction      │  │ • CNN ResNet-50        │  │ • XGBoost     │
│   symptômes       │  │   (classification      │  │ • Features    │
│ • Classification  │  │   images médicales)    │  │   vitaux +    │
│   texte clinique  │  │ • Grad-CAM             │  │   antécédents │
│ • Mapping         │  │   (zones suspectes)    │  │ • SHAP        │
│   pathologies     │  │ • Détection malnutr.  │  │               │
└─────────┬─────────┘  └───────────┬───────────┘  └───────┬───────┘
          │                        │                       │
          └────────────────────────┴───────────────────────┘
                                   │
                                   ▼
                    ┌──────────────────────────┐
                    │   PIPELINE BIG DATA      │
                    │   (PySpark)              │
                    │ • Dossiers patients      │
                    │ • Historique épidémio.   │
                    │ • Feature engineering    │
                    └──────────────┬───────────┘
                                   │
                                   ▼
                    ┌──────────────────────────┐
                    │    MODÈLE DE FUSION      │
                    │    (DNN Multimodal)      │
                    │                          │
                    │  Tabulaire + NLP + Vision│──► Diagnostic probable
                    │                          │    + Niveau d'urgence
                    │                          │    + Orientation soins
                    └──────────────┬───────────┘
                                   │
                                   ▼
                    ┌──────────────────────────┐
                    │       DÉPLOIEMENT        │
                    │                          │
                    │  📱 App Streamlit mobile │
                    │  🔌 API FastAPI           │
                    │  📊 Grad-CAM + SHAP      │
                    └──────────────────────────┘
```

---

## 📦 Composantes techniques couvertes

### 1. 🤖 Machine Learning classique

- **Algorithme principal** : XGBoost (classification multi-classes)
- **Features tabulaires** :
  - Température corporelle, fréquence respiratoire, saturation O2, tension artérielle
  - Âge, poids, taille, IMC (détection malnutrition)
  - Durée des symptômes, antécédents médicaux
  - Saison (corrélation avec épidémies paludisme, méningite)
- **Évaluation** : Accuracy, F1-macro, matrice de confusion, courbes ROC multi-classes
- **Explainabilité** : SHAP — quelles mesures vitales influencent le plus le diagnostic

### 2. 🧠 Deep Learning

- **Architecture CNN** : ResNet-50 pré-entraîné (ImageNet), fine-tuné sur données médicales africaines
- **Tâches de vision** :
  - Classification de lésions cutanées (dermatoses tropicales)
  - Détection de signes de déshydratation (yeux enfoncés, muqueuses)
  - Analyse de frottis sanguin (détection parasites Plasmodium — paludisme)
- **Fusion** : DNN combinant features CNN + features tabulaires + embeddings NLP
- **Framework** : PyTorch + torchvision

### 3. 👁️ Computer Vision

- **Grad-CAM** : Carte de chaleur sur l'image médicale — montre les zones que le modèle examine
- **Datasets publics utilisés** :
  - `Malaria Cell Images Dataset` (NIH/Kaggle) : 27 558 images de frottis
  - `HAM10000` : 10 015 images de lésions cutanées
  - `Skin Lesion Analysis` (ISIC Challenge) — fine-tuné pour dermatoses tropicales
- **Preprocessing** : Normalisation, augmentation (rotation, zoom, flip, ajustement luminosité)
- **OpenCV** : Segmentation, détection de contours, correction de qualité d'image terrain

### 4. 📝 NLP — Traitement du Langage Naturel

- **Langue** : Français (principal) + mots clés Éwé/Kabyè intégrés
- **Tâches** :
  - Extraction automatique des symptômes depuis description libre
  - Mapping vers ontologie médicale simplifiée (ICD-10 local)
  - Classification du niveau d'urgence depuis le texte
- **Outils** : spaCy (modèle `fr_core_news_sm`), CamemBERT (optionnel), regex médicaux
- **Corpus** : Symptômes et descriptions de cas cliniques fréquents au Togo (généré + annoté)

### 5. 🗃️ Big Data

- **Framework** : Apache PySpark
- **Volumétrie** : 100 000+ dossiers patients simulés sur 5 ans
- **Opérations** :
  - Analyse épidémiologique : fréquence des pathologies par mois, ville, tranche d'âge
  - Corrélation saison/maladie (pics de paludisme en saison des pluies)
  - Feature engineering temporel sur historique médical
- **Visualisation** : Heatmaps épidémiologiques par région togolaise

### 6. 🚀 Déploiement

- **Interface utilisateur** : Streamlit — optimisé pour agents de santé communautaires (peu techno)
- **API** : FastAPI pour intégration avec systèmes de santé existants (DHIS2)
- **Mode hors ligne** : Modèle ONNX exporté pour usage sur tablette sans connexion internet
- **Rapport automatique** : Génération PDF du compte rendu de triage pour le dossier patient

---

## 📁 Structure du repository

```
diagnoassist-togo/
│
├── 📄 README.md
├── 📄 CLAUDE.md
├── 📄 requirements.txt
├── 📄 docker-compose.yml
│
├── 📂 data/
│   ├── raw/
│   │   ├── malaria_cells/          # Dataset NIH Malaria
│   │   ├── skin_lesions/           # HAM10000 (sous-ensemble)
│   │   └── patients_simules/       # Dossiers patients synthétiques
│   ├── processed/
│   └── generators/
│       ├── generate_patients.py    # Profils patients togolais
│       ├── generate_symptomes.py   # Descriptions symptômes en français
│       └── generate_epidemio.py    # Données épidémiologiques
│
├── 📂 notebooks/
│   ├── 01_EDA_epidemiologie.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_xgboost_triage.ipynb
│   ├── 04_nlp_symptomes.ipynb
│   ├── 05_cnn_malaria.ipynb
│   ├── 06_cnn_dermatoses.ipynb
│   ├── 07_gradcam_visualisation.ipynb
│   ├── 08_fusion_multimodale.ipynb
│   └── 09_shap_explainability.ipynb
│
├── 📂 src/
│   ├── 📂 data/
│   │   ├── spark_epidemio.py       # Pipeline PySpark épidémiologie
│   │   └── preprocessor.py
│   │
│   ├── 📂 models/
│   │   ├── xgboost_triage.py
│   │   ├── cnn_classifier.py       # ResNet fine-tuning PyTorch
│   │   ├── dnn_fusion.py
│   │   └── onnx_export.py          # Export pour mode offline
│   │
│   ├── 📂 nlp/
│   │   ├── symptom_extractor.py
│   │   ├── urgency_classifier.py
│   │   └── ewe_keywords.py         # Dictionnaire Éwé/Fr médical
│   │
│   ├── 📂 vision/
│   │   ├── malaria_detector.py
│   │   ├── skin_classifier.py
│   │   ├── gradcam.py
│   │   └── image_preprocessor.py
│   │
│   └── 📂 explainability/
│       ├── shap_explainer.py
│       ├── gradcam_overlay.py
│       └── report_pdf.py
│
├── 📂 api/
│   ├── main.py
│   ├── routes/
│   │   ├── triage.py               # POST /triage
│   │   ├── image_analysis.py       # POST /analyze-image
│   │   └── epidemio.py             # GET /stats/region/{region}
│   └── Dockerfile
│
└── 📂 dashboard/
    ├── app.py                      # Interface agent de santé
    ├── pages/
    │   ├── nouveau_patient.py
    │   ├── analyse_image.py
    │   ├── historique.py
    │   └── tableau_epidemio.py
    └── Dockerfile
```

---

## 🔧 Stack technologique

| Catégorie | Outils |
|---|---|
| **Langage** | Python 3.10+ |
| **Big Data** | Apache PySpark 3.x, Pandas |
| **ML classique** | scikit-learn, XGBoost |
| **Deep Learning** | PyTorch, torchvision (ResNet-50) |
| **NLP** | spaCy (`fr_core_news_sm`), CamemBERT (optionnel) |
| **Computer Vision** | OpenCV, Pillow, torchcam (Grad-CAM) |
| **Datasets** | NIH Malaria, HAM10000, ISIC |
| **Explainabilité** | SHAP, Grad-CAM |
| **Export mobile** | ONNX Runtime |
| **API** | FastAPI, Uvicorn |
| **Dashboard** | Streamlit |
| **Génération PDF** | ReportLab ou WeasyPrint |
| **Conteneurisation** | Docker |

---

## 📅 Plan de réalisation (3 mois)

### 🗓️ Mois 1 — Données & ML de base

| Semaine | Tâches | Livrables |
|---|---|---|
| **S1** | Revue médicale (pathologies Togo), setup repo, téléchargement datasets | Repo + datasets Malaria, HAM10000 |
| **S2** | Génération dossiers patients synthétiques + pipeline PySpark épidémiologie | 100K dossiers Parquet |
| **S3** | EDA épidémiologique (PySpark) + feature engineering signes vitaux | Notebook EDA, heatmaps épidémio |
| **S4** | Modèle XGBoost triage + SHAP | F1-macro > 0.80 sur 8 classes |

### 🗓️ Mois 2 — Vision & NLP

| Semaine | Tâches | Livrables |
|---|---|---|
| **S5** | Fine-tuning ResNet-50 sur Malaria Cell Images | CNN paludisme AUC > 0.95 |
| **S6** | Fine-tuning CNN sur HAM10000 (dermatoses) + Grad-CAM | Visualisations Grad-CAM |
| **S7** | Pipeline NLP : extraction symptômes + classification urgence | Module NLP fonctionnel |
| **S8** | Dictionnaire Éwé/Fr + intégration mots-clés locaux | NLP multilingue basique |

### 🗓️ Mois 3 — Fusion, Déploiement & Soutenance

| Semaine | Tâches | Livrables |
|---|---|---|
| **S9** | DNN fusion multimodale + évaluation complète | Modèle fusion > XGBoost seul |
| **S10** | Export ONNX (mode offline) + rapport PDF automatique | App fonctionnelle hors ligne |
| **S11** | Interface Streamlit agent de santé + API FastAPI | Application déployée |
| **S12** | Mémoire final + section éthique IA médicale + soutenance | Rapport + présentation |

---

## 📊 Données utilisées

### Datasets publics (libres de droits)

| Dataset | Source | Taille | Usage |
|---|---|---|---|
| Malaria Cell Images | NIH / Kaggle | 27 558 images | CNN détection paludisme |
| HAM10000 | ISIC / Kaggle | 10 015 images | CNN dermatoses |
| Disease Symptom Dataset | Kaggle | ~5 000 lignes | Baseline NLP |

### Données synthétiques générées

```python
# Exemple dossier patient togolais simulé
{
  "patient_id": "USP-ANEHO-2024-001",
  "age_ans": 4,
  "poids_kg": 14.2,
  "temperature_C": 39.4,
  "spo2_pct": 96,
  "symptomes_texte": "fièvre depuis 3 jours, vomissements, l'enfant tremble",
  "region": "Plateaux",
  "mois": 7,          # Juillet = saison des pluies = pic paludisme
  "diagnostic_reel": "paludisme",
  "urgence": "haute"
}
```

---

## 🧪 Modèles et évaluation

### Module XGBoost (triage tabulaire)

| Métrique | Valeur cible |
|---|---|
| Accuracy (8 classes) | > 0.82 |
| F1-Score macro | > 0.80 |
| Sensibilité urgences critiques | > 0.95 |

> ⚠️ La **sensibilité sur les urgences critiques** est la métrique prioritaire : mieux vaut un faux positif qu'un cas grave manqué.

### Module CNN (Computer Vision)

| Modèle | Dataset | AUC-ROC cible |
|---|---|---|
| ResNet-50 (paludisme) | NIH Malaria | > 0.96 |
| ResNet-50 (dermatoses) | HAM10000 | > 0.90 |

### Module NLP

| Métrique | Valeur cible |
|---|---|
| F1 extraction symptômes | > 0.82 |
| Accuracy classification urgence | > 0.85 |

---

## 🚀 Déploiement

### Lancement rapide

```bash
git clone https://github.com/username/diagnoassist-togo.git
cd diagnoassist-togo

pip install -r requirements.txt

# Télécharger les datasets publics
python data/generators/download_datasets.py

# Générer les patients synthétiques
python data/generators/generate_all.py

# Entraîner tous les modèles
python src/train_all.py

# Lancer l'API
uvicorn api.main:app --reload --port 8000

# Lancer le dashboard agent de santé
streamlit run dashboard/app.py
```

### Exemple d'appel API

```bash
curl -X POST "http://localhost:8000/triage" \
  -H "Content-Type: application/json" \
  -d '{
    "age": 4,
    "poids_kg": 14.2,
    "temperature_C": 39.4,
    "spo2_pct": 96,
    "symptomes": "fièvre depuis 3 jours, vomissements, tremblements"
  }'
```

```json
{
  "diagnostic_probable": "paludisme",
  "probabilite": 0.87,
  "niveau_urgence": "HAUTE",
  "orientation": "Hôpital de district — test goutte épaisse urgent",
  "diagnostics_differentiels": [
    {"pathologie": "fièvre typhoïde", "probabilite": 0.09},
    {"pathologie": "méningite", "probabilite": 0.04}
  ],
  "facteurs_cles": ["température > 39°C", "tremblements", "mois de juillet"],
  "avertissement": "Outil d'aide à la décision — confirmation médicale obligatoire"
}
```

---

## ⚖️ Considérations éthiques

Cette section est un **atout majeur en soutenance** — elle démontre la maturité intellectuelle du candidat.

### Limites explicitement documentées

- ✅ **L'outil ne remplace pas un médecin** — aide à la décision uniquement
- ✅ **Biais de données** : les modèles CNN sont entraînés majoritairement sur données occidentales → limites documentées pour peaux foncées
- ✅ **Confidentialité** : aucune donnée réelle n'est utilisée ; aucun stockage d'images médicales en production sans consentement
- ✅ **Transparence** : chaque décision est expliquée (SHAP + Grad-CAM) — pas de boîte noire
- ✅ **Filet de sécurité** : en cas d'incertitude (probabilité < 0.60), le système recommande systématiquement une consultation médicale

### Cadre éthique de référence

- OMS — Guide sur l'IA en santé (2021)
- Déclaration de Montréal pour un développement responsable de l'IA
- RGPD (applicable aux projets futurs avec données réelles)

---

## 📈 Résultats attendus

- ✅ Triage correct dans > 82% des cas sur données de test
- ✅ Détection paludisme sur frottis : AUC > 0.96
- ✅ Application fonctionnelle sur tablette Android (réseau limité)
- ✅ Rapport Grad-CAM généré en < 3 secondes
- ✅ Mode offline fonctionnel via export ONNX

---

## 📚 Références et ressources

- OMS Togo — [Profil de pays](https://www.who.int/countries/tgo/)
- NIH Malaria Dataset — [Kaggle](https://www.kaggle.com/iarunava/cell-images-for-detecting-malaria)
- HAM10000 — [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)
- He et al. (2016) — "Deep Residual Learning for Image Recognition" (ResNet)
- Selvaraju et al. (2017) — "Grad-CAM: Visual Explanations from Deep Networks"
- Lundberg & Lee (2017) — "A Unified Approach to Interpreting Model Predictions" (SHAP)
- Ministère de la Santé du Togo — Carte sanitaire nationale 2022

. [[README_EduPath_Togo]]
.[[README_FinScore_Togo]]
---

## 👤 Auteur

**[TENGA Cherif]**
Étudiant en Licence Intelligence Artificielle & Big Data
[Ecole Polytechnique de Lomé], Lomé, Togo
Année académique 2024–2025

---

> *"Quand un outil d'IA peut permettre à un agent de santé communautaire d'identifier un paludisme grave à 2h de l'hôpital le plus proche, il sauve des vies."*
