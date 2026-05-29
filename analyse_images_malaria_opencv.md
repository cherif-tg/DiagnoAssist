# 🔬 Analyse d'Images Médicales — Détection du Paludisme (Malaria)
> **DiagnoAssist Togo — Module Vision | Analyse OpenCV**
> *Projet de Fin de Licence — Licence IA & Big Data, École Polytechnique de Lomé*

---

## 1. Contexte et Type d'Images

Les images utilisées pour la détection du paludisme sont principalement des **frottis sanguins minces colorés au Giemsa**, observés au microscope optique (objectif ×100, huile à immersion). Chaque image contient :

- Des **globules rouges** (érythrocytes) — disques biconcaves roses/rouges
- Des **globules blancs** (leucocytes) — plus grands, noyau violet foncé
- Des **plaquettes** — très petites, dispersées
- Des **parasites** *Plasmodium* (si présents) — inclusions violacées à l'intérieur des érythrocytes

> **Raisonnement :** Comprendre le contenu visuel de l'image est la première étape obligatoire avant tout traitement. Le parasite *Plasmodium falciparum* (le plus dangereux au Togo) se présente sous forme d'anneaux fins à l'intérieur des globules rouges. Cette morphologie guide le choix de tous les traitements suivants.

---

## 2. Pipeline Général de Traitement

```
Image brute (RGB)
       │
       ▼
[1] Prétraitement     → Débruitage, correction illumination, normalisation
       │
       ▼
[2] Segmentation      → Isoler les globules rouges
       │
       ▼
[3] Extraction        → Détecter les parasites à l'intérieur
       │
       ▼
[4] Feature Engineering → Calculer des descripteurs morphologiques et colorimétriques
       │
       ▼
[5] Classification    → Infecté / Non-infecté (XGBoost ou CNN)
```

---

## 3. Étape 1 — Prétraitement de l'Image

### 3.1 Chargement et conversion des espaces colorimétriques

```python
import cv2
import numpy as np

img = cv2.imread("frottis.png")

# Conversions utiles
img_rgb  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # Affichage correct
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # Traitements morphologiques
img_hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)   # Segmentation couleur
img_lab  = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)   # Séparation luminosité / couleur
```

> **Raisonnement :** L'espace **LAB** est particulièrement adapté aux frottis Giemsa car il sépare la luminosité (L) de la chrominance (a = axe vert-rouge, b = axe bleu-jaune). Cela permet d'isoler la couleur violacée des parasites indépendamment des variations d'éclairage. L'espace **HSV** est utile pour seuiller par teinte (Hue).

### 3.2 Débruitage

```python
# Filtre gaussien (lissage doux, conserve les contours)
img_blur = cv2.GaussianBlur(img_gray, (5, 5), sigmaX=1.0)

# Filtre médian (élimine le bruit sel-et-poivre sans flouter les bords)
img_median = cv2.medianBlur(img_gray, 5)

# Débruitage non-local means (meilleure qualité, plus lent)
img_nlm = cv2.fastNlMeansDenoisingColored(img, None, h=10, hColor=10,
                                           templateWindowSize=7, searchWindowSize=21)
```

> **Raisonnement :** Les images microscopiques ont souvent un bruit de grenaille (bruit gaussien) dû au capteur CCD. Le filtre médian est préféré pour préserver les bords fins des parasites, tandis que le `fastNlMeansDenoising` donne les meilleurs résultats si le temps de calcul n'est pas critique.

### 3.3 Correction de l'illumination (CLAHE)

```python
# CLAHE = Contrast Limited Adaptive Histogram Equalization
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# Appliquer sur le canal L de l'espace LAB
img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
l, a, b = cv2.split(img_lab)
l_clahe = clahe.apply(l)
img_clahe = cv2.merge([l_clahe, a, b])
img_clahe = cv2.cvtColor(img_clahe, cv2.COLOR_LAB2BGR)
```

> **Raisonnement :** Les frottis microscopiques souffrent souvent d'une illumination non uniforme (gradient d'intensité). CLAHE améliore localement le contraste sans saturer les zones déjà lumineuses, ce qui est crucial pour distinguer les inclusions pâles dans les GR.

---

## 4. Étape 2 — Segmentation des Globules Rouges

### 4.1 Seuillage dans l'espace HSV

```python
img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# Plage HSV pour les globules rouges (rose/rouge Giemsa)
lower_red = np.array([0,   30,  80])
upper_red = np.array([20, 255, 255])

mask_rbc = cv2.inRange(img_hsv, lower_red, upper_red)

# Nettoyage morphologique
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
mask_rbc = cv2.morphologyEx(mask_rbc, cv2.MORPH_OPEN,  kernel, iterations=2)
mask_rbc = cv2.morphologyEx(mask_rbc, cv2.MORPH_CLOSE, kernel, iterations=2)
```

> **Raisonnement :** Les GR colorés au Giemsa présentent une teinte rose-rouge distinctive. En travaillant dans HSV, on seuille directement par teinte (H) indépendamment de l'intensité lumineuse. Les opérations morphologiques (OPEN = supprime petits objets, CLOSE = bouche les trous) nettoient le masque.

### 4.2 Détection de cercles par Transformée de Hough

```python
# Les GR sont approximativement circulaires
circles = cv2.HoughCircles(
    img_gray,
    cv2.HOUGH_GRADIENT,
    dp=1,
    minDist=20,        # Distance minimale entre centres (px)
    param1=50,         # Seuil détecteur de Canny interne
    param2=30,         # Seuil d'accumulation (plus bas = plus de détections)
    minRadius=10,      # Rayon min d'un GR (à calibrer selon grossissement)
    maxRadius=25       # Rayon max
)

if circles is not None:
    circles = np.uint16(np.around(circles))
    for (x, y, r) in circles[0, :]:
        cv2.circle(img_rgb, (x, y), r, (0, 255, 0), 2)
```

> **Raisonnement :** La transformée de Hough circulaire est robuste aux GR partiellement superposés. Elle extrait directement le centre et le rayon, permettant d'isoler chaque cellule individuellement pour l'analyse.

### 4.3 Séparation des GR superposés (Watershed)

```python
# Distance transform sur le masque binaire
dist_transform = cv2.distanceTransform(mask_rbc, cv2.DIST_L2, 5)
_, sure_fg = cv2.threshold(dist_transform, 0.6 * dist_transform.max(), 255, 0)

# Zone incertaine (frontière entre cellules)
sure_fg  = np.uint8(sure_fg)
sure_bg  = cv2.dilate(mask_rbc, kernel, iterations=3)
unknown  = cv2.subtract(sure_bg, sure_fg)

# Marqueurs pour Watershed
_, markers = cv2.connectedComponents(sure_fg)
markers = markers + 1
markers[unknown == 255] = 0
markers = cv2.watershed(img, markers)
img[markers == -1] = [255, 0, 0]  # Frontières en rouge
```

> **Raisonnement :** Les GR se superposent fréquemment dans les frottis denses. L'algorithme Watershed "inonde" l'image depuis des marqueurs (intérieur certain de chaque GR) jusqu'aux frontières, permettant de séparer les cellules collées — une étape cruciale pour compter correctement les cellules infectées.

---

## 5. Étape 3 — Détection des Parasites

### 5.1 Segmentation des inclusions violacées (parasites)

```python
# Les parasites (noyau) sont violets foncés en Giemsa
img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
_, a_channel, _ = cv2.split(img_lab)

# Canal 'a' LAB : valeurs basses = vert, hautes = rouge-violet
# Les parasites apparaissent avec un 'a' élevé
_, mask_parasite = cv2.threshold(a_channel, 140, 255, cv2.THRESH_BINARY)

# Intersection avec la zone des GR
mask_parasite_in_rbc = cv2.bitwise_and(mask_parasite, mask_rbc)
```

> **Raisonnement :** Le canal **a** de l'espace LAB est le meilleur discriminant pour les inclusions violacées des parasites *Plasmodium* sur fond rose des GR. Cette approche est plus robuste qu'un simple seuillage RGB car elle est invariante aux variations de luminosité.

### 5.2 Détection de blobs (inclusions intracellulaires)

```python
# Paramètres du détecteur de blobs
params = cv2.SimpleBlobDetector_Params()
params.filterByArea = True
params.minArea = 10      # Petits anneaux de P. falciparum
params.maxArea = 200     # Schizontes plus grands
params.filterByCircularity = True
params.minCircularity = 0.5
params.filterByConvexity = True
params.minConvexity = 0.7
params.filterByInertia = True
params.minInertiaRatio = 0.4

detector = cv2.SimpleBlobDetector_create(params)
keypoints = detector.detect(cv2.bitwise_not(mask_parasite_in_rbc))

img_blobs = cv2.drawKeypoints(img_rgb, keypoints, np.array([]),
                               (0, 0, 255), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
```

> **Raisonnement :** `SimpleBlobDetector` est idéal pour les anneaux de *P. falciparum* qui sont de petites taches sombres assez circulaires. Les paramètres de circularité et d'inertie permettent d'éliminer les artefacts non-parasitaires.

---

## 6. Étape 4 — Extraction de Features

### 6.1 Features morphologiques (par contour)

```python
contours, _ = cv2.findContours(mask_parasite_in_rbc,
                                cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
features = []

for cnt in contours:
    area       = cv2.contourArea(cnt)
    perimeter  = cv2.arcLength(cnt, True)
    
    if perimeter == 0:
        continue
    
    # Circularité : 1.0 = cercle parfait
    circularity = 4 * np.pi * area / (perimeter ** 2)
    
    # Bounding box et aspect ratio
    x, y, w, h = cv2.boundingRect(cnt)
    aspect_ratio = float(w) / h
    
    # Extent : rapport aire contour / aire bounding box
    extent = area / (w * h)
    
    # Convexité
    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0
    
    features.append({
        "area": area,
        "perimeter": perimeter,
        "circularity": circularity,
        "aspect_ratio": aspect_ratio,
        "extent": extent,
        "solidity": solidity
    })
```

### 6.2 Features colorimétriques (dans les ROI)

```python
def extract_color_features(image, contour):
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    
    # Statistiques par canal BGR
    feats = {}
    for i, channel in enumerate(["B", "G", "R"]):
        pixels = image[:, :, i][mask == 255]
        feats[f"{channel}_mean"]   = np.mean(pixels)
        feats[f"{channel}_std"]    = np.std(pixels)
        feats[f"{channel}_median"] = np.median(pixels)
    
    # Ratio R/G (discriminant : parasites plus rouges que GR sains)
    if feats["G_mean"] > 0:
        feats["R_G_ratio"] = feats["R_mean"] / feats["G_mean"]
    
    return feats
```

### 6.3 Histogramme de gradient orienté (HOG)

```python
from skimage.feature import hog

def extract_hog_features(roi_gray, cell_size=(4,4), block_size=(2,2)):
    """
    Décrit la texture locale — distingue les anneaux des granulations non-parasitaires
    """
    roi_resized = cv2.resize(roi_gray, (32, 32))
    features, _ = hog(roi_resized,
                      orientations=9,
                      pixels_per_cell=cell_size,
                      cells_per_block=block_size,
                      visualize=True)
    return features
```

> **Raisonnement :** Les descripteurs HOG capturent la structure angulaire de l'anneau parasitaire — sa forme en "chevalière" est distinctive. Combinés aux features colorimétriques, ils forment un vecteur de features robuste pour XGBoost.

---

## 7. Étape 5 — Métriques et Informations Diagnostiques

### 7.1 Parasitémie (indicateur clé)

```python
def calculer_parasitemie(nb_gr_infectes, nb_gr_total):
    """
    Parasitémie = % de GR infectés
    < 1%    : Infection légère
    1-5%    : Infection modérée
    > 5%    : Infection sévère (urgence médicale)
    """
    if nb_gr_total == 0:
        return 0
    parasitemie = (nb_gr_infectes / nb_gr_total) * 100
    
    if parasitemie < 1:
        severity = "LÉGÈRE"
    elif parasitemie < 5:
        severity = "MODÉRÉE"
    else:
        severity = "SÉVÈRE — Référer immédiatement"
    
    return {"parasitemie_pct": parasitemie, "severite": severity}
```

### 7.2 Tableau récapitulatif des informations extractibles

| Feature | Méthode OpenCV | Information Diagnostique |
|---|---|---|
| Nombre de GR total | Hough Circles + Watershed | Densité cellulaire, qualité du frottis |
| Nombre de GR infectés | Segmentation LAB + blobs | Calcul de la parasitémie |
| **Parasitémie (%)** | Ratio infectés/total | **Sévérité de l'infection** |
| Taille des parasites | `cv2.contourArea` | Stade du cycle (*anneau* vs *trophozoïte* vs *schizonte*) |
| Circularité des inclusions | Descripteurs contours | Distinction *P. falciparum* / *P. vivax* |
| Distribution intracellulaire | Position dans GR | Espèce plasmodiale |
| Couleur de l'inclusion | Canal 'a' LAB, ratio R/G | Présence de pigment malarique (hémozoïne) |
| Uniformité de la distribution | Analyse spatiale | Foyer vs infection diffuse |

---

## 8. Analyse des Stades du Parasite

```python
STADES_PLASMODIUM = {
    "anneau":       {"area_range": (5,  30),  "circularity_min": 0.65},
    "trophozoite":  {"area_range": (30, 80),  "circularity_min": 0.50},
    "schizonte":    {"area_range": (80, 200), "circularity_min": 0.40},
    "gamétocyte":   {"area_range": (50, 180), "circularity_min": 0.10},  # Falciforme
}

def identifier_stade(area, circularity):
    for stade, params in STADES_PLASMODIUM.items():
        a_min, a_max = params["area_range"]
        if (a_min <= area <= a_max and
                circularity >= params["circularity_min"]):
            return stade
    return "inconnu"
```

> **Raisonnement :** L'identification du stade est cliniquement utile : la présence de **schizontes** dans le sang périphérique est un signe de paludisme sévère. Les **gamétocytes** en forme de faucille sont pathognomoniques de *P. falciparum*.

---

## 9. Visualisation Diagnostique Complète

```python
def generer_rapport_visuel(img, cercles, contours_infectes):
    """
    Génère une image annotée pour présentation ou rapport
    """
    output = img.copy()
    
    # Dessiner tous les GR (vert)
    if cercles is not None:
        for (x, y, r) in cercles[0, :]:
            cv2.circle(output, (x, y), r, (0, 200, 0), 1)
    
    # Annoter les GR infectés (rouge)
    for cnt in contours_infectes:
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.drawContours(output, [cnt], -1, (0, 0, 255), 2)
            cv2.putText(output, "P+", (cx-10, cy-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 255), 1)
    
    return output
```

---

## 10. Checklist d'Analyse Complète

- [ ] Charger l'image et convertir en RGB, HSV, LAB
- [ ] Appliquer CLAHE pour corriger l'illumination
- [ ] Débruiter avec `medianBlur` ou `fastNlMeansDenoising`
- [ ] Segmenter les GR (seuillage HSV + morphologie + Watershed)
- [ ] Détecter les inclusions parasitaires (canal 'a' LAB + blobs)
- [ ] Calculer la parasitémie (GR infectés / GR total × 100)
- [ ] Extraire les features morphologiques et colorimétriques
- [ ] Identifier le stade parasitaire (anneau / trophozoïte / schizonte)
- [ ] Générer le rapport visuel annoté
- [ ] Alimenter le classificateur (XGBoost ou EfficientNet-Lite)

---

*Document rédigé dans le cadre du projet DiagnoAssist Togo — École Polytechnique de Lomé, 2024–2025*
