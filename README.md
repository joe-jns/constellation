# Constellation

Leve des doigts devant la webcam : chaque bout de doigt devient un sommet lumineux, et les
sommets sont relies par leur enveloppe convexe. 2 doigts = une ligne, 3 = un triangle,
4 (deux mains) = un quadrilatere, etc.

L'interieur de la forme applique un effet parmi une quinzaine (negatif, vision nocturne,
thermique, gris, sepia, verre depoli, flou, pixelise, contours, seuil, pointille, toile
d'araignee, teintes). **A chaque fois que la forme se casse puis se reforme, on passe a
l'effet suivant.** Le nom de la forme et de l'effet s'affiche en haut.

## Installation

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Le modele de suivi de main (`models/hand_landmarker.task`) est fourni dans le depot.

## Lancer

```
.venv\Scripts\python.exe constellation.py
```

`s` sauvegarde une image dans `output/`, `q` ou Echap quitte.

## Choix de la webcam

`camera.py` prend automatiquement la premiere camera disponible. Certaines cameras
virtuelles ne marchent qu'avec le backend MSMF (DSHOW renvoie une image noire) : le module
essaie MSMF puis DSHOW et garde celui qui delivre une vraie image.

Forcer une camera : `set AIR_DRAW_CAM=0` (index) avant de lancer.

## Structure

- `constellation.py` — boucle webcam, formes, cycle d'effets
- `hands.py` — suivi des mains (MediaPipe HandLandmarker)
- `effects.py` — la galerie d'effets appliques dans la forme
- `camera.py` — selection et ouverture de la webcam
- `glow.py` — halo lumineux des aretes

## Tests

```
.venv\Scripts\python.exe -m pytest
```

## Prerequis

Python 3.10+ recommande (teste sur 3.14). MediaPipe 0.10.35 utilise l'API Tasks
(`HandLandmarker`), d'ou le fichier modele fourni.
