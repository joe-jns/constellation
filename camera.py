"""Selection et ouverture de la webcam.

Par defaut on choisit la camera "Camo" si elle est presente (sinon l'index 0). On peut
forcer un autre peripherique avec la variable d'environnement AIR_DRAW_CAM (ex: 0).

On essaie plusieurs backends : certaines cameras virtuelles (Camo) ne fonctionnent qu'en
MSMF (DSHOW renvoie une image noire a 1 fps), tandis que d'autres webcams preferent DSHOW.
On garde le premier backend qui ouvre ET renvoie une image non-noire.
"""

import os
import sys

import cv2

BACKENDS = [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW)]


def list_devices():
    """Noms des cameras DirectShow, dans l'ordre des index OpenCV. [] si indisponible."""
    try:
        from pygrabber.dshow_graph import FilterGraph

        return FilterGraph().get_input_devices()
    except Exception:
        return []


def find_index(preferred="camo"):
    """Index de la premiere camera dont le nom contient `preferred`, sinon 0."""
    for i, name in enumerate(list_devices()):
        if preferred.lower() in name.lower():
            return i
    return 0


def _try_open(index, backend, width, height):
    """Ouvre (index, backend), verifie qu'une vraie image arrive. Renvoie cap ou None."""
    capture = cv2.VideoCapture(index, backend)
    if not capture.isOpened():
        return None
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FPS, 60)  # la cam donne son max (Camo plafonne ~30, OBS 60)

    brightest = 0.0
    for _ in range(12):  # quelques frames de chauffe : une cam virtuelle demarre noire
        ok, frame = capture.read()
        if ok and frame is not None:
            brightest = max(brightest, float(frame.mean()))
            if brightest > 5:
                return capture  # image reelle : on garde ce backend
    capture.release()
    return None  # tout noir : backend inutilisable pour cette cam


def open_camera(width, height, preferred="camo"):
    """Ouvre la webcam choisie avec un backend qui delivre vraiment de l'image."""
    devices = list_devices()
    override = os.environ.get("AIR_DRAW_CAM")
    index = int(override) if override and override.isdigit() else find_index(preferred)
    name = devices[index] if index < len(devices) else f"index {index}"

    for bname, backend in BACKENDS:
        capture = _try_open(index, backend, width, height)
        if capture is not None:
            print(f"Camera : {name} [{bname}]")
            return capture

    print(f"Impossible d'obtenir une image de la camera : {name} (index {index}).", file=sys.stderr)
    if devices:
        print("Cameras detectees : " + ", ".join(f"{i}={n}" for i, n in enumerate(devices)),
              file=sys.stderr)
        print("Force-en une avec la variable AIR_DRAW_CAM (ex: set AIR_DRAW_CAM=0).",
              file=sys.stderr)
    return None
