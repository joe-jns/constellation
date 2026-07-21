"""Constellation : les bouts de doigts leves deviennent des sommets, relies en polygone.

Leve des doigts (les deux mains comptent) : 2 = ligne, 3 = triangle, 4 = quadrilatere...
Les aretes sont l'enveloppe convexe des pointes, donc elles ne se croisent jamais.

s = sauvegarder une image   q / Echap = quitter
"""

import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from camera import open_camera
from effects import EFFECTS, region_mask
from hands import HandTracker
from glow import CORE, GLYPH, bloom

WINDOW = "Constellation"
CAM_WIDTH, CAM_HEIGHT = 1280, 720
OUTPUT_DIR = Path(__file__).parent / "output"

SHAPE_NAMES = {
    2: "ligne",
    3: "triangle",
    4: "quadrilatere",
    5: "pentagone",
    6: "hexagone",
    7: "heptagone",
    8: "octogone",
}


def gather_fingertips(hands):
    """Toutes les pointes de doigts leves, deux mains confondues."""
    points = []
    for hand in hands:
        points.extend(hand.raised_fingertips)
    return points


def shape_name(count):
    if count < 2:
        return ""
    return SHAPE_NAMES.get(count, f"{count} sommets")


def hull_edges(points):
    """Renvoie (sommets ordonnes, ferme?) a relier, ou (None, False) si < 2 points.

    Deux points -> un segment ouvert. Trois et plus -> enveloppe convexe fermee.
    """
    if len(points) < 2:
        return None, False
    pts = np.array(points, dtype=np.int32)
    if len(pts) == 2:
        return pts, False
    return cv2.convexHull(pts), True


def apply_effect(frame, points, effect_index):
    """Applique l'effet courant a l'interieur du polygone (>= 3 pointes)."""
    verts, closed = hull_edges(points)
    if not closed:
        return
    mask = region_mask(frame.shape, verts)
    _, func = EFFECTS[effect_index]
    func(frame, mask, verts)


def draw_constellation(layer, points):
    verts, closed = hull_edges(points)
    if verts is not None:
        cv2.polylines(layer, [verts.reshape(-1, 1, 2)], closed, CORE, 2, cv2.LINE_AA)

    # Un point lumineux a chaque pointe de doigt, meme celles a l'interieur du polygone.
    for x, y in points:
        cv2.circle(layer, (int(x), int(y)), 9, GLYPH, -1, cv2.LINE_AA)
        cv2.circle(layer, (int(x), int(y)), 9, CORE, 2, cv2.LINE_AA)


def save(frame):
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / f"constellation-{datetime.now().strftime('%Y%m%d-%H%M%S')}.png"
    cv2.imwrite(str(path), frame)
    return path


def main():
    capture = open_camera(CAM_WIDTH, CAM_HEIGHT)
    if capture is None:
        return 1

    try:
        tracker = HandTracker(num_hands=2)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        capture.release()
        return 1

    # A chaque fois que la forme se casse (< 3 pointes) puis se reforme, on passe a
    # l'effet suivant de la galerie. On demarre a -1 pour que la 1re forme montre l'effet 0.
    effect_index = -1
    was_closed = False

    last_time = time.perf_counter()
    fps = 0.0
    print("Constellation demarre. Leve des doigts pour relier les pointes. q = quitter.")

    while True:
        ok, frame = capture.read()
        if not ok:
            print("Flux video interrompu.", file=sys.stderr)
            break

        frame = cv2.flip(frame, 1)  # miroir
        now = time.perf_counter()
        dt = now - last_time
        last_time = now

        hands = tracker.process_all(frame, int(now * 1000))
        points = gather_fingertips(hands)

        closed = len(points) >= 3
        if closed and not was_closed:  # front montant : la forme vient de se (re)former
            effect_index = (effect_index + 1) % len(EFFECTS)
        was_closed = closed

        if closed:
            apply_effect(frame, points, effect_index)  # avant le halo des aretes

        layer = np.zeros_like(frame)
        draw_constellation(layer, points)
        bloom(frame, layer)

        name = shape_name(len(points))
        if name:
            label = name
            if closed:
                label += "  -  " + EFFECTS[effect_index][0]
            cv2.putText(
                frame, label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, GLYPH, 2, cv2.LINE_AA
            )

        fps = 0.9 * fps + 0.1 / max(dt, 1e-6)
        cv2.putText(
            frame,
            f"{fps:4.1f} fps   recommence pour changer d'effet   s: sauver   q: quitter",
            (20, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow(WINDOW, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            print(f"Sauvegarde : {save(frame).name}")

    capture.release()
    tracker.close()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
