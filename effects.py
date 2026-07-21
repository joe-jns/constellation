"""Galerie d'effets appliques a l'interieur du polygone de la constellation.

Chaque effet a la signature effect(frame, mask, verts) et modifie `frame` sur place,
uniquement la ou `mask` (booleen) est vrai. `verts` est l'enveloppe convexe (cv2.convexHull).
"""

import cv2
import numpy as np


def region_mask(shape, verts):
    """Masque booleen du polygone plein, aux dimensions (h, w) de shape."""
    m = np.zeros(shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(m, verts, 255)
    return m.astype(bool)


def _gray3(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def negatif(frame, mask, verts):
    frame[mask] = 255 - frame[mask]


def gris(frame, mask, verts):
    frame[mask] = _gray3(frame)[mask]


def vision_nocturne(frame, mask, verts):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = np.clip(g * 1.7 + 25, 0, 255)  # on amplifie pour "voir dans le noir"
    out = np.zeros_like(frame)
    out[:, :, 0] = (g * 0.12).astype(np.uint8)
    out[:, :, 1] = g.astype(np.uint8)  # tout passe dans le vert
    out[:, :, 2] = (g * 0.12).astype(np.uint8)
    frame[mask] = out[mask]


def thermique(frame, mask, verts):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame[mask] = cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)[mask]


def sepia(frame, mask, verts):
    b, g, r = cv2.split(frame.astype(np.float32))
    tb = 0.272 * r + 0.534 * g + 0.131 * b
    tg = 0.349 * r + 0.686 * g + 0.168 * b
    tr = 0.393 * r + 0.769 * g + 0.189 * b
    sep = np.clip(cv2.merge([tb, tg, tr]), 0, 255).astype(np.uint8)
    frame[mask] = sep[mask]


def flou(frame, mask, verts):
    frame[mask] = cv2.GaussianBlur(frame, (0, 0), sigmaX=8)[mask]


def verre(frame, mask, verts):
    blurred = cv2.GaussianBlur(frame, (0, 0), sigmaX=12)
    glass = cv2.addWeighted(blurred, 0.82, np.full_like(frame, 255), 0.18, 0)
    frame[mask] = glass[mask]


def pixelise(frame, mask, verts):
    x, y, w, h = cv2.boundingRect(verts)
    if w < 4 or h < 4:
        return
    small = cv2.resize(frame[y : y + h, x : x + w], (max(1, w // 16), max(1, h // 16)))
    moz = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    sub = frame[y : y + h, x : x + w]
    sub_mask = mask[y : y + h, x : x + w]
    sub[sub_mask] = moz[sub_mask]


def contours(frame, mask, verts):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(g, 80, 160)
    out = (frame * 0.3).astype(np.uint8)
    out[edges > 0] = (90, 255, 90)
    frame[mask] = out[mask]


def seuil(frame, mask, verts):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, t = cv2.threshold(g, 110, 255, cv2.THRESH_BINARY)
    frame[mask] = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)[mask]


def pointille(frame, mask, verts):
    x, y, w, h = cv2.boundingRect(verts)
    reveal = np.zeros(frame.shape[:2], dtype=np.uint8)
    for yy in range(y, y + h, 13):
        for xx in range(x, x + w, 13):
            cv2.circle(reveal, (xx, yy), 3, 255, -1)
    out = (frame * 0.22).astype(np.uint8)  # fond assombri
    seen = reveal > 0
    out[seen] = frame[seen]  # la video n'apparait que sous les points
    frame[mask] = out[mask]


def toile_araignee(frame, mask, verts):
    out = (frame * 0.4).astype(np.uint8)
    pts = verts.reshape(-1, 2)
    center = pts.mean(axis=0)
    cx, cy = int(center[0]), int(center[1])
    thread = (210, 210, 210)
    for p in pts:
        cv2.line(out, (cx, cy), (int(p[0]), int(p[1])), thread, 1, cv2.LINE_AA)
    for s in (0.35, 0.6, 0.85):
        ring = (center + (pts - center) * s).astype(np.int32)
        cv2.polylines(out, [ring], True, thread, 1, cv2.LINE_AA)
    frame[mask] = out[mask]


def _teinte(color):
    def apply(frame, mask, verts):
        tint = (frame.astype(np.float32) * 0.45 + np.array(color, np.float32) * 0.55)
        frame[mask] = np.clip(tint, 0, 255).astype(np.uint8)[mask]

    return apply


# Nom affiche + fonction. On voit a travers pour vision nocturne, teintes, pointille, toile.
EFFECTS = [
    ("negatif", negatif),
    ("vision nocturne", vision_nocturne),
    ("thermique", thermique),
    ("gris", gris),
    ("sepia", sepia),
    ("verre depoli", verre),
    ("flou", flou),
    ("pixelise", pixelise),
    ("contours", contours),
    ("seuil", seuil),
    ("pointille", pointille),
    ("toile d'araignee", toile_araignee),
    ("teinte rouge", _teinte((40, 40, 220))),
    ("teinte bleue", _teinte((220, 130, 20))),
    ("teinte violette", _teinte((200, 40, 170))),
]
