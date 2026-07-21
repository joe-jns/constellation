"""Couleurs oranges et halo lumineux pour les aretes de la constellation."""

import cv2

# Orange incandescent, en BGR (OpenCV).
CORE = (70, 170, 255)  # trait vif
GLYPH = (120, 210, 255)  # points plus clairs


def bloom(frame, layer):
    """Fusionne le calque des aretes dans la frame avec un halo lumineux.

    Le flou additif donne l'effet d'energie ; le calque net par-dessus garde des traits
    precis au centre du halo.
    """
    glow = cv2.GaussianBlur(layer, (0, 0), sigmaX=9)
    cv2.add(frame, glow, frame)
    cv2.add(frame, layer, frame)
    return frame
