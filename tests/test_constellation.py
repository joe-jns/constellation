import numpy as np

from constellation import gather_fingertips, hull_edges, shape_name
from hands import HandFrame


def make_hand(fingers_up, tip_coords):
    """tip_coords : dict {indice_landmark: (x, y)} pour les pointes qu'on veut placer."""
    points = np.zeros((21, 2), dtype=np.float32)
    for idx, (x, y) in tip_coords.items():
        points[idx] = (x, y)
    return HandFrame(landmarks=points, fingers_up=fingers_up)


def test_deux_doigts_donnent_deux_points():
    hand = make_hand((False, True, True, False, False), {8: (100, 100), 12: (140, 100)})
    points = gather_fingertips([hand])
    assert len(points) == 2


def test_deux_mains_quatre_doigts():
    left = make_hand((False, True, True, False, False), {8: (100, 100), 12: (140, 100)})
    right = make_hand((False, True, True, False, False), {8: (300, 100), 12: (340, 100)})
    assert len(gather_fingertips([left, right])) == 4


def test_noms_de_formes():
    assert shape_name(2) == "ligne"
    assert shape_name(3) == "triangle"
    assert shape_name(4) == "quadrilatere"
    assert shape_name(1) == ""
    assert "9" in shape_name(9)


def test_hull_deux_points_est_un_segment_ouvert():
    verts, closed = hull_edges([(0, 0), (100, 0)])
    assert closed is False
    assert len(verts) == 2


def test_hull_quatre_coins_donne_un_quadrilatere_ferme():
    corners = [(0, 0), (100, 0), (100, 100), (0, 100)]
    verts, closed = hull_edges(corners)
    assert closed is True
    assert len(verts) == 4


def test_hull_ignore_les_points_interieurs():
    # Trois coins + un point au centre : l'enveloppe ne garde que le triangle.
    verts, closed = hull_edges([(0, 0), (200, 0), (100, 200), (100, 60)])
    assert len(verts) == 3


def test_pas_assez_de_points():
    verts, closed = hull_edges([(50, 50)])
    assert verts is None


def test_apply_effect_modifie_l_interieur_pas_l_exterieur():
    from constellation import apply_effect

    frame = np.full((200, 200, 3), 90, dtype=np.uint8)
    corners = [(50, 50), (150, 50), (150, 150), (50, 150)]
    apply_effect(frame, corners, effect_index=0)  # negatif
    assert frame[100, 100].tolist() == [165, 165, 165]  # 255 - 90 au centre
    assert frame[5, 5].tolist() == [90, 90, 90]  # hors forme : intact


def test_apply_effect_ignore_une_ligne():
    from constellation import apply_effect

    frame = np.full((200, 200, 3), 90, dtype=np.uint8)
    apply_effect(frame, [(20, 100), (180, 100)], effect_index=0)  # 2 points, pas de surface
    assert frame.min() == 90 and frame.max() == 90