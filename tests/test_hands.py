import numpy as np

from hands import compute_fingers_up

# Squelette minimal : on ne renseigne que les indices lus par compute_fingers_up.
# y croit vers le bas, donc "pointe plus haut que l'articulation" = y plus petit.


def build_hand(long_fingers_up, thumb_up):
    points = np.zeros((21, 2), dtype=np.float32)
    points[17] = (100, 300)  # base de l'auriculaire, reference horizontale du pouce

    points[3] = (140, 260)  # articulation du pouce
    points[4] = (180, 250) if thumb_up else (120, 250)  # pointe du pouce

    for i, (tip, pip) in enumerate(zip((8, 12, 16, 20), (6, 10, 14, 18))):
        points[pip] = (150 + i * 30, 250)
        points[tip] = (150 + i * 30, 200 if long_fingers_up[i] else 290)

    return points


def test_index_seul():
    fingers = compute_fingers_up(build_hand([True, False, False, False], thumb_up=False))
    assert fingers == (False, True, False, False, False)


def test_index_et_majeur():
    fingers = compute_fingers_up(build_hand([True, True, False, False], thumb_up=False))
    assert fingers == (False, True, True, False, False)


def test_main_ouverte():
    fingers = compute_fingers_up(build_hand([True, True, True, True], thumb_up=True))
    assert fingers == (True, True, True, True, True)


def test_poing_ferme():
    fingers = compute_fingers_up(build_hand([False, False, False, False], thumb_up=False))
    assert fingers == (False, False, False, False, False)
