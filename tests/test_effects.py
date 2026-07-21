import cv2
import numpy as np
import pytest

from effects import EFFECTS, region_mask


def test_galerie_a_une_dizaine_d_effets():
    assert len(EFFECTS) >= 10
    noms = [name for name, _ in EFFECTS]
    assert len(noms) == len(set(noms))  # noms uniques


def _square_verts():
    return cv2.convexHull(np.array([(60, 60), (260, 60), (260, 260), (60, 260)], np.int32))


@pytest.mark.parametrize("name,func", EFFECTS, ids=[n for n, _ in EFFECTS])
def test_effet_modifie_l_interieur_pas_l_exterieur(name, func):
    # Video texturee pour que chaque effet ait de quoi transformer.
    rng = np.arange(320 * 320 * 3, dtype=np.uint8).reshape(320, 320, 3)
    frame = rng.copy()
    verts = _square_verts()
    mask = region_mask(frame.shape, verts)

    before = frame.copy()
    func(frame, mask, verts)

    assert not np.array_equal(frame[160, 160], before[160, 160])  # centre transforme
    assert np.array_equal(frame[5, 5], before[5, 5])  # coin hors forme : intact
