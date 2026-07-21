"""Suivi de main via MediaPipe Tasks (HandLandmarker).

L'ancienne API mp.solutions.hands n'existe plus depuis mediapipe 0.10.35.
"""

from dataclasses import dataclass
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"

# Indices MediaPipe : pointes et articulations intermediaires
TIPS = (4, 8, 12, 16, 20)
PIPS = (3, 6, 10, 14, 18)
PINKY_MCP = 17


PALM_POINTS = (0, 5, 9, 13, 17)  # poignet + bases des quatre longs doigts


@dataclass
class HandFrame:
    landmarks: np.ndarray  # (21, 2) en pixels
    fingers_up: tuple  # 5 booleens, pouce -> auriculaire
    handedness: str = ""  # "Left" ou "Right" (tel que vu par MediaPipe)

    @property
    def index_tip(self):
        return tuple(self.landmarks[8].astype(int))

    @property
    def middle_tip(self):
        return tuple(self.landmarks[12].astype(int))

    @property
    def palm_center(self):
        return tuple(self.landmarks[list(PALM_POINTS)].mean(axis=0))

    @property
    def hand_size(self):
        """Distance poignet -> base du majeur : sert d'echelle au sceau magique."""
        return float(np.linalg.norm(self.landmarks[0] - self.landmarks[9]))

    @property
    def is_open(self):
        return sum(self.fingers_up[1:5]) >= 4

    @property
    def raised_fingertips(self):
        """Coordonnees des pointes des doigts leves, pouce inclus."""
        return [
            (float(self.landmarks[tip][0]), float(self.landmarks[tip][1]))
            for tip, up in zip(TIPS, self.fingers_up)
            if up
        ]


def compute_fingers_up(landmarks):
    """landmarks : tableau (21, 2). Renvoie 5 booleens.

    Les quatre longs doigts sont leves si la pointe est au-dessus de son articulation
    (y croit vers le bas). Le pouce est teste horizontalement par rapport a la base de
    l'auriculaire, ce qui reste valable pour une main gauche comme pour une main droite.
    """
    pinky_x = landmarks[PINKY_MCP][0]
    thumb_up = abs(landmarks[4][0] - pinky_x) > abs(landmarks[3][0] - pinky_x)

    others = [landmarks[tip][1] < landmarks[pip][1] for tip, pip in zip(TIPS[1:], PIPS[1:])]
    return (bool(thumb_up), *(bool(v) for v in others))


class HandTracker:
    def __init__(self, model_path=MODEL_PATH, num_hands=1):
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Modele introuvable : {model_path}\n"
                "Il devrait etre fourni dans le dossier models/."
            )
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self._landmarker = HandLandmarker.create_from_options(options)

    def process_all(self, frame_bgr, timestamp_ms):
        """Renvoie la liste des HandFrame detectes (vide si aucune main)."""
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.hand_landmarks:
            return []

        hands = []
        for i, hand in enumerate(result.hand_landmarks):
            points = np.array([[lm.x * w, lm.y * h] for lm in hand], dtype=np.float32)
            # La main peut sortir du cadre : on borne pour ne jamais dessiner hors image.
            points[:, 0] = np.clip(points[:, 0], 0, w - 1)
            points[:, 1] = np.clip(points[:, 1], 0, h - 1)

            label = ""
            if result.handedness and i < len(result.handedness):
                label = result.handedness[i][0].category_name

            hands.append(
                HandFrame(
                    landmarks=points,
                    fingers_up=compute_fingers_up(points),
                    handedness=label,
                )
            )
        return hands

    def process(self, frame_bgr, timestamp_ms):
        """Renvoie le premier HandFrame, ou None. Utilise par air-draw (une main)."""
        hands = self.process_all(frame_bgr, timestamp_ms)
        return hands[0] if hands else None

    def close(self):
        self._landmarker.close()
