"""Lit lamps from detector boxes: bright core required, one lamp per bright point."""

from __future__ import annotations

import numpy as np

from raasta.tunnel.config import TunnelConfig
from raasta.tunnel.lamps import lit_lamps

CFG = TunnelConfig()


def scene() -> np.ndarray:
    rgb = np.full((200, 300, 3), 30, dtype=np.uint8)  # dark tunnel
    rgb[48:53, 98:103] = 255  # a lit lamp centred at (100, 50)
    rgb[150:154, 200:204] = 240  # another at about (201, 151)
    rgb[100:140, 20:30] = 120  # a grey pole: not bright
    return rgb


def test_box_without_bright_core_is_not_a_lit_lamp() -> None:
    lamps = lit_lamps([[15, 95, 35, 145, 0.9]], scene(), CFG)
    assert lamps == []


def test_lamp_placed_at_its_brightest_pixel() -> None:
    (lamp,) = lit_lamps([[80, 30, 130, 70, 0.5]], scene(), CFG)
    assert 98 <= lamp.u <= 102 and 48 <= lamp.v <= 52
    assert lamp.peak > 250


def test_boxes_on_the_same_lamp_merge_keeping_the_best_score() -> None:
    boxes = [[90, 40, 110, 60, 0.3], [70, 20, 140, 90, 0.6], [95, 45, 105, 55, 0.2]]
    (lamp,) = lit_lamps(boxes, scene(), CFG)
    assert lamp.score == 0.6


def test_a_large_box_does_not_hide_a_second_lamp() -> None:
    boxes = [[0, 0, 300, 200, 0.4], [195, 145, 210, 160, 0.3]]  # big box peaks on the brighter lamp
    lamps = lit_lamps(boxes, scene(), CFG)
    assert len(lamps) == 2


def test_low_scores_dropped() -> None:
    assert lit_lamps([[90, 40, 110, 60, CFG.lamp_min_score - 0.01]], scene(), CFG) == []


def test_box_partly_outside_the_image() -> None:
    (lamp,) = lit_lamps([[-20, -20, 105, 55, 0.5]], scene(), CFG)
    assert lamp.u >= 0 and lamp.v >= 0
