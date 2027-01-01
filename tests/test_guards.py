# -*- coding: utf-8 -*-
"""误检防护单测：python tests/test_guards.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from detect import Ball, _clamp_balls_into_play_area, _keep_single_cue


def test_clamp_drops_far_outside():
    felt = (0, 0, 100, 60)
    balls = [
        Ball(x=2.0, y=30.0, r=10.0, color="brown", score=0.9),   # 距库边 2px << r，剔除
        Ball(x=8.0, y=30.0, r=10.0, color="red", score=0.99),    # 距库边 8px，越界 2px，夹到 10
        Ball(x=50.0, y=30.0, r=10.0, color="red", score=0.99),   # 正常
        Ball(x=50.0, y=58.0, r=10.0, color="red", score=0.99),   # 越界 8px > tol 5，剔除
    ]
    _clamp_balls_into_play_area(balls, felt)
    assert len(balls) == 2, [(b.x, b.y) for b in balls]
    assert abs(balls[0].x - 10.0) < 1e-6
    assert abs(balls[1].x - 50.0) < 1e-6
    print("OK clamp drops far-outside, keeps small clamp")


def test_single_cue():
    balls = [
        Ball(x=10, y=10, r=10, color="cue", score=0.99),
        Ball(x=38, y=10, r=10, color="cue", score=0.90),
        Ball(x=60, y=10, r=10, color="red", score=0.99),
    ]
    out = _keep_single_cue(balls)
    assert len(out) == 2
    assert sum(1 for b in out if b.color == "cue") == 1
    assert out[0].score == 0.99
    assert any(b.color == "red" for b in out)
    print("OK single cue keeps highest score")


if __name__ == "__main__":
    test_clamp_drops_far_outside()
    test_single_cue()
    print("全部误检防护测试通过")
