"""
Regression test for the tick-drift bug in STYLE_HEADER's make_axes().

Root cause: calling add_tip() a second time on an already-built axis
shrinks the range Manim uses to generate tick marks, without touching
get_x_unit_size() — the number axes.c2p() actually uses to place every
point. The two drift apart, and anything plotted with c2p() (dots,
circles) ends up off the visible grid, worse the farther from the
origin. Confirmed and fixed by switching to Axes(tips=True) plus a
manually mirrored tip copy for the second arrowhead, instead of a
second add_tip() call.

This test builds the real make_axes()/make_circle()/make_point() from
STYLE_HEADER and checks the ACTUAL rendered tick marks against where
points get placed — not c2p() against itself, since c2p() was already
self-consistent when this shipped broken. The ticks were the thing
disagreeing with it.
"""
import numpy as np
from manim import *
from services.style_header import STYLE_HEADER

_ns = {}
exec(compile("from manim import *\nimport numpy as np\n" + STYLE_HEADER, "<STYLE_HEADER>", "exec"), _ns)
make_axes = _ns["make_axes"]
make_circle = _ns["make_circle"]
make_point = _ns["make_point"]


def test_tick_spacing_matches_unit_size():
    axes = make_axes(n=8)
    unit_size = axes.get_x_unit_size()

    centers = sorted(t.get_center()[0] for t in axes.x_axis.ticks.submobjects)
    gaps = [round(centers[i + 1] - centers[i], 5) for i in range(len(centers) - 1)]

    # one gap (at the excluded origin tick) is legitimately double width —
    # every other gap must equal exactly one tick's worth of unit_size
    bad_gaps = [g for g in gaps if abs(g - unit_size) > 0.001 and abs(g - 2 * unit_size) > 0.001]

    assert not bad_gaps, (
        f"tick spacing does not match get_x_unit_size()={unit_size:.5f}: "
        f"found gaps {bad_gaps} (full list: {gaps})"
    )


def test_plotted_point_lands_on_a_real_tick():
    h, k, r = -4, -4, 3
    axes = make_axes(n=8)
    make_circle(axes, h, k, r, "#60a5fa")
    # Dot only, not make_point() — the label half of make_point renders
    # through LaTeX, which this check doesn't need and shouldn't require
    # just to confirm where the dot itself lands.
    dot = Dot(axes.c2p(h, k), color="#fbbf24", radius=0.09)

    x_ticks = sorted(t.get_center()[0] for t in axes.x_axis.ticks.submobjects)
    y_ticks = sorted(t.get_center()[1] for t in axes.y_axis.ticks.submobjects)

    nearest_x = min(x_ticks, key=lambda c: abs(c - dot.get_center()[0]))
    nearest_y = min(y_ticks, key=lambda c: abs(c - dot.get_center()[1]))

    x_off = abs(nearest_x - dot.get_center()[0])
    y_off = abs(nearest_y - dot.get_center()[1])

    assert x_off < 0.01, f"dot x is {x_off:.4f} scene-units off the nearest real tick"
    assert y_off < 0.01, f"dot y is {y_off:.4f} scene-units off the nearest real tick"