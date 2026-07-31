"""
Renders a candidate Manim script in an isolated subprocess, captures every
mobject's on-screen bounding box after each self.play() call, and reports
any pair that overlaps beyond a small tolerance, plus anything sitting too
close to an axis, plus anything sitting outside the visible frame, plus any
axes whose tick spacing has drifted out of sync with the coordinate
transform points are actually plotted with. This replaces guessing at
spacing rules with an actual measurement of what the script produces.
"""

import subprocess
import sys
import json
import tempfile
import os

# Where make_axes() places the coordinate grid (axes.move_to([...]) in
# STYLE_HEADER). This is the ONE place that number is defined — the prompt
# module imports AXES_ORIGIN from this module instead of holding its own
# copy, so the two files can't drift out of sync with each other.
AXES_ORIGIN = (-3.25, -0.5)

# The visible frame bounds LAYOUT RULES states every element must stay
# within. x stays generous (-6.5 to 6.5); y's upper bound is tighter than
# the raw frame edge (3.0, not ~4) because make_title()/make_underline()
# actually occupy roughly y=2.8 to 3.65 — content that reaches the old,
# more generous bound was landing under the title, not just near the edge
# of the frame. Defined here, once, for the same reason AXES_ORIGIN is:
# this is the one place that actually gets measured against, so the
# prompt's stated bound and the checker's enforced bound can never quietly
# drift apart from each other.
FRAME_BOUNDS = (-6.5, 6.5, -3.4, 3.0)

# The check-render and the final render both compile the same MathTex/Text
# source strings for a given script, and Manim caches those compiled SVGs
# on disk keyed by source hash under media_dir/Tex. Pointing this render's
# media_dir at the same directory the production runner uses means
# whichever render runs second reuses cached glyphs instead of shelling
# out to latex/dvisvgm a second time for every line already seen. abspath
# is required, not optional: CHECKER_RUNNER executes with cwd set to a
# throwaway tempdir (see check_script_for_overlaps below), so a relative
# path baked into it would resolve against that tempdir instead of the
# real outputs folder. This assumes collision_check.py sits at the same
# directory depth as the manim runner module — adjust the join below if
# that ever stops being true.
OUTPUTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../outputs"))

CHECKER_RUNNER = r'''
import sys, json
from manim import *
from manim import config

config.quality = "low_quality"
config.pixel_width = 320
config.pixel_height = 180
config.frame_rate = 5
config.disable_caching = True
config.write_to_movie = False
config.media_dir = "__MEDIA_DIR__"

COLLISIONS = []

def bbox(mobject):
    try:
        c = mobject.get_center()
        return (c[0] - mobject.width/2, c[0] + mobject.width/2,
                c[1] - mobject.height/2, c[1] + mobject.height/2)
    except Exception:
        return None

def boxes_overlap(a, b, tolerance=0.02):
    # Lowered from 0.05: a "minor" overlap — two labels a few pixels into
    # each other, not a gross collision — was specifically the kind of
    # thing 0.05 was swallowing as "not overlapping enough to flag." 0.02
    # is still a meaningfully-sized intrusion at any font size this
    # prompt uses (22+), not an anti-aliasing-level false positive.
    ax0, ax1, ay0, ay1 = a
    bx0, bx1, by0, by1 = b
    ox = min(ax1, bx1) - max(ax0, bx0)
    oy = min(ay1, by1) - max(ay0, by0)
    return ox > tolerance and oy > tolerance

AXES_ORIGIN = __AXES_ORIGIN_TUPLE__
FRAME_BOUNDS = __FRAME_BOUNDS_TUPLE__

def axis_violation(mobject):
    c = mobject.get_center()
    label = getattr(mobject, "checker_label", type(mobject).__name__)
    # NumberLine is the actual type of the two axis lines make_axes() draws.
    # They sit centered on AXES_ORIGIN by construction, so without this
    # exemption every render flags the axes as "too close to an axis line"
    # against themselves — a guaranteed false positive competing for the
    # 6-item cap on what actually reaches the correction pass.
    if label == "NumberLine" or label.startswith("Arrow"):
        return None
    dx = c[0] - AXES_ORIGIN[0]
    dy = c[1] - AXES_ORIGIN[1]
    if abs(dx) < 0.3 or abs(dy) < 0.3:
        return {"element": label, "center": [float(c[0]), float(c[1])], "issue": "too close to an axis line"}
    return None

def frame_violation(mobject, box):
    # Measures the same FRAME_BOUNDS x/y bound LAYOUT RULES states in
    # prose (see the FRAME_BOUNDS module constant at the top of this file
    # for the actual numbers — not repeated here so this comment can't go
    # stale the way an earlier version did, describing y:[-3.5,3.5] when
    # the real enforced value had already changed to (-3.4, 3.0)), against
    # the mobject's actual rendered bounding box
    # rather than trusting the script's own next_to()/to_edge() chain to
    # have kept it in bounds. A stray element bleeding past the frame edge
    # renders as visibly clipped or missing, and previously had no
    # mechanism catching it — overlap/axis checks only compare elements to
    # each other or to the axes, never to the frame itself.
    x0, x1, y0, y1 = box
    fx0, fx1, fy0, fy1 = FRAME_BOUNDS
    if x0 >= fx0 and x1 <= fx1 and y0 >= fy0 and y1 <= fy1:
        return None
    label = getattr(mobject, "checker_label", type(mobject).__name__)
    overflow = []
    if x0 < fx0:
        overflow.append(f"left edge at {x0:.2f} (past {fx0})")
    if x1 > fx1:
        overflow.append(f"right edge at {x1:.2f} (past {fx1})")
    if y0 < fy0:
        overflow.append(f"bottom edge at {y0:.2f} (past {fy0})")
    if y1 > fy1:
        overflow.append(f"top edge at {y1:.2f} (past {fy1})")
    return {
        "element": label,
        "box": [float(x0), float(x1), float(y0), float(y1)],
        "issue": "runs past the visible frame: " + ", ".join(overflow),
    }

def grid_alignment_issues(scene):
    # Same guarantee as axis_violation() and the overlap check, applied to
    # the exact bug that shipped once already: any Axes actually built by
    # this script must have tick spacing that matches its own
    # get_x_unit_size()/get_y_unit_size(). If those two disagree, every
    # point plotted with axes.c2p() drifts off the visible grid, worse the
    # farther from the origin — this is a rendering-level fact, not
    # something the script's own source code can be trusted to guarantee
    # by convention, so it's checked against what actually got drawn.
    issues = []

    def find_axes(mobjects):
        found = []
        for m in mobjects:
            if type(m).__name__ == "Axes":
                found.append(m)
            elif hasattr(m, "submobjects"):
                found.extend(find_axes(m.submobjects))
        return found

    for axes in find_axes(scene.mobjects):
        for axis_name, axis in (("x_axis", axes.x_axis), ("y_axis", axes.y_axis)):
            unit_size = axes.get_x_unit_size() if axis_name == "x_axis" else axes.get_y_unit_size()
            if not hasattr(axis, "ticks"):
                continue
            idx = 0 if axis_name == "x_axis" else 1
            centers = sorted(t.get_center()[idx] for t in axis.ticks.submobjects)
            for i in range(len(centers) - 1):
                gap = round(centers[i + 1] - centers[i], 5)
                if abs(gap - unit_size) > 0.005 and abs(gap - 2 * unit_size) > 0.005:
                    issues.append({
                        "type": "grid_misalignment",
                        "element": f"{axis_name} ticks",
                        "detail": f"tick spacing {gap} does not match unit_size {unit_size:.5f} "
                                  f"— plotted points will drift off the visible grid",
                        "center": [float(centers[i]), float(centers[i + 1])],
                    })
                    break  # one report per axis is enough signal
    return issues

_original_play = Scene.play

def patched_play(self, *args, **kwargs):
    result = _original_play(self, *args, **kwargs)
    snapshot = []
    for m in self.mobjects:
        leaves = m.family_members_with_points() if hasattr(m, "family_members_with_points") else [m]
        for leaf in leaves:
            b = bbox(leaf)
            if b and (b[1]-b[0]) > 0.01 and (b[3]-b[2]) > 0.01:
                name = getattr(leaf, "checker_label", type(leaf).__name__)
                snapshot.append((name, b, leaf))
    n = len(snapshot)
    for i in range(n):
        for j in range(i+1, n):
            name_i, box_i, _ = snapshot[i]
            name_j, box_j, _ = snapshot[j]
            if boxes_overlap(box_i, box_j):
                COLLISIONS.append({"type": "overlap", "a": name_i, "b": name_j,
                                    "a_box": box_i, "b_box": box_j})
    for name, box, leaf in snapshot:
        v = axis_violation(leaf)
        if v:
            COLLISIONS.append({"type": "axis_violation", "element": v["element"],
                                "center": v["center"], "detail": v["issue"]})
        f = frame_violation(leaf, box)
        if f:
            COLLISIONS.append({"type": "frame_overflow", "element": f["element"],
                                "box": f["box"], "detail": f["issue"]})
    return result

Scene.play = patched_play

exec(open(sys.argv[1]).read(), globals())
scene = Visualization()
scene.render()
COLLISIONS.extend(grid_alignment_issues(scene))

with open(sys.argv[2], "w") as f:
    json.dump(COLLISIONS, f)
'''

# CHECKER_RUNNER is written to disk and executed as its own subprocess (see
# check_script_for_overlaps below), so it can't import AXES_ORIGIN/
# FRAME_BOUNDS/OUTPUTS_DIR from this module at runtime — it needs the
# actual values baked into its text before it's written. This substitutes
# the module-level constants into the runner's own copy, so changing any
# of them at the top of this file is the only edit needed; nothing here
# has to be kept in sync by hand.
#
# The two tuple placeholders are sentinel tokens (__AXES_ORIGIN_TUPLE__ /
# __FRAME_BOUNDS_TUPLE__), not a copy of the current literal value —
# matching against a literal value string is exactly what let
# style_header.py's own axes-coordinate sync go silently dead (see that
# file's comments): the moment the module constant changes, a
# literal-value search string stops matching and .replace() becomes a
# silent no-op with no error. A sentinel token can't drift out of sync
# with itself, and the assertion below turns "the token vanished from
# CHECKER_RUNNER" (e.g. from an edit that hardcoded a literal instead of
# using the token) into a loud failure instead of a quietly wrong render.
_UNSUBSTITUTED = CHECKER_RUNNER
CHECKER_RUNNER = CHECKER_RUNNER.replace(
    "__AXES_ORIGIN_TUPLE__", repr(AXES_ORIGIN)
).replace(
    "__FRAME_BOUNDS_TUPLE__", repr(FRAME_BOUNDS)
).replace(
    "__MEDIA_DIR__", OUTPUTS_DIR.replace("\\", "\\\\")
)
if CHECKER_RUNNER == _UNSUBSTITUTED or "__AXES_ORIGIN_TUPLE__" in CHECKER_RUNNER \
        or "__FRAME_BOUNDS_TUPLE__" in CHECKER_RUNNER or "__MEDIA_DIR__" in CHECKER_RUNNER:
    raise RuntimeError(
        "CHECKER_RUNNER substitution left a sentinel token unreplaced — "
        "AXES_ORIGIN/FRAME_BOUNDS/OUTPUTS_DIR would silently fail to reach "
        "the render subprocess. Check that CHECKER_RUNNER still contains "
        "__AXES_ORIGIN_TUPLE__ / __FRAME_BOUNDS_TUPLE__ / __MEDIA_DIR__ "
        "verbatim and that nothing upstream already altered them."
    )
del _UNSUBSTITUTED


def check_script_for_overlaps(script_code: str, timeout: int = 90) -> list[dict]:
    """
    Returns a list of collision dicts. Empty list means the script is clean.
    Each dict is "type": "overlap" (two colliding element names and their
    bounding boxes), "type": "axis_violation" (an element too close to an
    axis), "type": "frame_overflow" (an element whose bounding box runs
    past the visible frame, i.e. outside FRAME_BOUNDS — see that module
    constant above for the actual numbers), "type": "grid_misalignment"
    (an axis whose tick spacing doesn't match its own coordinate
    transform), or "type": "error" with a detail string if the render
    itself failed.
    """
    with tempfile.TemporaryDirectory() as tmp:
        script_path = os.path.join(tmp, "candidate.py")
        runner_path = os.path.join(tmp, "runner.py")
        result_path = os.path.join(tmp, "collisions.json")

        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script_code)
        with open(runner_path, "w", encoding="utf-8") as f:
            f.write(CHECKER_RUNNER)

        try:
            subprocess.run(
                [sys.executable, runner_path, script_path, result_path],
                cwd=tmp, timeout=timeout, capture_output=True, check=True,
            )
        except subprocess.CalledProcessError as e:
            return [{"type": "error", "detail": e.stderr.decode(errors="ignore")[-1500:]}]
        except subprocess.TimeoutExpired:
            return [{"type": "error", "detail": "render timed out"}]

        if not os.path.exists(result_path):
            return [{"type": "error", "detail": "checker produced no output"}]

        with open(result_path) as f:
            return json.load(f)