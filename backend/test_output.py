from manim import *
import numpy as np

BLUE_COL  = "#60a5fa"
GOLD_COL  = "#fbbf24"
CORAL_COL = "#f87171"
GREEN_COL = "#4ade80"
GREY_COL  = "#94a3b8"
DOT_COL   = "#fbbf24"

# NOTE: there used to be a _escape_latex() helper here (an & / % / $ / # /
# _ / {} / ~ / ^ / \ -> LaTeX-control-character escaper) that existed for
# exactly one caller: make_caption's old (label, math_expr, color) branch,
# which wrapped the prose label in \text{...} inside the SAME MathTex as
# the expression. That's gone now — see make_caption below, which renders
# the label through its own plain Text() call instead. Text() never enters
# LaTeX math/text mode, so none of those characters need escaping in the
# first place; the escaper existed only to patch around a design that
# routed prose through LaTeX at all. Deleting it here removes a whole class
# of "Misplaced alignment tab character &"-style compile failures instead
# of continuing to paper over them.

def _cap_width(mob, max_width):
    # make_step already auto-shrinks any algebra-mode line wider than its
    # own max_width, so a long label can never push a line past the frame
    # edge. make_title, make_right_heading, and make_caption route through
    # this same helper for the same reason: a long title or a longer
    # caption/heading line has nothing else stopping it from running
    # toward — or past — its zone's edge, with nothing catching it until a
    # render-based check flags it after the fact, if it flags it at all.
    if mob.width > max_width:
        mob.scale_to_fit_width(max_width)
    return mob

def make_title(text, max_width=10.5):
    # max_width=10.5: to_edge(UP) centers the title on the FULL frame
    # (x=0), not just the LEFT half, so an uncapped long title's right
    # edge can run straight into RIGHT-zone content anchored at x=3.25 —
    # this happened with "Equation of a Circle" overlapping a heading
    # placed under it. Capped at 10.5, the title's right edge lands at
    # 5.25 at worst, clear of RIGHT-zone content's own ~6.0 right edge
    # cap, with margin on both sides.
    t = Text(text, font_size=40, weight=BOLD, color=WHITE)
    _cap_width(t, max_width)
    t.to_edge(UP, buff=0.35)
    return t

def make_underline(title_mobject):
    line = Line(LEFT, RIGHT, color=WHITE, stroke_width=1.5)
    line.width = title_mobject.width
    line.next_to(title_mobject, DOWN, buff=0.12)
    return line

def make_right_heading(text, color=WHITE, max_width=5.5):
    # max_width=5.5: centered at x=3.25 (see below), a 5.5-wide line's
    # edges land at 0.5 and 6.0 — clear of the axes' right edge (-0.3, see
    # make_axes) on one side and FRAME_BOUNDS' x=6.5 on the other, with
    # margin on both, the same reasoning make_step's own max_width uses.
    t = Text(text, font_size=28, color=color)
    _cap_width(t, max_width)
    t.move_to([3.25, 2.2, 0])
    return t

def make_caption(*lines, max_width=5.5):
    # Each line is (text, color) for plain prose, rendered via Text() same
    # as before — or (label, math_expr, color) for a line that needs actual
    # math notation, where label is prose (pass "" for none) and math_expr
    # is bare LaTeX. A (label, math_expr, color) line is built as TWO
    # stacked sub-lines — label directly above its expression — never
    # fused onto one row with \quad. This mirrors make_step exactly, and
    # for the same reason: a full sentence and an equation sharing one
    # visual row reads as cramped and hard to parse, the same way a worked
    # textbook example puts the explanation on its own line above the
    # math. The label renders through its own Text() call (GREY_COL,
    # smaller, secondary — the same role make_step's label plays), which
    # also means it never enters LaTeX math mode and never needs escaping:
    # Text() has no \text{} wrapper for a stray &, %, or _ to break, the
    # way the old fused MathTex line could (that's what the earlier
    # "Misplaced alignment tab character &" failure actually was). The
    # math_expr line renders through its own MathTex() call, in `color`,
    # and gets _outline()'d the same as every other MathTex in the scene.
    # Passing label="" builds only the expression line, for the documented
    # occasional pure-math restatement (see STRUCTURE on when that's
    # appropriate). Every sub-line is width-capped through _cap_width —
    # max_width=5.5 keeps this group's largest possible extent inside the
    # RIGHT zone once centered on x=3.25 (see _cap_width's own comment on
    # make_right_heading for the arithmetic), the same structural
    # guarantee make_step already gives algebra-mode lines.
    parts = []
    for line in lines:
        if len(line) == 2:
            text, color = line
            mob = Text(text, font_size=26, color=color)
            _cap_width(mob, max_width)
            parts.append(mob)
            continue
        label, math_expr, color = line
        sub_parts = []
        if label:
            lbl = Text(label, font_size=20, color=GREY_COL)
            _cap_width(lbl, max_width)
            lbl.set_z_index(2)
            sub_parts.append(lbl)
        eqn = MathTex(math_expr, font_size=26, color=color)
        _outline(eqn)
        eqn.set_z_index(2)
        _cap_width(eqn, max_width)
        sub_parts.append(eqn)
        mob = VGroup(*sub_parts).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
        mob.checker_label = f"caption_line:{label or math_expr}"
        parts.append(mob)
    group = VGroup(*parts).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
    group.move_to([3.25, 0.0, 0])
    return group

def make_axes(n=3, include_numbers=False):
    axes = Axes(
        x_range=[-n, n, 1],
        y_range=[-n, n, 1],
        x_length=5.9,
        y_length=5.9,
        tips=True,
        axis_config={
            "include_numbers": include_numbers,
            "font_size": 18,
            "color": GREY_COL,
        },
    )
    # Axes(tips=True) gives each axis one correctly-scaled tip at its
    # positive end, with tick spacing that matches get_x_unit_size()
    # exactly. Calling add_tip() again for the opposite end re-triggers
    # Manim's tip-clearance logic, which shrinks the tick-generating
    # range without rescaling c2p() to match, and that's what pulls
    # every plotted point off the grid. Mirroring a copy of the tip
    # that's already there avoids calling add_tip() a second time.
    for axis in (axes.x_axis, axes.y_axis):
        tip = axis.tip
        mirrored = tip.copy()
        mirrored.rotate(PI)
        mirrored.move_to(axis.get_start() + (tip.get_center() - axis.get_end()))
        axis.add(mirrored)
    axes.move_to([-3.25, -0.5, 0])
    return axes

def _outline(label):
    # Black background stroke so the glyph stands out against whatever's
    # behind it, plus a foreground stroke in the label's own color to
    # thicken the glyph itself. MathTex renders through LaTeX, which has
    # no bold-weight option — raising font_size alone scales a thin glyph
    # up without making it heavier, which is what actually reads as
    # "barely visible" once compressed for playback.
    label.set_stroke(color=BLACK, width=3, background=True)
    label.set_stroke(width=1.4, background=False)
    return label

def make_step(label, math_expr, color=WHITE, font_size=34, max_width=5.3):
    # The single required way to build a labeled algebra-mode derivation
    # line. Label and equation are TWO stacked lines, not one fused row: a
    # sentence and an equation sharing one line reads as cramped and hard
    # to parse at a glance, the same way a worked textbook example puts the
    # explanation on its own line above the math. The label renders via
    # Text() (GREY_COL, smaller, secondary) so it can never trigger the
    # italic/no-spaces bug that comes from typing prose directly into
    # MathTex — that bug is specifically a math-mode artifact, and Text()
    # has no math mode to fall into, which also means Text() labels here
    # never need LaTeX escaping the way make_caption's \text{}-wrapped
    # labels do. GREY_COL is otherwise reserved for the Axes object, but
    # algebra mode never has axes (make_axes is banned in this mode), so
    # there's no context where the two could ever collide. label="" is
    # valid for a pure-arithmetic follow-up line that doesn't need its own
    # explanation (see ANIMATIONS on when that's allowed) — in that case
    # only the equation line is built.
    #
    # math_expr accepts either a single string (the normal case, one line)
    # or a list/tuple of strings, for the case where one label legitimately
    # names more than one operation — e.g. "Distribute and simplify left
    # side" covering both distributing 4(x-2)+3 into 4x-8+3=2x+11 AND
    # combining that into 4x-5=2x+11. Passing a list stacks each expression
    # as its own line under the shared label, in the order given, so the
    # intermediate un-combined form is never the thing that gets skipped
    # just because it shares a label with the step that follows it — this
    # is the required mechanism for a compound label, not a shortcut around
    # showing the work (see the ANIMATIONS rule on compound steps).
    #
    # max_width=5.3 is not a guess: with column 1 anchored to_edge(LEFT,
    # buff=0.7) and column 2 anchored next_to(col1_group, RIGHT, buff=1.0),
    # a 5.3-unit cap on EVERY line (in either column) keeps column 2's
    # right edge at worst ~5.8 — inside the x<=6.5 frame bound with margin
    # to spare — no matter how long a fully-descriptive label makes it.
    # Applying the cap to the label independently of the equation means a
    # long label can never crowd the frame just because it's now allowed
    # to be as descriptive as ANIMATIONS requires.
    parts = []
    if label:
        lbl = Text(label, font_size=max(font_size - 8, 20), color=GREY_COL)
        if lbl.width > max_width:
            lbl.scale_to_fit_width(max_width)
        lbl.set_z_index(2)
        parts.append(lbl)
    expr_lines = math_expr if isinstance(math_expr, (list, tuple)) else [math_expr]
    for line in expr_lines:
        eqn = MathTex(line, color=color, font_size=font_size)
        if eqn.width > max_width:
            eqn.scale_to_fit_width(max_width)
        _outline(eqn)
        eqn.set_z_index(2)
        parts.append(eqn)
    step = VGroup(*parts).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
    step.checker_label = f"step:{label or expr_lines[0]}"
    return step

def make_point(coords, color, label_tex, direction=UP, buff=0.25, font_size=24):
    # Dot + same-color label + outline + z-index, in one call. Using this
    # for every labeled point makes a color mismatch or a missing
    # outline/z-index structurally impossible.
    dot = Dot(coords, color=color, radius=0.09)
    label = MathTex(label_tex, color=color, font_size=font_size)
    label.next_to(dot, direction, buff=buff)
    _outline(label)
    label.set_z_index(2)
    dot.checker_label = f"dot:{label_tex}"
    label.checker_label = f"label:{label_tex}"
    return dot, label

def make_leg(start, end, color, label_tex, direction, buff=0.25, font_size=22):
    # A straight (horizontal or vertical) leg with its matching-color label.
    line = Line(start, end, color=color, stroke_width=2.5)
    label = MathTex(label_tex, color=color, font_size=font_size)
    label.next_to(line, direction, buff=buff)
    _outline(label)
    label.set_z_index(2)
    line.checker_label = f"leg:{label_tex}"
    label.checker_label = f"leg_label:{label_tex}"
    return line, label

def make_diagonal(start, end, color, label_tex, buff=0.3, font_size=24):
    # A diagonal line (hypotenuse, radius, chord) with its label placed via
    # a perpendicular offset from the midpoint — never next_to(), which
    # anchors to a bounding-box corner on a diagonal and misplaces the label.
    line = Line(start, end, color=color, stroke_width=2.5)
    u = (end - start) / np.linalg.norm(end - start)
    perp = np.array([-u[1], u[0], 0.0])
    mid = line.point_from_proportion(0.5)
    label = MathTex(label_tex, color=color, font_size=font_size)
    label.move_to(mid + perp * buff)
    _outline(label)
    label.set_z_index(2)
    line.checker_label = f"diagonal:{label_tex}"
    label.checker_label = f"diagonal_label:{label_tex}"
    return line, label

def make_right_angle(vertex, pt_a, pt_b, color=GREY_COL, length=0.2):
    # Both Line objects always start at the shared vertex, quadrant is
    # always (1,1) — the only combination that's actually correct here.
    ra = RightAngle(Line(vertex, pt_a), Line(vertex, pt_b),
                     length=length, quadrant=(1, 1), color=color)
    ra.checker_label = "right_angle_marker"
    return ra

def make_square_on_segment(p1, p2, away_from, color, stroke_width=2.5, fill_opacity=0.25):
    # A square built directly on segment p1->p2 — e.g. a triangle's leg or
    # hypotenuse — expanding outward on whichever perpendicular side is
    # farther from `away_from` (pass the triangle's opposite vertex). This
    # exists because a hand-built square is where two recurring bugs came
    # from: (1) picking the wrong perpendicular sign by hand, landing the
    # square on the inward side or upside down, and (2) computing its
    # corners from an independently-estimated version of p1/p2 instead of
    # the EXACT coordinates already used for the segment itself, which
    # leaves a visible gap between the square and its side even when the
    # triangle drawn from those same nominal points looks closed on its
    # own. Always call this with the identical p1, p2 values already
    # passed to that side's make_leg/make_diagonal call — never
    # re-estimated or rounded — so the square and its side can't drift
    # apart from each other.
    p1 = np.array(p1, dtype=float)
    p2 = np.array(p2, dtype=float)
    away_from = np.array(away_from, dtype=float)
    edge = p2 - p1
    length = np.linalg.norm(edge)
    perp = np.array([-edge[1], edge[0], 0.0])
    perp = perp / np.linalg.norm(perp)
    mid = (p1 + p2) / 2
    if np.linalg.norm((mid + perp) - away_from) < np.linalg.norm((mid - perp) - away_from):
        perp = -perp
    p3 = p2 + perp * length
    p4 = p1 + perp * length
    square = Polygon(p1, p2, p3, p4, color=color, fill_color=color,
                      fill_opacity=fill_opacity, stroke_width=stroke_width)
    square.checker_label = f"square_on_segment({p1.tolist()},{p2.tolist()})"
    return square

def make_radius_demo(axes, h, k, r, color):
    # The full P/D/C right-triangle radius demonstration used in every
    # circle-equation topic — center C, boundary point P, right-angle
    # vertex D, both legs, the labeled hypotenuse (radius), and the
    # right-angle marker — as ONE call instead of six+ hand-built pieces.
    # This construction kept producing the same small label collisions by
    # hand (C's label landing on top of D's, or on the horizontal leg's
    # label, since D shares C's exact y-coordinate by construction) even
    # with detailed prose describing which direction/buff each individual
    # label should use. Fixing the directions and buffs once, here, in code
    # that always runs the same way removes the class of bug instead of
    # re-describing it. Returns a VGroup of every element so the whole
    # construction can be added/animated together; P is placed above-right
    # of C per the standard convention (P = h+0.7r, k+0.7r).
    C = axes.c2p(h, k)
    P = axes.c2p(h + 0.7 * r, k + 0.7 * r)
    D = axes.c2p(h + 0.7 * r, k)
    # C's label goes DL (down-left), not DOWN: the C->D leg is horizontal
    # and its own label sits DOWN from the leg's midpoint, which is close
    # enough to directly-below-C to clip C's label when they're both DOWN.
    # DL steps C's label away from the leg entirely instead of sharing its
    # lane. buff=0.15 (tightened from 0.3, which read as noticeably far
    # from the dot on an actual render) keeps the label close enough to
    # still read as "labeling that point" rather than floating nearby.
    dot_c, lbl_c = make_point(C, color, f"C({h}, {k})", direction=DL, buff=0.15)
    dot_p, lbl_p = make_point(P, CORAL_COL, "P(x, y)", direction=UP)
    leg_cd, lbl_cd = make_leg(C, D, BLUE_COL, "x - h", DOWN)
    # buff=0.2 (tightened from 0.45, which read as floating well clear of
    # the vertical leg it's meant to label rather than sitting next to it).
    # D's two legs (CD going DOWN, DP going RIGHT) already point away from
    # each other, so there was never a collision reason for this buff to
    # be wider than leg_cd's own default (0.25) — it was just set larger
    # than it needed to be.
    leg_dp, lbl_dp = make_leg(D, P, GREEN_COL, "y - k", RIGHT, buff=0.2)
    hyp, lbl_r = make_diagonal(C, P, color, "r")
    right_angle = make_right_angle(D, C, P)
    group = VGroup(dot_c, lbl_c, dot_p, lbl_p, leg_cd, lbl_cd,
                    leg_dp, lbl_dp, hyp, lbl_r, right_angle)
    group.checker_label = f"radius_demo(h={h},k={k},r={r})"
    return group

def compute_axes_n(h, k, r, margin=1.0, min_n=3, max_n=10):
    # Smallest axes half-range that fully contains a circle centered at
    # (h, k) with radius r, plus a margin so the circle doesn't sit flush
    # against the plotted edge. Clamped so the scene never shrinks below a
    # readable size or grows past a usable one. This replaces the fixed
    # n-between-3-and-5 rule so axes always scale to fit the derived circle.
    needed = max(abs(h), abs(k)) + r + margin
    return max(min_n, min(max_n, int(np.ceil(needed))))

def make_circle(axes, h, k, r, color, stroke_width=2.5):
    n = axes.x_range[1]
    unit = np.linalg.norm(axes.c2p(1, 0) - axes.c2p(0, 0))
    r_screen = r * unit
    x_contain = n - (abs(h) + r)
    y_contain = n - (abs(k) + r)
    if r_screen < 0.5 or x_contain < 0 or y_contain < 0:
        raise ValueError(
            f"make_circle: center=({h},{k}) r={r} axes-units (n={n}) gives "
            f"r_screen={r_screen:.2f} (need >= 0.5), x_contain={x_contain:.2f}, "
            f"y_contain={y_contain:.2f} (both need >= 0, or the circle runs "
            f"past the edge of the axes). Build the axes with "
            f"make_axes(n=compute_axes_n(h, k, r)) using these same h, k, r "
            f"so the axes are always sized to fit this circle."
        )
    circle = Circle(radius=r_screen, color=color, stroke_width=stroke_width)
    circle.move_to(axes.c2p(h, k))
    circle.checker_label = f"circle(h={h},k={k},r={r})"
    return circle


class Visualization(Scene):

    def construct(self):
        self.camera.background_color = BLACK
        self.a = 3
        self.b = 4
        self.c = 5
        self.act1_build_triangle()
        self.act2_sum_squares()

    def act1_build_triangle(self):
        title = make_title("Pythagorean Theorem")
        underline = make_underline(title)
        self.play(Write(title), Create(underline), run_time=0.8)

        # Smaller scale and lowered position to prevent any frame or title overlap
        S = 0.32
        A = np.array([-4.2, -1.9, 0.0])
        B = A + np.array([0.0, self.a * S, 0.0])
        C = A + np.array([self.b * S, 0.0, 0.0])

        leg_a, lbl_a = make_leg(A, B, BLUE_COL, "a", LEFT)
        leg_b, lbl_b = make_leg(A, C, GREEN_COL, "b", DOWN)
        hyp, lbl_c = make_diagonal(B, C, CORAL_COL, "c")
        right_angle = make_right_angle(A, B, C)

        # Place right-hand elements lower and more to the right to prevent collisions
        heading = make_right_heading("Area Proof")
        heading.shift(DOWN * 0.7)

        intro_text = make_caption(
            ("For any right triangle:", WHITE),
            ("The sum of the areas of the", WHITE),
            ("squares on the legs (a and b)", BLUE_COL),
            ("equals the area of the", WHITE),
            ("square on the hypotenuse (c).", CORAL_COL),
        )
        intro_text.scale(0.85)
        intro_text.next_to(heading, DOWN, buff=0.4)

        self.play(Create(leg_a), Create(leg_b), Create(right_angle), run_time=0.8)
        self.play(Write(lbl_a), Write(lbl_b), run_time=0.6)
        self.play(Create(hyp), Write(lbl_c), run_time=0.6)
        self.play(Write(heading), FadeIn(intro_text), run_time=0.8)
        self.wait(2.5)
        self.play(FadeOut(intro_text), run_time=0.4)

        self.A, self.B, self.C = A, B, C
        self.heading = heading

    def act2_sum_squares(self):
        A, B, C = self.A, self.B, self.C

        square_a = make_square_on_segment(A, B, C, BLUE_COL)
        square_b = make_square_on_segment(A, C, B, GREEN_COL)
        square_c = make_square_on_segment(B, C, A, CORAL_COL)

        lbl_a2 = MathTex("a^2", color=BLUE_COL, font_size=24).move_to(square_a)
        lbl_b2 = MathTex("b^2", color=GREEN_COL, font_size=24).move_to(square_b)
        lbl_c2 = MathTex("c^2", color=CORAL_COL, font_size=24).move_to(square_c)
        for lbl in (lbl_a2, lbl_b2, lbl_c2):
            _outline(lbl)
            lbl.set_z_index(2)

        self.play(Create(square_a), Write(lbl_a2), run_time=0.7)
        self.play(Create(square_b), Write(lbl_b2), run_time=0.7)
        self.play(Create(square_c), Write(lbl_c2), run_time=0.7)
        self.wait(0.8)

        # Move copies safely onto the hypotenuse square
        target_a = square_a.copy().scale(0.5).move_to(square_c.get_center() + UP * 0.35 + LEFT * 0.15)
        target_b = square_b.copy().scale(0.5).move_to(square_c.get_center() + DOWN * 0.35 + RIGHT * 0.15)

        equation = make_caption(
            ("Pythagorean Theorem Formula", "a^2 + b^2 = c^2", GOLD_COL),
            (f"Substitute side values: a={self.a}, b={self.b}, c={self.c}", f"{self.a}^2 + {self.b}^2 = {self.c}^2", WHITE),
            ("Simplify the squared areas", f"{self.a**2} + {self.b**2} = {self.c**2}", WHITE),
            ("Verify the sum is indeed equal", "25 = 25", GOLD_COL),
        )
        equation.scale(0.85)
        equation.next_to(self.heading, DOWN, buff=0.4)

        self.play(
            TransformFromCopy(square_a, target_a),
            TransformFromCopy(square_b, target_b),
            Write(equation),
            run_time=2.0,
        )
        self.wait(3.0)