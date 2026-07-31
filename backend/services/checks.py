"""
Extraction and verification helpers for a candidate <facts>/<manim> response
from Gemini. Nothing here calls the model — these are pure functions over
already-generated text, kept separate from prompt.py (what we ask for) and
gemini_service.py (the API-calling/retry orchestration) so each can be read
and edited on its own.
"""

import re
import json

def _find_close_tag(text: str, search_from: int = 0):
    """Return a match object for the first </...> tag at or after search_from,
    or None. Tolerant of a slightly malformed closing tag (e.g. </anim> from
    a dropped character) so one stray token doesn't discard an otherwise
    valid script."""
    return re.search(r"</\w*>", text[search_from:])


def _extract_tagged_block(full_text: str, open_tag: str) -> str | None:
    """Generic extractor for a <tag>...</tag> block, tolerant of a slightly
    malformed closing tag the same way manim-block extraction always has
    been, and tolerant of a stray markdown fence Gemini sometimes wraps
    JSON in even when told not to."""
    if open_tag not in full_text:
        return None
    start = full_text.index(open_tag) + len(open_tag)
    match = _find_close_tag(full_text, start)
    raw = full_text[start:start + match.start()] if match else full_text[start:]
    raw = raw.strip()
    raw = re.sub(r"^```[a-zA-Z]*\n?", "", raw)
    raw = re.sub(r"\n?```$", "", raw)
    return raw.strip()


def _extract_manim_block(full_text: str) -> str | None:
    return _extract_tagged_block(full_text, "<manim>")


def _extract_facts_block(full_text: str) -> str | None:
    return _extract_tagged_block(full_text, "<facts>")


def _check_facts_consistency(full_text: str, script: str) -> list[str]:
    """Generic, topic-agnostic version of the same guarantee
    _check_circle_requirement was written for: whatever the topic's key
    numbers are, they must be stated once in <facts> and never restated
    with a different value anywhere else in the script. This is what
    would have caught the earlier bug where a circle's k flipped sign
    between the RIGHT-zone algebra and the make_circle(...) call, and it
    applies the same way to any of the four competency areas, not just
    circle topics, since it only ever looks at self.<key> assignments
    against whatever keys the model itself declared in <facts>.
    The "mode" key is a string and is skipped here; _check_left_zone_mode
    covers it instead."""
    facts_raw = _extract_facts_block(full_text)
    if facts_raw is None:
        return [
            "No <facts>{...}</facts> block was found before <manim>. Every response "
            "must open with a JSON object stating the topic's defining numeric values "
            "(whatever this topic actually needs — center/radius, slope/intercept, "
            "coefficients, data values, etc.) plus the \"mode\" string, before the "
            "<manim> block."
        ]
    try:
        facts = json.loads(facts_raw)
    except json.JSONDecodeError as e:
        return [f"The <facts> block is not valid JSON: {e}. Raw content: {facts_raw!r}"]

    if not isinstance(facts, dict) or not facts:
        return ["The <facts> block must be a non-empty JSON object of name: number pairs (plus \"mode\")."]

    issues = []
    assigned = dict(re.findall(r"self\.(\w+)\s*=\s*(-?\d+\.?\d*)", script))

    for key, value in facts.items():
        if key == "mode":
            continue  # string key, checked separately
        if not isinstance(value, (int, float)):
            continue  # non-numeric facts aren't checked here
        if key not in assigned:
            issues.append(
                f'facts declares "{key}": {value}, but the script never assigns '
                f'self.{key} = {value} — every fact must be assigned to a self.'
                f'attribute at the top of construct() and referenced by that name '
                f'everywhere else in the script, never re-typed as a literal.'
            )
            continue
        script_value = float(assigned[key])
        if abs(script_value - float(value)) > 1e-6:
            issues.append(
                f'facts declares "{key}": {value}, but the script assigns '
                f'self.{key} = {script_value} — these must match exactly.'
            )
    return issues


def _check_left_zone_mode(full_text: str, script: str) -> list[str]:
    """Verifies the model's own declared choice of content layout against
    what the script actually built. mode is a string, so it's exempt from
    _check_facts_consistency's numeric self.<key> matching, and needs its
    own check the same way the circle diagram requirement does. This is
    what catches a word problem getting an invented bar-chart-on-axes
    representation, an algebra-mode script that still confines itself to
    the half-width right-column helpers, one that centers instead of
    left-aligning, one that fades stages instead of keeping the whole
    derivation on screen, or one that never states a labeled "Therefore"
    conclusion."""
    facts_raw = _extract_facts_block(full_text)
    if facts_raw is None:
        return []  # already reported by _check_facts_consistency
    try:
        facts = json.loads(facts_raw)
    except json.JSONDecodeError:
        return []  # already reported by _check_facts_consistency

    if not isinstance(facts, dict):
        return []  # already reported by _check_facts_consistency

    mode = facts.get("mode")
    if mode not in ("circle", "diagram", "geometry", "algebra"):
        return [
            f'facts declares "mode": {mode!r}, but mode must be exactly '
            f'"circle", "diagram", "geometry", or "algebra" — pick whichever '
            f'describes what the content should look like for this topic.'
        ]

    has_axes = "make_axes(" in script
    if mode == "algebra":
        issues = []
        if has_axes:
            issues.append(
                'facts declares "mode": "algebra" but the script still calls '
                'make_axes(...) to build a diagram. Remove the axes entirely and '
                'replace the content with a left-aligned derivation (one column, or '
                'two if there are more than 6 lines total, two being the hard cap — '
                'see LAYOUT RULES on paging column 2 through stages instead of adding '
                'a third column), each line positioned with next_to(previous_line, '
                'DOWN, buff=0.35, aligned_edge=LEFT).'
            )
        if "make_right_heading(" in script or "make_caption(" in script:
            issues.append(
                'facts declares "mode": "algebra" but the script still calls '
                'make_right_heading(...) or make_caption(...), which pin content to '
                'the half-width right-column position (x=3.25) meant for mode '
                '"circle"/"diagram". Build the derivation with plain Text()/MathTex '
                'instead, left-aligned as described above.'
            )
        if re.search(r"FadeOut\(\s*(self\.)?col1_group", script):
            issues.append(
                'facts declares "mode": "algebra" and the script calls FadeOut(...) '
                'on col1_group. Column 1 (the main variable solve) must stay visible '
                'for the entire video — only a later column-2 stage may fade to make '
                'room for the next one.'
            )
        elif "FadeOut(" in script and "col1_group" not in script:
            issues.append(
                'facts declares "mode": "algebra" and the script calls FadeOut(...) '
                'but never builds a col1_group VGroup. Fading is only for a later '
                'column-2 stage making room for the next one, after column 1 and a '
                'full first column-2 stage have already been shown — build col1_group '
                'first, or remove the FadeOut() if this script is short enough to '
                'need only one stage (see LAYOUT RULES).'
            )
        elif "FadeOut(" in script and script.find("FadeOut(") < script.find("col1_group ="):
            issues.append(
                'facts declares "mode": "algebra" and the script calls FadeOut(...) '
                'before col1_group is even built. Column 1 and at least one full '
                'column-2 stage must be shown first — fading is only for paging '
                'column 2 to a later stage, never for skipping ahead before the '
                'first two columns of content have actually been used.'
            )
        if "move_to(ORIGIN)" in script:
            issues.append(
                'facts declares "mode": "algebra" but the script still centers '
                'content with move_to(ORIGIN). Algebra-mode lines must be left-'
                'aligned like handwritten work, not centered — use to_edge(LEFT, '
                'buff=...) plus next_to(previous_line, DOWN, buff=0.35, '
                'aligned_edge=LEFT) instead.'
            )
        if ".to_edge(RIGHT" in script and "col1_group" not in script:
            issues.append(
                'facts declares "mode": "algebra" and the script uses '
                '.to_edge(RIGHT, ...) to position a second column, but never builds '
                'a col1_group VGroup to anchor it against. This is what causes '
                'columns to crowd together whenever the column before them runs '
                'wide — position column 2 with next_to(col1_group, RIGHT, buff=1.0, '
                'aligned_edge=UP) instead, where col1_group is a VGroup of every '
                'column-1 line.'
            )
        if not re.search(r"Therefore", script, re.IGNORECASE):
            issues.append(
                'facts declares "mode": "algebra" but the script never includes a '
                'closing sentence starting with "Therefore" that states every '
                'quantity the problem asked for with its full label, unit, and the '
                'actual item the problem is about. Add that as the final line(s) of '
                'the derivation, in GOLD_COL, wrapped in a SurroundingRectangle to '
                'mark it as the answer.'
            )
        return issues
    if mode == "geometry":
        if has_axes:
            return [
                'facts declares "mode": "geometry" but the script still calls '
                'make_axes(...). A genuine geometric figure or proof does not need '
                'a coordinate grid — remove the axes and build the LEFT zone from '
                'make_point/make_leg/make_diagonal/make_right_angle/'
                'make_square_on_segment directly. make_right_heading(...) and '
                'make_caption(...) are still fine in this mode; only make_axes(...) '
                'is off-limits.'
            ]
        return []
    if mode in ("circle", "diagram") and not has_axes:
        return [
            f'facts declares "mode": "{mode}", which requires an axes-based '
            f'LEFT-zone diagram, but the script never calls make_axes(...).'
        ]
    return []


def _check_algebra_vertical_budget(full_text: str, script: str) -> list[str]:
    """Heuristic vertical-overflow tripwire, mode "algebra" only. This does
    not simulate real layout (the render-based collision checker elsewhere
    handles measured overlaps) — it's a cheap early warning for the failure
    this system prompt's vertical-budget rule now targets directly: a
    single column packed with more lines (plain + fraction) than its
    ~5.7-unit vertical budget can actually hold, which is what sends a late
    derivation step or the closing "Therefore" sentence past the bottom of
    the frame instead of staying on screen.

    Line count is approximated by counting next_to(..., DOWN, ...,
    aligned_edge=LEFT) chains, since every stacked algebra-mode line uses
    that exact call. A labeled make_step(...) call is counted separately
    and weighted at roughly double a plain line, since it now renders as
    two stacked sub-lines (label above equation) rather than one fused
    row. Fraction lines are approximated by counting \\frac{ occurrences,
    since LAYOUT RULES ties those directly to a taller footprint too.
    Column 2 may page through several stages via FadeOut() —
    only one stage is ever on screen at once, alongside column 1 — so lines
    are split by their position relative to the col1_group assignment
    (everything before it is column 1's persistent content; everything
    after is column 2's, spread evenly across however many FadeOut() calls
    mark stage transitions plus one for the final stage). This can't tell
    exactly which line landed in which stage, so it's a rough tripwire for
    a column or a single stage that's packed tighter than the frame can
    hold, not a precise simulator."""
    facts_raw = _extract_facts_block(full_text)
    if facts_raw is None:
        return []
    try:
        facts = json.loads(facts_raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(facts, dict) or facts.get("mode") != "algebra":
        return []

    fs_matches = re.findall(r"FS\s*=\s*(\d+)", script)
    font_size = int(fs_matches[0]) if fs_matches else 38
    base_unit = 0.85 if font_size >= 40 else 0.75
    budget = 5.7

    split_idx = script.find("col1_group =")
    if split_idx == -1:
        split_idx = len(script)  # no column split — treat everything as one column

    def _footprint(text: str) -> float:
        total_lines = len(re.findall(r"next_to\([^)]*DOWN[^)]*aligned_edge\s*=\s*LEFT", text))
        total_steps = len(re.findall(r"make_step\(", text))
        empty_label_steps = len(re.findall(r"""make_step\(\s*["']["']""", text))
        labeled_steps = max(total_steps - empty_label_steps, 0)
        frac_lines = len(re.findall(r"\\frac\{", text))
        # A labeled make_step (label + equation stacked as two lines) costs
        # roughly double a plain line's footprint, the same order as a
        # fraction line's taller stack — reflecting make_step's actual
        # rendered shape now, not the single fused row it used to be.
        unlabeled_plain = max(total_lines - labeled_steps - frac_lines, 0)
        return (labeled_steps * base_unit * 2.0
                + frac_lines * base_unit * 1.9
                + unlabeled_plain * base_unit)

    col1_height = _footprint(script[:split_idx])
    col2_text = script[split_idx:]
    num_stages = col2_text.count("FadeOut(") + 1
    col2_stage_height = _footprint(col2_text) / num_stages if num_stages else _footprint(col2_text)

    issues = []
    if col1_height > budget:
        issues.append(
            f"Column 1's estimated vertical footprint (~{col1_height:.1f} units at "
            f"font_size {font_size}) exceeds the ~5.7-unit budget described in "
            f"LAYOUT RULES. Column 1 can't page — it must stay visible for the whole "
            f"video — so this needs a smaller font (down to the stated floor) or, if "
            f"already at the floor, the solve itself needs fewer redundant lines."
        )
    if col2_stage_height > budget:
        issues.append(
            f"One of column 2's stages has an estimated vertical footprint of "
            f"~{col2_stage_height:.1f} units (spread across {num_stages} stage(s) at "
            f"font_size {font_size}), exceeding the ~5.7-unit budget. Two columns is "
            f"the hard cap — add another FadeOut() stage break inside column 2 "
            f"instead of a third side-by-side column, so each individual stage's "
            f"content fits the budget on its own (see LAYOUT RULES on paging)."
        )
    return issues


def _check_step_labeling(full_text: str, script: str) -> list[str]:
    """Heuristic tripwire for mode "algebra" only: a derivation with plenty
    of stacked lines but almost no labeled make_step(...) calls is very
    likely the "correct arithmetic, invisible method" failure this system
    prompt guards against directly — a script that jumps straight from
    equation to equation with no word ever said about multiplying,
    eliminating, substituting, or testing. This can't tell whether any one
    specific step is missing its label (that would need real parsing of
    which line follows which), so it only flags the aggregate case: a
    substantial derivation where labeled make_step() calls are a small
    minority of all stacked lines. A handful of pure-arithmetic follow-up
    lines (make_step("", ...), evaluating a sum, simplifying a fraction)
    are expected to stay unlabeled per the system prompt, so the bar is a
    ratio, not "every line must have one." Labels only count if built via
    make_step(...), the required helper — a hand-built MathTex with a
    manual \\text{{}} prefix doesn't satisfy STRUCTURE's "only way to
    create" rule for algebra-mode lines, so it isn't credited here either."""
    facts_raw = _extract_facts_block(full_text)
    if facts_raw is None:
        return []
    try:
        facts = json.loads(facts_raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(facts, dict) or facts.get("mode") != "algebra":
        return []

    stacked_lines = len(re.findall(r"next_to\([^)]*DOWN[^)]*aligned_edge\s*=\s*LEFT", script))
    total_steps = len(re.findall(r"make_step\(", script))
    empty_label_steps = len(re.findall(r"""make_step\(\s*["']["']""", script))
    labeled_lines = max(total_steps - empty_label_steps, 0)

    # Only worth flagging once there's an actual derivation of some length;
    # a 2-3 line script has little room for method narration anyway.
    if stacked_lines < 5:
        return []

    if total_steps == 0:
        return [
            "This algebra-mode script has stacked derivation lines but never calls "
            "make_step(...) — every algebra-mode line must be built with make_step("
            "label, math_expr, color) per STRUCTURE, not a hand-built MathTex, so "
            "labeling can't be skipped by construction."
        ]

    if labeled_lines < max(2, stacked_lines * 0.35):
        return [
            f"This algebra-mode script has roughly {stacked_lines} stacked derivation "
            f"lines but only {labeled_lines} make_step(...) calls with a real label "
            f"out of {total_steps} total. That reads as bare symbol manipulation with "
            f"the method left invisible — a teacher watching can verify the arithmetic "
            f"but can't tell what's being done or why (multiplying an equation, "
            f"eliminating a variable, substituting back, testing a condition). Give "
            f"each line that performs a named operation a real label string in its "
            f"make_step(...) call — see the ANIMATIONS rule on step labeling."
        ]
    return []


def _check_caption_labeling(full_text: str, script: str) -> list[str]:
    """Heuristic tripwire for mode "circle"/"diagram"/"geometry" only — the
    RIGHT-zone counterpart to _check_step_labeling. make_caption accepts
    (label, math_expr, color) tuples specifically so a derivation line can
    carry its own prose explanation, and STRUCTURE documents label="" as
    valid — but only for an occasional standalone line with nothing new to
    explain, not as a way to skip narrating an entire derivation. A script
    that passes label="" on every math line in a multi-line RIGHT-zone
    derivation (grouping terms, substituting h/k/r, simplifying signs)
    renders as a bare stack of equations with the method left invisible —
    the same "correct arithmetic, invisible method" failure
    _check_step_labeling already guards against for mode "algebra", just
    reached through make_caption instead of make_step. This can't tell
    whether any one specific line is missing its label, so like
    _check_step_labeling it only flags the aggregate case: a real
    derivation (3+ math lines) where labeled lines are a small minority."""
    facts_raw = _extract_facts_block(full_text)
    if facts_raw is None:
        return []
    try:
        facts = json.loads(facts_raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(facts, dict) or facts.get("mode") not in ("circle", "diagram", "geometry"):
        return []

    # Matches every (label, math_expr, color) tuple inside any make_caption(...)
    # call in the script — the negative-lookahead group lets a quoted string
    # contain anything except its own quote character, which is enough for
    # the plain prose/LaTeX strings these tuples actually hold.
    math_tuples = re.findall(
        r'\(\s*(["\'])((?:(?!\1).)*)\1\s*,\s*(["\'])((?:(?!\3).)*)\3\s*,\s*\w+\s*\)',
        script, re.DOTALL,
    )
    total_math_lines = len(math_tuples)

    # A line or two of pure math (e.g. a quick boxed restatement right
    # after the preceding line already explained it) is the documented
    # exception in STRUCTURE — not worth flagging on its own.
    if total_math_lines < 3:
        return []

    labeled_lines = sum(1 for _, label, _, _ in math_tuples if label.strip())

    if labeled_lines < max(1, total_math_lines * 0.5):
        return [
            f"This script's make_caption(...) calls include {total_math_lines} "
            f"(label, math_expr, color) lines but only {labeled_lines} have a "
            f'real prose label — the rest pass label="" per STRUCTURE\'s '
            f"documented exception for an occasional standalone line, but this "
            f"many empty labels in a row reads as a bare stack of equations "
            f"with no explanation of what's being done or why (e.g. completing "
            f"the square, substituting h/k/r, simplifying signs) — the same "
            f"'invisible method' failure ANIMATIONS already bans for mode "
            f'"algebra". Give each derivation line a real prose label — e.g. '
            f'("By the Pythagorean Theorem", "(x-h)^2+(y-k)^2=r^2", WHITE), '
            f'("Substitute h, k, r", "(x-2)^2+(y-(-1))^2=5^2", WHITE) — the '
            f"same way a make_step label narrates an algebra-mode derivation."
        ]
    return []


def _check_label_carets(full_text: str, script: str) -> list[str]:
    """Mode-agnostic (runs for every mode, unlike most other checks here,
    since the underlying mistake — a caret typed into prose — is exactly as
    wrong in mode "algebra"'s make_step labels as it is in mode
    "circle"/"diagram"/"geometry"'s make_caption labels). STRUCTURE already
    bans a caret inside any Text() call, but that wording only ever named
    "inside a Text() call" literally, and neither a make_step label nor a
    make_caption label is textually inside a Text(...) call in the script's
    own source — make_step's label reaches Text() internally, and (before
    the make_caption rewrite this check exists to guard against a
    regression of) a make_caption label used to reach LaTeX \\text{{}}
    instead. Either way it renders as prose, not math, so a caret in it
    shows up as a literal "^" character on screen rather than an exponent —
    this is the exact, actually-shipped failure ("Simplify signs and
    calculate r^2" rendered with a literal caret) that motivated adding
    this as its own deterministic check rather than trusting prose alone to
    keep the model from writing "r^2" into a label a second time."""
    issues = []

    for call in re.finditer(r'make_step\(\s*(["\'])(.*?)\1', script, re.DOTALL):
        label = call.group(2)
        if "^" in label:
            issues.append(
                f'make_step("{label}", ...) has a caret (^) inside its label '
                f'string. A make_step label is prose, not math — it renders as '
                f'plain Text(), so a caret shows up as a literal "^" character '
                f'instead of an exponent. Spell it out in words instead (e.g. '
                f'"calculate r squared", never "calculate r^2") — the actual '
                f'exponent belongs in the math_expr argument, in real MathTex '
                f'notation, not in the label.'
            )

    # Same (label, math_expr, color) tuple shape _check_caption_labeling
    # looks for, but scoped to text that's actually inside a make_caption(
    # ...) call span — the tuple shape (str, str, word) is textually
    # identical to a make_step(label, expr, color) call's own arguments,
    # so scanning the whole script for that shape (as _check_caption_
    # labeling does, safely, since it only ever runs for modes that never
    # use make_step) would double-flag a make_step label here, since this
    # check runs for every mode including "algebra".
    tuple_re = re.compile(
        r'\(\s*(["\'])((?:(?!\1).)*)\1\s*,\s*(["\'])((?:(?!\3).)*)\3\s*,\s*\w+\s*\)',
        re.DOTALL,
    )
    for m in re.finditer(r"make_caption\(", script):
        open_idx = m.end() - 1  # index of the call's opening "("
        depth = 0
        i = open_idx
        in_quote = None
        close_idx = None
        while i < len(script):
            ch = script[i]
            if in_quote:
                if ch == in_quote and script[i - 1] != "\\":
                    in_quote = None
            elif ch in ("'", '"'):
                in_quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    close_idx = i
                    break
            i += 1
        if close_idx is None:
            continue
        call_span = script[open_idx:close_idx + 1]
        for _, label, _, _ in tuple_re.findall(call_span):
            if label.strip() and "^" in label:
                issues.append(
                    f'A make_caption(...) line has a caret (^) inside its label '
                    f'string ("{label}"). A make_caption label renders as its '
                    f'own plain Text() line, not math, so a caret shows up as a '
                    f'literal "^" character instead of an exponent. Spell it out '
                    f'in words instead (e.g. "calculate r squared", never '
                    f'"calculate r^2") — the actual exponent belongs in the '
                    f'math_expr argument, in real MathTex notation.'
                )
    return issues


def _check_title_underline(script: str) -> list[str]:
    """Cheap, deterministic, mode-agnostic check: every scene requires a
    title and its underline per STRUCTURE, but that's previously only ever
    been enforced by prose the model has to keep re-noticing across an
    increasingly long prompt. This never relies on attention — it just
    greps for the calls and confirms the underline actually gets drawn,
    not merely constructed and left out of every self.play()."""
    if "make_title(" not in script:
        return [
            "This script never calls make_title(...) — every scene must open with "
            "a title built via make_title(), per STRUCTURE."
        ]
    underline_vars = re.findall(r"(\w+)\s*=\s*make_underline\(", script)
    if not underline_vars:
        return [
            "This script calls make_title(...) but never calls make_underline(...) "
            "to go with it — every title needs its underline, built via "
            "make_underline(title)."
        ]
    if not any(f"Create({var}" in script for var in underline_vars):
        return [
            f"make_underline(...) is called (assigned to '{underline_vars[0]}') but "
            f"that result is never passed into a Create(...) call anywhere in the "
            f"script, so the underline is built but never actually drawn. Add "
            f"Create({underline_vars[0]}) to the same self.play() that writes the "
            f"title."
        ]
    return []


def _check_helper_repositioning(script: str) -> list[str]:
    """make_title(...), make_axes(...), make_right_heading(...), and
    make_caption(...) already position themselves safely on their own —
    make_title anchors under the y-ceiling with to_edge(UP), make_axes
    centers itself in the LEFT zone with move_to(...), and
    make_right_heading/make_caption both center themselves in the RIGHT
    zone with move_to(...). None of that self-positioning survives a
    script that calls .shift(...), .move_to(...), or .to_edge(...) again
    on the variable one of these was assigned to — a second positioning
    call doesn't compose safely with the first, it just moves the object
    somewhere else with no guarantee left standing. This is exactly what
    let a heading get pushed above the title's y-ceiling
    (heading.to_edge(RIGHT, buff=0.7).shift(UP * 1.5)) and axes get
    pushed off the left edge of the frame (axes.shift(LEFT * 3.0 +
    DOWN * 0.5), stacked on top of make_axes' own internal
    move_to([-3.25, -0.5, 0])) in an actual generated script — both
    helpers had already done their job correctly, and the script threw
    that away by moving the result again. Checked here the same
    deterministic way _check_title_underline checks a construction step,
    instead of relying on prose alone to keep a model from ever adding a
    "helpful" extra positioning call."""
    protected = {
        "make_title": "make_title(...) already calls .to_edge(UP) internally to sit under the y-ceiling",
        "make_axes": "make_axes(...) already calls .move_to(...) internally to center itself in the LEFT zone",
        "make_right_heading": "make_right_heading(...) already calls .move_to(...) internally to center itself in the RIGHT zone",
        "make_caption": "make_caption(...) already calls .move_to(...) internally to center itself in the RIGHT zone",
    }
    offenders = []
    for var, helper in re.findall(
        r"(\w+)\s*=\s*(make_title|make_axes|make_right_heading|make_caption)\(", script
    ):
        if re.search(rf"\b{re.escape(var)}\.(shift|move_to|to_edge)\(", script):
            offenders.append(
                f'{var} = {helper}(...) is repositioned afterward with a '
                f'.shift()/.move_to()/.to_edge() call — {protected[helper]}, so '
                f'adding another positioning call on top overrides that safe '
                f'position with an arbitrary one and can push it off-frame or into '
                f'another zone. Remove the extra positioning call on {var} entirely '
                f'and let {helper}(...) place it.'
            )
    return offenders


def _check_circle_requirement(script: str) -> list[str]:
    """A script that states a circle's center and/or radius but never draws
    the circle itself is a content failure, not a style nitpick — a
    visualization engine outputting pure text for a circle topic has missed
    the point. This checks the script's own content for the signature of a
    circle-equation topic (the standard form, or an explicit Center/Radius
    readout) and requires an actual make_circle(...) call whenever that
    signature is present, regardless of how the model phrased or branched
    the rest of the script. This is what makes the LAYOUT RULES requirement
    above enforceable instead of just requested."""
    has_circle_signature = (
        "(x - h)^2" in script
        or "(x-h)^2" in script
        or "x - h)^{2}" in script
        or ("Center" in script and "Radius" in script)
        or ("h, k" in script and "= r" in script)
    )
    if has_circle_signature and "make_circle(" not in script:
        return [
            "This script identifies a circle's center and/or radius but never calls "
            "make_circle(axes, h, k, r, color) to draw the actual circle — a circle "
            "topic requires the diagram, not just the algebra and the final numbers. "
            "The LEFT zone must contain make_axes(...) followed by make_circle(...) "
            "using the exact h, k, r values shown in the final answer. Move any "
            "algebraic derivation to the RIGHT zone as sequential steps instead."
        ]
    return []


def _check_fused_derivation_steps(full_text: str, script: str) -> list[str]:
    """Mode "algebra" only. A make_step whose math_expr chains a formula, a
    substitution, and an evaluated result together (more than one "=" sign,
    or an implies/arrow followed by another "=") reads as a finished
    answer copied onto the screen, not a lesson a student can follow one
    line at a time — even though a fused line like that still passes the
    labeled-step ratio check in _check_step_labeling on its own, since it
    counts as exactly one labeled make_step call regardless of how many
    operations got packed into its expression. This is what catches a
    quartile/formula-style line like
    "P_{Q1}=2.75 \\implies Q_1=8+0.75(10-8)=9.5" landing as a single
    row instead of being split into the formula, the substitution, and the
    evaluated result as three separate labeled lines."""
    facts_raw = _extract_facts_block(full_text)
    if facts_raw is None:
        return []
    try:
        facts = json.loads(facts_raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(facts, dict) or facts.get("mode") != "algebra":
        return []

    issues = []
    for call in re.finditer(r'make_step\(\s*(["\'])(.*?)\1\s*,\s*(["\'])(.*?)\3', script, re.DOTALL):
        label, expr = call.group(2), call.group(4)
        eq_count = expr.count("=")
        has_arrow = "\\implies" in expr or "\\Rightarrow" in expr
        if eq_count > 1 or (has_arrow and eq_count >= 1):
            issues.append(
                f'make_step("{label}", ...) packs a formula, a substitution, and '
                f'an evaluated result onto one line ({expr!r}). Split it into '
                f'separate make_step calls: one stating the formula, one showing '
                f'the values substituted in, one showing it evaluated to a number, '
                f'each with its own label.'
            )
    return issues


def _check_fused_step_labels(full_text: str, script: str) -> list[str]:
    """Mode "algebra" only. Catches three shapes of the same underlying
    failure — a make_step line that shows an equation's starting form and
    its fully combined result with the applied-but-not-yet-combined
    intermediate never shown at all:

    1. A label naming two or more operations ("Distribute 4 and
       simplify") whose math_expr is a single string. That case has
       exactly one "=" sign and no implies/arrow, so it passes
       _check_fused_derivation_steps' equals-count test cleanly — the
       fusion shows up in the label's wording, not in the expression's
       punctuation.
    2. A label naming only ONE operation that moves a term across the
       equals sign or otherwise causes terms to combine/cancel (e.g.
       "Subtract 2x from both sides"), whose math_expr is also a single
       string. This is the same failure as (1) — the applied-but-not-yet-
       combined form (e.g. "4x - 5 - 2x = 2x + 11 - 2x") gets skipped in
       favor of jumping straight to the combined result (e.g.
       "2x - 5 = 11") — it's just triggered by one verb instead of two,
       which is exactly why counting verbs alone (shape 1) isn't enough:
       "subtract"/"add" applied to both sides of an equation combines or
       cancels a like term just as surely as "distribute" does, even
       though the label only names one action. Multiplying/dividing an
       entire equation by a constant is excluded from this single-verb
       trigger — scaling every term doesn't combine anything, so
       "Multiply eq. (2) by 2" landing as one line is correct, not a
       skipped step (division is instead covered by the vertical-budget
       check's frac-line weighting and the prompt's explicit fraction-line
       rule). The single-verb trigger only fires when the label also says
       "both sides" — a strong signal the whole equation is being
       transformed, not just a term being named or restated — to keep
       this from false-flagging a restating label like "Isolate the
       variable term" that doesn't itself describe a fresh combining
       operation.
    3. A label bundling TWO DIFFERENT terms being moved across the equals
       sign under one label ("Subtract 2x and add 5 to both sides") —
       this is the shape that actually shipped and slipped past (1)'s own
       fix: a stacked list can "look" complete (2+ items passes the
       length check) while still only giving the FIRST named move its
       applied-then-combined pair and silently absorbing the second
       move's applied form into the final result — e.g.
       ["4x-5-2x=2x+11-2x", "2x-5=11", "2x=16"] never shows
       "2x-5+5=11+5" for the add-5 half. Verifying a stacked list is
       "complete enough" for an arbitrary number of bundled operations
       isn't reliable to check for after the fact, so this is caught
       structurally instead: subtract and add are never allowed in the
       same label at all, regardless of what math_expr looks like — they
       must always be two separate make_step calls, each independently
       satisfying shape (2)'s own applied-then-combined requirement. This
       check runs before, and is not satisfied by, a stacked list.

    A compound or combining label is not itself the problem for shapes (1)
    and (2) — style_header.make_step accepts math_expr as a list of
    stacked expression strings specifically so one label can legitimately
    cover an operation and the line it produces, each shown as its own
    line. So those two shapes only flag a label when math_expr is still a
    single plain string; either shape paired with a 2+-item list is
    exactly the fix and passes clean. Shape (3) is different: no list
    length fixes a bundled subtract+add label, only splitting it into two
    calls does — see (3) above."""
    facts_raw = _extract_facts_block(full_text)
    if facts_raw is None:
        return []
    try:
        facts = json.loads(facts_raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(facts, dict) or facts.get("mode") != "algebra":
        return []

    # Prefixes, not whole words, so "distributing"/"distributed" and
    # "simplifies"/"simplified" etc. all match the same stem — a label
    # naming two actions in any tense still counts as compound.
    STEP_VERB_STEMS = (
        "distribut", "expand", "multipl", "simplif", "combin", "isolat",
        "solv", "substitut", "divid", "subtract", "add", "factor",
    )

    # Subset of STEP_VERB_STEMS that combines or cancels a term when
    # applied to an equation, as opposed to e.g. "multiply"/"divide" (scale
    # every term, nothing combines) or "isolat"/"solv" (often just restate
    # or summarize rather than perform a fresh combining operation). A
    # label naming just one of these, applied to "both sides", is enough
    # on its own to require the stacked-list treatment — see docstring.
    COMBINING_VERB_STEMS = ("distribut", "subtract", "add", "combin")

    def _verb_stems(label_text):
        words = re.findall(r"[A-Za-z]+", label_text.lower())
        found = []
        for word in words:
            for stem in STEP_VERB_STEMS:
                if word.startswith(stem) and stem not in found:
                    found.append(stem)
                    break
        return found

    def _list_item_count(text, open_idx):
        # text[open_idx] is '[' or '('. Scans to the matching close,
        # ignoring bracket characters that fall inside a quoted string, and
        # counts the quoted string literals found inside — that count is
        # how many stacked expression lines this make_step call actually
        # passes as math_expr.
        open_char = text[open_idx]
        close_char = "]" if open_char == "[" else ")"
        depth = 0
        i = open_idx
        in_quote = None
        while i < len(text):
            ch = text[i]
            if in_quote:
                if ch == in_quote and text[i - 1] != "\\":
                    in_quote = None
            elif ch in ("'", '"'):
                in_quote = ch
            elif ch == open_char:
                depth += 1
            elif ch == close_char:
                depth -= 1
                if depth == 0:
                    inner = text[open_idx:i + 1]
                    return len(re.findall(r"""["'][^"']*["']""", inner))
            i += 1
        return 0

    issues = []
    for call in re.finditer(r'make_step\(\s*(["\'])(.*?)\1', script, re.DOTALL):
        label = call.group(2)
        found = _verb_stems(label)
        combining_found = [s for s in found if s in COMBINING_VERB_STEMS]
        both_sides = re.search(r"both sides", label, re.IGNORECASE) is not None

        rest_start = call.end()
        after = script[rest_start:rest_start + 20]
        list_match = re.match(r"\s*,\s*([\[\(])", after)
        has_stacked_list = False
        if list_match:
            open_idx = rest_start + list_match.start(1)
            if _list_item_count(script, open_idx) >= 2:
                has_stacked_list = True

        # Bundled transposition: two DIFFERENT terms each being moved across
        # the equals sign ("subtract 2x AND add 5") checked first and
        # BEFORE the stacked-list exemption below, because this is the one
        # shape where a stacked list doesn't actually fix anything — a
        # label naming two separate moves can pass a 3-item list that gives
        # the first move its applied-then-combined pair and silently
        # collapses the second move's applied form into the final result
        # (see docstring). The fix isn't "add another list item," it's
        # "this was never one step" — so this is flagged regardless of
        # what math_expr looks like.
        if "subtract" in found and "add" in found:
            issues.append(
                f'make_step("{label}", ...) bundles two different terms being '
                f'moved across the equals sign (subtract + add) into one label. '
                f'Even with math_expr passed as a stacked list, this shape lets '
                f'one move get its applied-then-combined pair shown while the '
                f'other move\'s applied form is silently skipped on the way to '
                f'the final result (e.g. "Subtract 2x and add 5 to both sides" '
                f'showing 4x-5-2x=2x+11-2x -> 2x-5=11 -> 2x=16, with the '
                f'add-5 operation\'s own "2x - 5 + 5 = 11 + 5" line never shown). '
                f'Split this into two separate make_step calls, one per term '
                f'moved, each independently showing its own applied-then-'
                f'combined pair — e.g. make_step("Subtract 2x from both sides", '
                f'["4x - 5 - 2x = 2x + 11 - 2x", "2x - 5 = 11"], WHITE) followed '
                f'by its own make_step("Add 5 to both sides", '
                f'["2x - 5 + 5 = 11 + 5", "2x = 16"], WHITE).'
            )
            continue

        is_multi_verb = len(found) >= 2
        is_single_combining_verb = len(found) == 1 and len(combining_found) == 1 and both_sides
        if not (is_multi_verb or is_single_combining_verb):
            continue

        if has_stacked_list:
            continue

        if is_multi_verb:
            issues.append(
                f'make_step("{label}", ...) names {len(found)} separate operations '
                f'in one label ({" + ".join(found)}) but passes math_expr as a single '
                f'expression — this is exactly the shape that lets a step show its '
                f'starting form and its final combined result while skipping the line '
                f'in between (e.g. "4(x-2)+3=2x+11" jumping straight to '
                f'"4x-5=2x+11" with "4x-8+3=2x+11" never shown). Pass math_expr as a '
                f'list of the stacked intermediate and final expressions instead — '
                f'e.g. make_step("{label}", ["4x - 8 + 3 = 2x + 11", '
                f'"4x - 5 = 2x + 11"], color) — so every operation the label names '
                f'gets its own visible line under the same shared label.'
            )
        else:
            issues.append(
                f'make_step("{label}", ...) names one operation applied to both '
                f'sides of the equation ({combining_found[0]}) but passes math_expr '
                f'as a single expression. Applying that operation to both sides '
                f'combines or cancels a like term — the same shape as distributing '
                f'or dividing — so it still needs its own applied-but-not-yet-'
                f'combined line before the combined result, even though only one '
                f'verb is named (e.g. going from "4x - 5 = 2x + 11" straight to '
                f'"2x - 5 = 11" skips the "4x - 5 - 2x = 2x + 11 - 2x" line in '
                f'between just as much as skipping straight from "4x = 24" to '
                f'"x = 6" would skip the fraction line). Pass math_expr as a list '
                f'of the stacked applied-form and combined-result expressions '
                f'instead — e.g. make_step("{label}", '
                f'["4x - 5 - 2x = 2x + 11 - 2x", "2x - 5 = 11"], color).'
            )
    return issues


def _check_algebra_hand_built_lines(full_text: str, script: str) -> list[str]:
    """Mode "algebra" only. BANNED already forbids building a column line
    by hand instead of through make_step(...), covering every line placed
    in either column — not only lines that solve for something, but also
    an opening "state the given data" or dataset line, since that wording
    was tightened specifically because a model could otherwise read the
    rule as covering only "derivation" lines. This is what enforces it
    deterministically: a hand-built Text()/MathTex() line positioned like
    a real column line renders identically to a make_step(...) line right
    up until it runs wide, because make_step is the only helper that
    auto-caps a line's width (see style_header.make_step). A wide,
    uncapped context line at the top of column 1 is exactly what pushes
    column 2's anchor — next_to(col1_group, RIGHT, ...) — far enough right
    that even width-capped column-2 lines land past the frame edge, which
    is the same overflow LAYOUT RULES' column-gap rule already exists to
    prevent from the other direction. Checked here the same deterministic
    way _check_title_underline checks a construction step rather than
    trusting prose alone."""
    facts_raw = _extract_facts_block(full_text)
    if facts_raw is None:
        return []
    try:
        facts = json.loads(facts_raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(facts, dict) or facts.get("mode") != "algebra":
        return []

    make_step_vars = set(re.findall(r"(\w+)\s*=\s*make_step\(", script))
    offenders = []
    for var in re.findall(r"(\w+)\s*=\s*(?:Text|MathTex)\(", script):
        if var in make_step_vars:
            continue
        # The closing "Therefore" sentence is the one documented exception
        # (LAYOUT RULES) and stays hand-built by design — excluded by name
        # rather than flagged as a false positive.
        if "final" in var.lower() or "therefore" in var.lower():
            continue
        if re.search(rf"\b{re.escape(var)}\.next_to\([^)]*DOWN[^)]*aligned_edge\s*=\s*LEFT", script) \
           or re.search(rf"\b{re.escape(var)}\.to_edge\(\s*LEFT", script):
            offenders.append(var)

    if offenders:
        return [
            f'These lines are built directly with Text(...)/MathTex(...) and then '
            f'positioned as a column line — {", ".join(sorted(set(offenders)))} — '
            f'instead of through make_step(label, math_expr, color), the only '
            f'helper that keeps a line inside the frame automatically at any '
            f'length. Rebuild each one as a make_step(...) call (label="" is fine '
            f'for a line with no separate explanation) so its width is capped the '
            f'same way every other column line already is.'
        ]
    return []


def _check_square_demo_transform(full_text: str, script: str) -> list[str]:
    """Mode "geometry" only. ANIMATIONS requires a topic proving one area
    equals the sum of two others (the Pythagorean theorem being the
    standing example) to animate that relationship with
    TransformFromCopy(...), not leave three static squares sitting next to
    each other as the final state. A script that builds three squares via
    make_square_on_segment(...) but never calls TransformFromCopy(...) at
    least twice has skipped the demonstration itself, not just its
    styling. Checked the same deterministic way _check_circle_requirement
    checks for a missing make_circle(...) call, instead of trusting a
    single paragraph of prose to keep producing the same animation every
    time."""
    facts_raw = _extract_facts_block(full_text)
    if facts_raw is None:
        return []
    try:
        facts = json.loads(facts_raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(facts, dict) or facts.get("mode") != "geometry":
        return []

    if len(re.findall(r"make_square_on_segment\(", script)) < 3:
        return []

    if len(re.findall(r"TransformFromCopy\(", script)) < 2:
        return [
            "This geometry-mode script builds three squares with "
            "make_square_on_segment(...) (an area-proof topic) but never calls "
            "TransformFromCopy(...) at least twice to visibly move copies of the "
            "two leg squares toward the hypotenuse square's position. Three static "
            "squares only assert the relationship — animate it per the ANIMATIONS "
            "rule on area demonstrations, timed with the numeric equation revealing "
            "in the RIGHT zone."
        ]
    return []