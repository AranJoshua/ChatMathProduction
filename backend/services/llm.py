"""
API orchestration only: calling Gemini, retrying on transient failures, and
running the correction loop using the checks in checks.py. The prompt text
lives in prompt.py, the make_* style header lives in style_header.py, and
the checks live in checks.py — this file wires them together and holds the
per-conversation history, nothing else.
"""

import os
import time
import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError

from google.genai.errors import ServerError
from google import genai
from google.genai import types
from dotenv import load_dotenv
import httpx

from services.collision_check import check_script_for_overlaps
from services.prompt import SYSTEM_PROMPT
from services.style_header import STYLE_HEADER
from services.checks import (
    _extract_manim_block,
    _find_close_tag,
    _check_circle_requirement,
    _check_facts_consistency,
    _check_left_zone_mode,
    _check_algebra_vertical_budget,
    _check_step_labeling,
    _check_caption_labeling,
    _check_label_carets,
    _check_title_underline,
    _check_helper_repositioning,
    _check_fused_derivation_steps,
    _check_fused_step_labels,
    _check_algebra_hand_built_lines,
    _check_square_demo_transform,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("llm")

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# In-memory conversation store keyed by conversation_id
_histories: dict[str, list[dict]] = {}

# --- Tunables, all overridable without touching code -----------------------

# The SDK's own http_options timeout is known to be silently ignored in
# several open google-genai issues (#911, #1893, #4031) — the socket just
# stalls regardless of what's configured there. So the timeout here is
# enforced from this side: the blocking call runs in a worker thread and
# future.result(timeout=...) gives up on waiting for it, whether or not the
# underlying request ever actually returns. This does not cancel the
# in-flight request or spend an extra one — it just stops waiting on a call
# that's already going nowhere, and lets the retry loop treat that as a
# normal transient failure.
# 90s was too tight: a real logged run for this prompt completed in ~105s
# (the 200 OK came back 15s after the client-side timeout had already given
# up on it and moved on to a wasted duplicate retry). 180s gives that call
# real headroom to finish instead of getting killed right before it lands.
GEMINI_TIMEOUT_SECONDS = int(os.getenv("GEMINI_TIMEOUT_SECONDS", "180"))

# gemini-3.5-flash does an internal reasoning pass before writing output.
# This prompt is unusually constraint-dense (four layout modes, the
# LEFT/RIGHT split, six-line column threshold, make_step fusion, axis
# proximity, frame bounds, grid alignment), which is exactly the shape of
# task that pushes a "medium"-effort model into a long reasoning pass before
# it starts writing. Since there's already a deterministic correction loop
# downstream to catch mistakes, the model doesn't need to spend a large
# reasoning budget trying to get everything perfect zero-shot. Kept as an
# env var specifically so this can be raised again without a code change if
# the correction-pass rate (see the log lines below) climbs noticeably after
# switching to "low".
GEMINI_THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "low")

# Every turn used to append the full model output (facts JSON + entire
# manim script) to history forever, so a long session resent more tokens
# than the last on top of the already-large system prompt, every call
# slower than the one before. This caps how many past exchanges get resent.
# One "exchange" is one user turn + one model turn, i.e. 2 entries in the
# stored list.
HISTORY_MAX_TURNS = int(os.getenv("HISTORY_MAX_TURNS", "3"))

# The correction step used to run exactly once, whether or not the fix
# actually worked, and — worse — a script that failed a cheap static check
# never got the render-based collision check run on it at all that pass,
# static and collision checks being mutually exclusive per attempt. A
# corrected script could come back with a syntax error, a still-hand-built
# column line, or a fresh overlap the correction itself introduced, and it
# would be accepted as final anyway with nothing re-verifying it. This is
# what turns validation into a loop: every candidate, initial or corrected,
# runs the full check pipeline, and only a script that comes back clean (or
# the pipeline running out of attempts) ends the loop. Two extra rounds
# (three total generations) is enough to absorb most convergence failures
# without letting a stubborn topic retry forever — raise this if a
# particular topic shape keeps needing more.
MAX_CORRECTION_PASSES = int(os.getenv("MAX_CORRECTION_PASSES", "2"))

_executor = ThreadPoolExecutor(max_workers=4)


def _generation_config() -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level=GEMINI_THINKING_LEVEL),
    )


# Gemini no longer generates this block. It's fixed and identical on every
# request, so asking the model to reproduce it as output tokens each time
# only adds generation time and gives it 200+ extra lines to typo. This
# gets attached once, here, to whatever Visualization class body the
# model actually writes.
_SCRIPT_PREAMBLE = "from manim import *\nimport numpy as np\n" + STYLE_HEADER + "\n\n"


def _assemble_full_script(manim_body: str) -> str:
    """Turns the Visualization-class-only body Gemini now writes into a
    complete, runnable script by prepending the imports and every make_*
    helper. Used before rendering (check or final) and before handing the
    script back to the caller — never before running the static text
    checks in checks.py, which need to see only what Gemini actually
    wrote so a check can't accidentally match text living inside the
    preamble itself."""
    return _SCRIPT_PREAMBLE + manim_body


def _cap_history(entries: list[dict]) -> list[dict]:
    """Keeps only the last HISTORY_MAX_TURNS exchanges (2 entries each).
    Applied on read, not on write, so nothing already stored is lost if
    the cap is raised later — only what actually gets sent to Gemini is
    trimmed."""
    max_entries = HISTORY_MAX_TURNS * 2
    if len(entries) <= max_entries:
        return entries
    return entries[-max_entries:]


def _syntax_issues(manim_script: str) -> list[str]:
    """None of the regex-based checks in checks.py require the script to
    actually compile — they scan its text regardless of whether it's valid
    Python. That's how a script with an unbalanced parenthesis or a
    dropped comma from a long, deeply nested generation could previously
    pass every static check, only crash several steps later inside the
    render subprocess, and — if that crash happened on the one and only
    correction attempt — get handed back as the final script anyway with
    nothing catching it. Checked first, directly, and cheaply (no
    subprocess needed), before any regex-based check runs."""
    try:
        compile(_assemble_full_script(manim_script), "<candidate>", "exec")
    except SyntaxError as e:
        return [
            f"The script has invalid Python syntax: {e.msg} at line {e.lineno}, "
            f"column {e.offset}. Fix the syntax error without changing anything "
            f"else about the script's content or structure."
        ]
    return []


def _validate_script(full_text: str, manim_script: str) -> list[str]:
    """Runs every check, cheapest first, on whichever candidate script is
    passed in — the initial generation or any corrected one. Returns the
    report lines to send back for another correction pass, or an empty
    list once the script is clean. This is the function the correction
    loop below calls after every single generation, which is what makes a
    corrected script's overlaps, syntax, and rule violations something
    that actually gets re-checked instead of assumed fixed."""
    syntax_issues = _syntax_issues(manim_script)
    if syntax_issues:
        return syntax_issues

    static_issues = (
        _check_circle_requirement(manim_script)
        + _check_title_underline(manim_script)
        + _check_helper_repositioning(manim_script)
        + _check_facts_consistency(full_text, manim_script)
        + _check_left_zone_mode(full_text, manim_script)
        + _check_algebra_vertical_budget(full_text, manim_script)
        + _check_step_labeling(full_text, manim_script)
        + _check_caption_labeling(full_text, manim_script)
        + _check_label_carets(full_text, manim_script)
        + _check_fused_derivation_steps(full_text, manim_script)
        + _check_fused_step_labels(full_text, manim_script)
        + _check_algebra_hand_built_lines(full_text, manim_script)
        + _check_square_demo_transform(full_text, manim_script)
    )
    if static_issues:
        return [f'- {issue}' for issue in static_issues]

    # Every static check is a plain text scan and costs nothing to run, so
    # they all run before any render is attempted. Only once the script is
    # clean on every static check is a render actually worth paying for.
    collisions = check_script_for_overlaps(_assemble_full_script(manim_script))
    errors = [c for c in collisions if c.get("type") == "error"]
    if errors:
        return [f'- Script crashed on render: {e["detail"]}' for e in errors[:2]]

    report_lines = []
    report_lines += [
        f'- "{c["a"]}" overlaps "{c["b"]}" (boxes {c["a_box"]} and {c["b_box"]})'
        for c in collisions if c.get("type") == "overlap"
    ][:6]
    report_lines += [
        f'- "{c["element"]}" is {c["detail"]} (center {c["center"]})'
        for c in collisions if c.get("type") == "axis_violation"
    ][:6]
    report_lines += [
        f'- "{c["element"]}" {c["detail"]}'
        for c in collisions if c.get("type") == "frame_overflow"
    ][:6]
    report_lines += [
        f'- "{c["element"]}": {c["detail"]}'
        for c in collisions if c.get("type") == "grid_misalignment"
    ][:4]
    return report_lines


def _call_gemini(contents: list[dict], max_retries: int = 4, label: str = "call") -> str:
    """Returns the response text directly. Network-level failures (server
    overload, dropped connection, or this call blowing past
    GEMINI_TIMEOUT_SECONDS) get retried with backoff, since those are
    transient. A blocked or empty candidate is not transient — retrying the
    identical request will not change a safety filter's decision, so that
    case raises immediately instead of burning the retry budget.

    `label` is only for logging (e.g. "initial" vs "correction_1") so a
    stuck run can be diagnosed from the log instead of a blank terminal."""
    last_error = None
    for attempt in range(max_retries):
        start = time.monotonic()
        future = _executor.submit(
            client.models.generate_content,
            model="gemini-3.5-flash",
            contents=contents,
            config=_generation_config(),
        )
        try:
            response = future.result(timeout=GEMINI_TIMEOUT_SECONDS)
            elapsed = time.monotonic() - start
            text = getattr(response, "text", None)
            if not text:
                logger.info(f"[{label}] attempt {attempt + 1}/{max_retries} returned no text after {elapsed:.1f}s")
                raise ValueError("Gemini returned no usable text for this request (likely blocked or an empty candidate).")
            logger.info(f"[{label}] attempt {attempt + 1}/{max_retries} succeeded in {elapsed:.1f}s")
            return text
        except FutureTimeoutError as e:
            elapsed = time.monotonic() - start
            last_error = e
            logger.warning(f"[{label}] attempt {attempt + 1}/{max_retries} timed out after {elapsed:.1f}s (limit {GEMINI_TIMEOUT_SECONDS}s)")
            # The stalled call is left to finish or die on its own in the
            # background thread; the pool has spare workers so this doesn't
            # block the next attempt from starting.
            if attempt == max_retries - 1:
                raise TimeoutError(
                    f"Gemini did not respond within {GEMINI_TIMEOUT_SECONDS}s "
                    f"after {max_retries} attempts."
                ) from e
        except (ServerError, httpx.RemoteProtocolError, httpx.ConnectError, httpx.ReadTimeout) as e:
            elapsed = time.monotonic() - start
            last_error = e
            logger.warning(f"[{label}] attempt {attempt + 1}/{max_retries} failed after {elapsed:.1f}s: {e}")
            if attempt == max_retries - 1:
                raise
        wait_time = 2 ** attempt
        logger.info(f"[{label}] retrying in {wait_time}s")
        time.sleep(wait_time)
    raise last_error


def get_llm_response(message: str, conversation_id: str | None = None) -> dict:
    raw_history = _histories.get(conversation_id, []) if conversation_id else []
    history = _cap_history(raw_history)

    contents = [
        {"role": "user", "parts": [{"text": SYSTEM_PROMPT}]},
        {"role": "model", "parts": [{"text": "Understood. I will respond only with a <facts>...</facts> JSON block immediately followed by a <manim>...</manim> block containing a valid Manim CE 0.20.1 Python script."}]},
    ]
    for turn in history:
        contents.append({"role": turn["role"], "parts": [{"text": turn["text"]}]})
    contents.append({"role": "user", "parts": [{"text": message}]})

    full_text = _call_gemini(contents, label="initial")
    manim_script = _extract_manim_block(full_text)

    if manim_script:
        conversation = contents
        pass_num = 0
        report_lines = _validate_script(full_text, manim_script)

        while report_lines and pass_num < MAX_CORRECTION_PASSES:
            pass_num += 1
            logger.info(f"correction pass {pass_num}/{MAX_CORRECTION_PASSES}: {len(report_lines)} issue(s)")
            correction_msg = (
                "The script you produced has measured or detected problems, not "
                "guessed ones:\n" + "\n".join(report_lines) +
                "\n\nReturn the full corrected response in the same "
                "<facts>...</facts><manim>...</manim> format, fixing only the specific "
                "problems listed above. Keep following every rule in the original "
                "system prompt while fixing these. Your <manim> block must still "
                "start directly with class Visualization(Scene): — do not add back "
                "the imports or the make_* helper definitions."
            )
            conversation = conversation + [
                {"role": "model", "parts": [{"text": full_text}]},
                {"role": "user", "parts": [{"text": correction_msg}]},
            ]
            retry_text = _call_gemini(conversation, label=f"correction_{pass_num}")
            retry_script = _extract_manim_block(retry_text)
            if not retry_script:
                logger.warning(f"correction pass {pass_num} produced no extractable <manim> block; stopping")
                break
            manim_script = retry_script
            full_text = retry_text
            report_lines = _validate_script(full_text, manim_script)

        if report_lines:
            logger.warning(
                f"script still has {len(report_lines)} issue(s) after "
                f"{pass_num} correction pass(es); returning best effort"
            )
        else:
            logger.info(f"script clean after {pass_num} correction pass(es)")

    reply = full_text
    if manim_script:
        # Strip both the <facts> block and the <manim> block out of what's
        # shown to the teacher — whichever of the two appears first in the
        # text is where stripping starts, so this holds even if a
        # correction pass reorders or drops one of them unexpectedly.
        tag_starts = [i for i in (full_text.find("<facts>"), full_text.find("<manim>")) if i != -1]
        if tag_starts:
            start_idx = min(tag_starts)
            match = _find_close_tag(full_text, full_text.rindex("<manim>") + len("<manim>"))
            end_idx = (full_text.rindex("<manim>") + len("<manim>") + match.end()) if match else len(full_text)
            reply = (full_text[:start_idx] + full_text[end_idx:]).strip()

    if conversation_id:
        if conversation_id not in _histories:
            _histories[conversation_id] = []
        _histories[conversation_id].append({"role": "user", "text": message})
        _histories[conversation_id].append({"role": "model", "text": full_text})

    return {
        "reply": reply,
        "manim_script": _assemble_full_script(manim_script) if manim_script else None
    }