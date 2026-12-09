# --- Standard Library Imports ---
import bisect
import difflib
import hashlib
import json
import logging
import math
import multiprocessing
import os
import queue
import re
import select
import shutil
import sys
import tempfile
import threading

# --- Third-Party Imports ---
import tkinter as tk
import tkinter.font as tkfont
import traceback
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib.resources import files
from io import BytesIO
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from multiprocessing.synchronize import Event as ProcessEvent
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Any, Callable, Literal, Optional, Protocol, cast
from urllib.parse import quote
from urllib.request import Request, urlopen

import ttkbootstrap as tb
from platformdirs import user_config_dir
from tkinterdnd2 import DND_FILES, TkinterDnD

# --- Local Imports ---
from .equivalence import parse_indexed_observable_mapping, parse_observable_mapping
from .genai._strategy_base import GenAIStrategyBase
from .genai.exemplar_distillation import ExemplarDraft, distill_exemplar_description
from .genai.exemplar_ranking_worker import ExemplarRankingWorker

# Model discovery (provider-specific)
from .genai.model_discovery import (
    list_elm_models,
    list_gemini_models,
    list_ollama_models,
    list_openai_models,
)
from .genai.pyopl_generative import (
    generative_feedback,
    generative_indexed_observable_mapping,
    generative_observable_mapping,
)
from .import_model import start_import
from .model_equivalence import ModelComparisonResult, compare_models
from .pyopl_core import (
    OPLDataLexer,
    OPLDataParser,
    OPLLexer,
    OPLParser,
    linear_problem_from_opl,
)
from .pyopl_core import (
    export_model as export_opl_model,
)
from .rhetor_ide_bridge import RhetorIDEBridge
from .semantic_error import SemanticError

# Settings storage (same strategy as sample.py)
APP_NAME = "rhetor"
CONFIG_FILENAME = "settings.json"
_LIGHT_THEME = "bootstrap-light"
_DARK_THEME = "bootstrap-dark"
_EDITOR_CONTAINER_PADDING = 5
_SESSION_ARTIFACT_UNSET = object()
_MIPLIB_API = "https://api.github.com/repos/gwr3n/MIPLIB-PyOPL"
_MIPLIB_RAW = "https://raw.githubusercontent.com/gwr3n/MIPLIB-PyOPL/main/PyOPL-models/"


def _remote_exemplar_read(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "Rhetor", "Accept": "application/vnd.github+json"})
    with urlopen(request, timeout=30) as response:
        return response.read()


def _miplib_exemplars() -> list[dict[str, Any]]:
    root = json.loads(_remote_exemplar_read(f"{_MIPLIB_API}/git/trees/main"))
    tree = next((item for item in root["tree"] if item["path"] == "PyOPL-models" and item["type"] == "tree"), None)
    if tree is None:
        raise ValueError("The remote repository has no PyOPL-models folder.")
    contents = json.loads(_remote_exemplar_read(f"{_MIPLIB_API}/git/trees/{tree['sha']}?recursive=1"))
    if contents.get("truncated"):
        raise ValueError("The remote model listing is incomplete.")
    paths = {item["path"] for item in contents["tree"] if item["type"] == "blob"}
    exemplars = []
    for path in sorted(paths, key=str.casefold):
        if not path.endswith(".md") or "/" not in path:
            continue
        prefix = path[:-3]
        if f"{prefix}.mod" not in paths or f"{prefix}.dat" not in paths:
            continue
        folder, name = prefix.rsplit("/", 1)
        base = _MIPLIB_RAW + quote(prefix, safe="/")
        exemplars.append(
            {
                "name": name,
                "folders": ("Remote exemplars", "MIPLIB-PyOPL", *folder.split("/")[:-1]),
                "description_url": f"{base}.md",
                "model_url": f"{base}.mod",
                "data_url": f"{base}.dat",
            }
        )
    return exemplars


# Pillow (optional) for window icon
PILImage: Optional[Any]
PILImageTk: Optional[Any]
try:
    from PIL import Image as PILImage
    from PIL import ImageTk as PILImageTk
except ImportError:
    PILImage = None
    PILImageTk = None
    print("Pillow not found. Install it with: pip install Pillow")

# --- Syntax Highlighting Colors ---
TOKEN_COLORS = {
    "DVAR": "#56b6c2",  # Teal
    "INT": "#61afef",  # Blue
    "FLOAT": "#61afef",  # Blue
    "INT_POS": "#61afef",  # Blue (positive int)
    "FLOAT_POS": "#61afef",  # Blue (positive float)
    "BOOLEAN": "#e5c07b",  # Yellowish
    "BOOLEAN_LITERAL": "#e5c07b",  # Yellowish (literal)
    "RANGE": "#c678dd",  # Purple
    "PARAM": "#e5c07b",  # Yellowish
    "SET": "#e5c07b",  # Yellowish
    "SUBJECT_TO": "#a1c181",  # Greenish
    "MINIMIZE": "#a1c181",  # Greenish
    "MAXIMIZE": "#a1c181",  # Greenish
    "SUM": "#a1c181",  # Greenish
    "FORALL": "#c678dd",  # Purple
    "IN": "#c678dd",  # Purple
    "LE": "#e06c75",  # Reddish
    "GE": "#e06c75",  # Reddish
    "EQ": "#e06c75",  # Reddish
    "NEQ": "#e06c75",  # Reddish (not equal)
    "NUMBER": "#d19a66",  # Orange
    "NAME": "#abb2bf",  # Greyish (default text color)
    "ELLIPSIS": "#5c6370",  # Darker grey
    "DOTDOT": "#5c6370",  # Darker grey
    "DOT": "#5c6370",  # Darker grey (dot)
    "STRING_LITERAL": "#98c379",  # Light green
    "STRING": "#98c379",  # Light green (type keyword)
    "UMINUS": "#e06c75",  # Reddish (unary minus)
    "TUPLE": "#c678dd",  # Purple (tuple keyword)
    "COMMENT": "#5c6370",  # Darker grey (not a token, but for comments)
}

MAX_HIGHLIGHT_CHARS = 100_000
MAX_FOLD_SCAN_CHARS = 1_000_000
DIRTY_TAB_CHECK_DEBOUNCE_MS = 250
DIRTY_TAB_CHECK_CHARS_PER_IDLE = 64 * 1024
GENAI_MAX_PDF_PAGES = 5
GENAI_PDF_RENDER_DPI = 180
MAX_FOLD_VIEW_STATES = 100
GENAI_METHODS = (
    ("SyntAGM", "pyopl_generative"),
    ("Standard", "pyopl_standard"),
    ("Chain of Thought", "pyopl_chain_of_thought"),
    ("Tree of Thoughts", "pyopl_tree_of_thoughts"),
    ("CAFA", "pyopl_cafa"),
    ("Chain of Experts", "pyopl_chain_of_experts"),
    ("Reflexion", "pyopl_reflexion"),
)


@dataclass(frozen=True)
class _IDEPreferences:
    font_size: int
    theme: Optional[str]
    solver: Optional[str]
    verbose_llm_logs: bool
    display_solver_progress: bool
    genai_method: str


def _parse_ide_preferences(settings: dict[str, Any], font_size: int, debug: bool) -> _IDEPreferences:
    try:
        saved_font_size = int(settings.get("font-size", font_size))
    except (TypeError, ValueError):
        saved_font_size = font_size
    theme = settings.get("theme")
    if isinstance(theme, str):
        theme = {"flatly": _LIGHT_THEME, "darkly": _DARK_THEME}.get(theme, theme)
    solver = settings.get("solver")
    display_progress = settings.get("display-solver-progress", True)
    genai_method = settings.get("genai-method")
    return _IDEPreferences(
        font_size=saved_font_size,
        theme=theme if theme in (_LIGHT_THEME, _DARK_THEME) else None,
        solver=solver if solver in ("gurobi", "highs") else None,
        verbose_llm_logs=bool(settings.get("verbose-llm-logs", debug)),
        display_solver_progress=display_progress if isinstance(display_progress, bool) else True,
        genai_method=(
            genai_method
            if isinstance(genai_method, str) and any(genai_method == key for _, key in GENAI_METHODS)
            else "pyopl_generative"
        ),
    )


def _parse_genai_selection(saved_selection: Any) -> Optional[tuple[str, str]]:
    if isinstance(saved_selection, str) and "|" in saved_selection:
        provider, model = saved_selection.split("|", 1)
        return (provider, model) if provider and model else None
    if isinstance(saved_selection, dict):
        provider_value, model_value = saved_selection.get("provider"), saved_selection.get("model")
        if provider_value and model_value:
            return str(provider_value), str(model_value)
    return None


def _read_ide_settings(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as settings_file:
        payload = json.load(settings_file)
    if not isinstance(payload, dict):
        raise ValueError("IDE settings must contain a JSON object")
    return payload


def _write_ide_settings(path: Path, payload: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as settings_file:
        json.dump(payload, settings_file, indent=4)


def _concise_genai_error(exc: Exception) -> str:
    """Return a short, actionable message for GenAI error dialogs."""
    detail = str(exc).strip()
    lowered = detail.lower()
    context_markers = (
        "context length",
        "context window",
        "maximum context",
        "max context",
        "too many tokens",
        "prompt is too long",
        "input token",
    )
    if any(marker in lowered for marker in context_markers):
        return "The request exceeds the model's context window. Reduce the model/data size or choose a model with a larger context window."

    first_line = next(
        (
            line.strip()
            for line in detail.splitlines()
            if line.strip() and line.strip() != "Traceback (most recent call last):"
        ),
        "",
    )
    if not first_line:
        first_line = type(exc).__name__
    if len(first_line) > 500:
        first_line = first_line[:497].rstrip() + "..."
    prefix = f"{type(exc).__name__}:"
    return first_line if first_line.startswith(prefix) else f"{prefix} {first_line}"


_FOLD_TOKEN_RE = re.compile(
    r'(?P<double_string>"(?:\\.|[^"\\])*")'
    r"|(?P<single_string>'(?:\\.|[^'\\])*')"
    r"|(?P<line_comment>//[^\n]*)"
    r"|(?P<block_comment>/\*[\s\S]*?(?:\*/|\Z))"
    r"|(?P<hash_comment>\#[^\n]*)"
    r"|(?P<brace>[{}])"
    r"|(?P<newline>\n)"
    r"|(?P<other>.)"
)


def _is_section_marker(comment: str, prefix_length: int) -> bool:
    return comment[prefix_length:].lstrip(" \t").startswith("§")


@dataclass
class _FoldScanState:
    markers: list[tuple[int, Optional[int], Optional[int]]] = field(default_factory=list)
    brace_stack: list[int] = field(default_factory=list)
    brace_openings: dict[int, tuple[int, Optional[int]]] = field(default_factory=dict)
    brace_closing_lines: dict[int, int] = field(default_factory=dict)
    pending_marker_index: Optional[int] = None
    next_brace_id: int = 0
    line: int = 1
    line_has_code: bool = False

    def consume(self, match: re.Match[str]) -> None:
        token_type = match.lastgroup
        token = match.group()
        if token_type == "newline":
            self.line += 1
            self.line_has_code = False
        elif token_type in ("double_string", "single_string"):
            self.line_has_code = True
        elif token_type in ("line_comment", "hash_comment", "block_comment"):
            self._consume_comment(token, token_type)
        elif token == "{":
            self._open_brace()
        elif token == "}" and self.brace_stack:
            self.pending_marker_index = None
            self.brace_closing_lines[self.brace_stack.pop()] = self.line
            self.line_has_code = True
        elif token == ";":
            self.pending_marker_index = None
            self.line_has_code = True
        elif not token.isspace():
            self.line_has_code = True

    def _consume_comment(self, token: str, token_type: str) -> None:
        prefix_length = 1 if token_type == "hash_comment" else 2
        if not self.line_has_code and _is_section_marker(token, prefix_length):
            containing_brace = self.brace_stack[-1] if self.brace_stack else None
            self.markers.append((self.line, containing_brace, None))
            self.pending_marker_index = len(self.markers) - 1
        newline_count = token.count("\n")
        self.line += newline_count
        if newline_count:
            self.line_has_code = False

    def _open_brace(self) -> None:
        self.next_brace_id += 1
        containing_brace = self.brace_stack[-1] if self.brace_stack else None
        self.brace_openings[self.next_brace_id] = (self.line, containing_brace)
        self.brace_stack.append(self.next_brace_id)
        if self.pending_marker_index is not None:
            marker_line, containing_brace, _ = self.markers[self.pending_marker_index]
            self.markers[self.pending_marker_index] = (marker_line, containing_brace, self.next_brace_id)
            self.pending_marker_index = None
        self.line_has_code = True


def _collect_fold_structure(
    text: str,
) -> tuple[
    list[tuple[int, Optional[int], Optional[int]]],
    dict[int, tuple[int, Optional[int]]],
    dict[int, int],
]:
    state = _FoldScanState()
    for match in _FOLD_TOKEN_RE.finditer(text):
        state.consume(match)
    return state.markers, state.brace_openings, state.brace_closing_lines


def _resolve_fold_regions(
    markers: list[tuple[int, Optional[int], Optional[int]]],
    brace_openings: dict[int, tuple[int, Optional[int]]],
    brace_closing_lines: dict[int, int],
    lines: list[str],
) -> dict[int, int]:
    regions: dict[int, int] = {}
    final_line = max(1, len(lines))
    for marker_index, (marker_line, containing_brace, introduced_brace) in enumerate(markers):
        next_marker_line = markers[marker_index + 1][0] if marker_index + 1 < len(markers) else final_line + 1
        if introduced_brace is not None:
            next_marker_line = next(
                (line for line, brace, _ in markers[marker_index + 1 :] if brace == containing_brace),
                final_line + 1,
            )
        else:
            next_marker_line = min(
                next_marker_line,
                next(
                    (
                        line
                        for line, parent_brace in brace_openings.values()
                        if marker_line < line
                        and parent_brace == containing_brace
                        and re.match(r"^\s*subject\s+to\b", lines[line - 1], re.IGNORECASE)
                    ),
                    final_line + 1,
                ),
            )
        brace_close_line = (
            brace_closing_lines.get(containing_brace, final_line + 1) if containing_brace is not None else final_line + 1
        )
        closing_line = min(next_marker_line, brace_close_line) - 1
        while closing_line > marker_line and not lines[closing_line - 1].strip():
            closing_line -= 1
        if closing_line > marker_line:
            regions[marker_line] = closing_line
    return regions


def _find_fold_regions(text: str) -> dict[int, int]:
    """Return explicit section folds as marker-line to final collapsible line."""
    markers, brace_openings, brace_closing_lines = _collect_fold_structure(text)
    return _resolve_fold_regions(markers, brace_openings, brace_closing_lines, text.splitlines())


def _remap_folded_lines(old_text: str, new_text: str, folded_lines: set[int]) -> set[int]:
    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()
    remapped: set[int] = set()
    matcher = difflib.SequenceMatcher(a=old_lines, b=new_lines, autojunk=False)
    for old_start, new_start, size in matcher.get_matching_blocks():
        for opening_line in folded_lines:
            old_index = opening_line - 1
            if old_start <= old_index < old_start + size:
                remapped.add(new_start + old_index - old_start + 1)
    return remapped


def _format_iis(iis: dict) -> list[str]:
    lines = ["\nIrreducible Infeasible Subsystem (IIS):\n"]
    iis_constraints = iis.get("constraints", [])
    if iis_constraints:
        lines.append("  Constraints:\n")
        for item in iis_constraints:
            name = item.get("name", item) if isinstance(item, dict) else item
            lines.append(f"    {name}\n")
    iis_bounds = iis.get("bounds", [])
    if iis_bounds:
        lines.append("  Variable bounds:\n")
        for item in iis_bounds:
            if isinstance(item, dict):
                lines.append(f"    {item.get('name', 'unknown')} ({item.get('kind', 'bound')})\n")
            else:
                lines.append(f"    {item}\n")
    if iis.get("error"):
        lines.append(f"  IIS error: {iis['error']}\n")
    return lines


def _format_solution(results: dict, stats: Any) -> list[str]:
    solution = results.get("solution")
    if solution:
        heading = "Best solution found (not proven optimal):\n" if results.get("status") == "INTERRUPTED" else "Solution:\n"
        return [heading, *(f"  {key}: {value}\n" for key, value in solution.items())]
    if results.get("status") != "INTERRUPTED":
        return []
    if isinstance(stats, dict) and stats.get("solutions", stats.get("SolCount", 0)):
        return ["Incumbent variable values unavailable.\n"]
    return ["No incumbent solution found before interruption.\n"]


def _format_solve_results(results: dict, solver_choice: str) -> str:
    lines = [f"\nSolver: {solver_choice}\n", "\nStatus: " + results.get("status", "UNKNOWN") + "\n"]
    if results.get("status") == "MODEL_ERROR":
        lines.append(f"\nModel validation issue:\n{results.get('message', 'The model could not be compiled.')}\n")
        if "declared range" in str(results.get("message", "")):
            lines.append(
                "\nCheck the index expression and its iterator filter. "
                "For example, an access using j + 1 over 1..N requires a guard such as j < N.\n"
            )
        return "".join(lines)
    if "objective_value" in results and results["objective_value"] is not None:
        lines.append(f"Objective: {results['objective_value']}\n")
    stats = results.get("stats")
    lines.extend(_format_solution(results, stats))
    iis = results.get("iis")
    if isinstance(iis, dict):
        lines.extend(_format_iis(iis))
    if stats:
        lines.append("\nSolver Statistics (from 'stats' field):\n")
        if isinstance(stats, dict):
            for stat_key, stat_value in stats.items():
                lines.append(f"  {stat_key}: {stat_value}\n")
        else:
            lines.append(str(stats) + "\n")
    else:
        lines.append("\nNo detailed solver statistics available from pyopl.solve.\n")
    if "message" in results:
        lines.append(f"\nMessage: {results['message']}\n")
    return "".join(lines)


class _EditorGutter:
    """Draw line numbers and explicit section-folding controls beside a Text widget."""

    LINE_NUMBER_WIDTH = 32
    FOLDING_WIDTH = 48

    def __init__(self, owner: Any, text_widget: tk.Text, canvas: tk.Canvas) -> None:
        self.owner = owner
        self.text_widget = text_widget
        self.scrollbar = cast(Any, text_widget).vbar
        self.canvas = canvas
        self.fold_regions: dict[int, int] = {}
        self.folded_lines: set[int] = set()
        self._fold_text = ""
        self._redraw_after_id: Optional[str] = None
        self._foreground = "#7b8794"
        self._active_line_foreground = self._foreground
        self._line_number_right = self.LINE_NUMBER_WIDTH - 4
        self._gutter_width = self.LINE_NUMBER_WIDTH
        self._fold_marker_x = self.FOLDING_WIDTH - 12
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<Configure>", lambda _event: self.schedule_redraw(), add="+")

    def refresh(self) -> None:
        count = self.text_widget.count("1.0", "end-1c", "chars")
        if isinstance(count, (tuple, list)) and count and int(count[0]) > MAX_FOLD_SCAN_CHARS:
            self.fold_regions = {}
            self.folded_lines.clear()
            self._fold_text = ""
        else:
            text = self.text_widget.get("1.0", "end-1c")
            if self._fold_text != text:
                self.folded_lines = _remap_folded_lines(self._fold_text, text, self.folded_lines)
            self.fold_regions = _find_fold_regions(text)
            self.folded_lines.intersection_update(self.fold_regions)
            self._fold_text = text
        self._update_width()
        self._apply_folds()
        self.schedule_redraw()

    def _update_width(self) -> None:
        line_number_width = self.LINE_NUMBER_WIDTH
        text_widget = getattr(self, "text_widget", None)
        if text_widget is not None:
            try:
                line_count = int(text_widget.index("end-1c").split(".", 1)[0])
                digits = len(str(line_count))
                font_spec = text_widget.cget("font")
                if digits != getattr(self, "_line_number_digits", None) or font_spec != getattr(
                    self, "_line_number_font", None
                ):
                    measured_width = tkfont.Font(font=font_spec).measure("8" * digits)
                    self._line_number_width = max(self.LINE_NUMBER_WIDTH, measured_width + 8)
                    self._line_number_digits = digits
                    self._line_number_font = font_spec
                line_number_width = self._line_number_width
            except (tk.TclError, TypeError, ValueError):
                line_number_width = self.LINE_NUMBER_WIDTH
        self._line_number_right = line_number_width - 4
        width = line_number_width
        if self.fold_regions:
            width = max(self.FOLDING_WIDTH, line_number_width + self.FOLDING_WIDTH - self.LINE_NUMBER_WIDTH)
        self._gutter_width = width
        self._fold_marker_x = width - 12
        self.canvas.configure(width=width)

    def toggle_fold(self, opening_line: int) -> bool:
        if opening_line not in self.fold_regions:
            return False
        if opening_line in self.folded_lines:
            self.folded_lines.remove(opening_line)
        else:
            self.folded_lines.add(opening_line)
        self._apply_folds()
        self.schedule_redraw()
        try:
            self.owner._on_fold_state_changed(self)
        except Exception:
            pass
        return True

    def _apply_folds(self) -> None:
        self.text_widget.tag_remove("CODE_FOLD", "1.0", tk.END)
        self.text_widget.tag_configure("CODE_FOLD", elide=True)
        for opening_line in sorted(self.folded_lines):
            closing_line = self.fold_regions.get(opening_line)
            if closing_line is not None:
                self.text_widget.tag_add("CODE_FOLD", f"{opening_line + 1}.0", f"{closing_line + 1}.0")

    def schedule_redraw(self, _event: Optional[tk.Event] = None) -> None:
        if self._redraw_after_id is not None:
            return
        try:
            self._redraw_after_id = self.owner.after_idle(self.redraw)
        except Exception:
            self._redraw_after_id = None

    def redraw(self) -> None:
        self._redraw_after_id = None
        try:
            self._update_width()
            self.canvas.delete("all")
            active_line_ranges = self.text_widget.tag_ranges("CURRENT_LINE")
            active_line = int(str(active_line_ranges[0]).split(".", 1)[0]) if active_line_ranges else None
            index = self.text_widget.index("@0,0")
            while True:
                line_info = self.text_widget.dlineinfo(index)
                if line_info is None:
                    break
                line = int(str(index).split(".", 1)[0])
                y = int(line_info[1])
                self.canvas.create_text(
                    self._line_number_right,
                    y,
                    anchor="ne",
                    text=str(line),
                    font=(self.owner.editor_font_family, self.owner.current_font_size),
                    fill=(self._active_line_foreground if line == active_line else self._foreground),
                )
                if line in self.fold_regions:
                    self._draw_fold_marker(line, y)
                next_index = self.text_widget.index(f"{index}+1displaylines")
                if next_index == index:
                    break
                index = next_index
        except (tk.TclError, ValueError):
            return

    def _draw_fold_marker(self, line: int, y: int) -> None:
        middle_y = y + max(5, self.current_line_height() // 2)
        marker_x = self._fold_marker_x
        if line in self.folded_lines:
            points = (marker_x, middle_y - 4, marker_x, middle_y + 4, marker_x + 5, middle_y)
        else:
            points = (
                marker_x - 2,
                middle_y - 3,
                marker_x + 6,
                middle_y - 3,
                marker_x + 2,
                middle_y + 2,
            )
        self.canvas.create_polygon(*points, fill=self._foreground, outline="")

    def current_line_height(self) -> int:
        try:
            return int(tkfont.Font(font=self.text_widget.cget("font")).metrics("linespace"))
        except Exception:
            return self.owner.current_font_size + 4

    def _on_click(self, event: tk.Event) -> None:
        try:
            line = int(self.text_widget.index(f"@0,{event.y}").split(".", 1)[0])
        except (tk.TclError, ValueError):
            return
        if self.fold_regions and event.x >= self._fold_marker_x - 6:
            self.toggle_fold(line)

    def configure_colors(self, background: str, foreground: str, active_line_foreground: str) -> None:
        self._foreground = foreground
        self._active_line_foreground = active_line_foreground
        self.canvas.configure(background=background)
        self.schedule_redraw()

    def sync_scroll(self, first: float, last: float) -> None:
        self.scrollbar.set(first, last)
        self.schedule_redraw()


# GenAI prompt payload shape (kept loose to avoid importing genai modules/types here).
# Either:
#   - str
#   - {"text": str, "images": [{"path": str}, ...]}
_PromptInput = Any
_SolverMessage = tuple[Literal["log", "progress", "success", "error"], Any]


class _QueueTextWriter:
    """File-like stream that forwards solver logs to the IDE process."""

    def __init__(self, q: multiprocessing.Queue) -> None:
        self._queue = q
        self._buffer = ""

    def write(self, text: str) -> int:
        text = str(text)
        if not text:
            return 0
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._send(line + "\n")
        return len(text)

    def flush(self) -> None:
        if self._buffer:
            self._send(self._buffer)
            self._buffer = ""

    def _send(self, text: str) -> None:
        try:
            self._queue.put(("log", text))
        except Exception:
            pass


class _FdLogRedirector:
    """Redirect process-level stdout/stderr file descriptors to the IDE log queue."""

    def __init__(self, writer: _QueueTextWriter) -> None:
        self._writer = writer
        self._saved_fds: dict[int, int] = {}
        self._pipe_read: Optional[int] = None
        self._pipe_write: Optional[int] = None
        self._thread: Optional[threading.Thread] = None
        self._active = False

    def __enter__(self) -> "_FdLogRedirector":
        if not hasattr(os, "dup"):
            return self
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        try:
            pipe_read, pipe_write = os.pipe()
            self._pipe_read = pipe_read
            self._pipe_write = pipe_write
            for fd in (1, 2):
                self._saved_fds[fd] = os.dup(fd)
                os.dup2(pipe_write, fd)
            self._active = True
            self._thread = threading.Thread(target=self._read_pipe, daemon=True)
            self._thread.start()
        except Exception:
            self._restore_fds()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        self._restore_fds()
        if self._pipe_write is not None:
            try:
                os.close(self._pipe_write)
            except Exception:
                pass
            self._pipe_write = None
        if self._thread is not None:
            try:
                self._thread.join(timeout=1.0)
            except Exception:
                pass
            self._thread = None
        if self._pipe_read is not None:
            try:
                os.close(self._pipe_read)
            except Exception:
                pass
            self._pipe_read = None
        self._writer.flush()

    def _restore_fds(self) -> None:
        if not self._saved_fds:
            return
        for fd, saved_fd in list(self._saved_fds.items()):
            try:
                os.dup2(saved_fd, fd)
            except Exception:
                pass
            try:
                os.close(saved_fd)
            except Exception:
                pass
        self._saved_fds.clear()
        self._active = False

    def _read_pipe(self) -> None:
        pipe_read = self._pipe_read
        if pipe_read is None:
            return
        while True:
            try:
                ready, _write_ready, _errors = select.select([pipe_read], [], [], 0.1)
            except Exception:
                return
            if not ready:
                if not self._active:
                    continue
                continue
            try:
                chunk = os.read(pipe_read, 4096)
            except Exception:
                return
            if not chunk:
                return
            try:
                text = chunk.decode(errors="replace")
            except Exception:
                text = str(chunk)
            self._writer.write(text)


def _solve_wrapper(
    model_file: str,
    data_file: str,
    solver_choice: str,
    solver_settings: Optional[dict[str, Any]],
    q: multiprocessing.Queue,
    stop_event: Optional[ProcessEvent] = None,
    result_conn: Optional[Connection] = None,
) -> None:
    """Wrapper to run solve in a separate process."""
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    log_writer = _QueueTextWriter(q)
    try:
        sys.stdout = log_writer
        sys.stderr = log_writer
        try:
            from .pyopl_core import solve  # package import
        except ImportError:
            from pyopl.pyopl_core import solve  # type: ignore

        def _progress(event: dict[str, Any]) -> None:
            try:
                q.put(("progress", event))
            except Exception:
                pass

        with _FdLogRedirector(log_writer):
            results = solve(
                model_file,
                data_file,
                solver=solver_choice,
                progress_callback=_progress,
                solver_settings=solver_settings,
                stop_requested=stop_event.is_set if stop_event is not None else None,
            )
        log_writer.flush()
        if result_conn is not None:
            result_conn.send(("success", results))
        else:
            q.put(("success", results))
    except Exception as e:
        log_writer.flush()
        error = ("error", f"{e}\n\n{traceback.format_exc()}")
        if result_conn is not None:
            result_conn.send(error)
        else:
            q.put(error)
    finally:
        if result_conn is not None:
            result_conn.close()
        sys.stdout = old_stdout
        sys.stderr = old_stderr


def _export_file_worker(
    model_path: str, data_path: str, solver: str, output_path: str, messages: multiprocessing.Queue
) -> None:
    try:
        export_opl_model(
            Path(model_path).read_text(encoding="utf-8"),
            Path(data_path).read_text(encoding="utf-8"),
            solver,
            output_path,
        )
    except Exception as exc:
        messages.put(("error", (type(exc).__name__, str(exc), traceback.format_exc())))
    else:
        messages.put(("done", None))
    finally:
        messages.close()
        messages.join_thread()


def _compare_models_wrapper(
    left_model: str,
    left_data: str,
    right_model: str,
    right_data: str,
    strategy: str,
    q: multiprocessing.Queue,
    observable_mapping_file: str = "",
) -> None:
    """Wrapper to compare models in a separate process."""

    def read_optional_file(path: str) -> Optional[str]:
        if not path:
            return None
        with open(path, "r", encoding="utf-8") as file_obj:
            content = file_obj.read()
        return content if content.strip() else None

    def read_model(model_path: str) -> str:
        with open(model_path, "r", encoding="utf-8") as file_obj:
            return file_obj.read()

    try:
        mapping_text = read_optional_file(observable_mapping_file)
        indexed_mapping = None
        parameter_contract = None
        grounded_mapping = None
        if mapping_text:
            payload = json.loads(mapping_text)
            if (
                strategy == "abstract"
                and isinstance(payload, dict)
                and payload.get("schema") == "pyopl.uniform_indexed_observable_mapping"
            ):
                indexed_mapping, parameter_contract = parse_indexed_observable_mapping(mapping_text)
            else:
                grounded_mapping = parse_observable_mapping(mapping_text)
        result = compare_models(
            read_model(left_model),
            read_model(right_model),
            strategy=strategy,
            left_data_text=read_optional_file(left_data),
            right_data_text=read_optional_file(right_data),
            observable_mapping=grounded_mapping,
            indexed_observable_mapping=indexed_mapping,
            parameter_contract=parameter_contract,
        )
        q.put(("success", result))
    except SemanticError as exc:
        q.put(("validation_error", exc.message))
    except Exception as exc:
        q.put(("error", f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}"))


def _data_paths_are_paired(left_data: str, right_data: str) -> bool:
    """Return whether both comparison sides provide data or neither does."""
    return bool(left_data) == bool(right_data)


class _ComparisonInputError(ValueError):
    def __init__(self, message: str, *, warning: bool) -> None:
        super().__init__(message)
        self.warning = warning


@dataclass(frozen=True)
class _ComparisonRequest:
    left_model: str
    left_data: str
    right_model: str
    right_data: str
    strategy: str
    observable_mapping_file: str = ""

    def validate_paths(self, *, include_mapping: bool = False) -> None:
        if not self.left_model or not self.right_model:
            raise _ComparisonInputError("Choose both a left model and a right model.", warning=True)
        if not _data_paths_are_paired(self.left_data, self.right_data):
            raise _ComparisonInputError("Choose both data files or leave both data fields empty.", warning=True)
        paths = [
            ("Left model", self.left_model),
            ("Right model", self.right_model),
            ("Left data", self.left_data),
            ("Right data", self.right_data),
        ]
        if include_mapping:
            paths.append(("Observable mapping", self.observable_mapping_file))
        for label, path in paths:
            if path and not os.path.exists(path):
                raise _ComparisonInputError(f"{label} file does not exist:\n{path}", warning=False)


@dataclass
class _ComparisonProcessState:
    process: Optional[multiprocessing.Process] = None
    result_queue: Optional[multiprocessing.Queue] = None

    def start(self, request: _ComparisonRequest) -> None:
        if self.process is not None or self.result_queue is not None:
            raise RuntimeError("Comparison process resources are already in use")
        self.result_queue = multiprocessing.Queue()
        try:
            self.process = multiprocessing.Process(
                target=_compare_models_wrapper,
                args=(
                    request.left_model,
                    request.left_data,
                    request.right_model,
                    request.right_data,
                    request.strategy,
                    self.result_queue,
                    request.observable_mapping_file,
                ),
            )
            self.process.start()
        except Exception:
            self.cleanup(cancel_queue_thread=True)
            raise

    def read_nowait(self) -> tuple[str, Any]:
        if self.result_queue is None:
            raise RuntimeError("Comparison result queue is not available")
        message = self.result_queue.get_nowait()
        if not isinstance(message, tuple) or len(message) != 2 or message[0] not in ("success", "validation_error", "error"):
            raise ValueError("Invalid comparison worker message")
        return message

    def interrupt(self) -> None:
        process = self.process
        if process is not None and process.is_alive():
            try:
                process.terminate()
                process.join(timeout=1.0)
                if process.is_alive() and hasattr(process, "kill"):
                    process.kill()
                    process.join(timeout=1.0)
            except Exception:
                logging.getLogger(__name__).exception("Failed to interrupt comparison process")
        self.cleanup(cancel_queue_thread=True)

    def finish(self) -> None:
        if self.process is not None:
            try:
                self.process.join(timeout=0.1)
            except Exception:
                logging.getLogger(__name__).exception("Failed to join comparison process")
        self.cleanup(cancel_queue_thread=False)

    def cleanup(self, *, cancel_queue_thread: bool) -> None:
        result_queue = self.result_queue
        self.process = None
        self.result_queue = None
        if result_queue is None:
            return
        try:
            result_queue.close()
        except Exception:
            logging.getLogger(__name__).exception("Failed to close comparison result queue")
        try:
            if cancel_queue_thread:
                result_queue.cancel_join_thread()
            else:
                result_queue.join_thread()
        except Exception:
            logging.getLogger(__name__).exception("Failed to finish comparison result queue thread")


def _read_mapping_generation_inputs(
    left_model: str,
    right_model: str,
    left_data: str,
    right_data: str,
) -> tuple[str, str, str, str]:
    """Read model and optional data files used for mapping generation."""

    def read_file(path: str) -> str:
        if not path:
            return ""
        with open(path, "r", encoding="utf-8") as file_obj:
            return file_obj.read()

    return read_file(left_model), read_file(right_model), read_file(left_data), read_file(right_data)


def _validate_grounded_generated_mapping(
    mapping_text: str,
    left_model_text: str,
    right_model_text: str,
    left_data_text: str,
    right_data_text: str,
) -> None:
    """Validate generated concrete mapping columns against both model instances."""
    mapping = parse_observable_mapping(mapping_text)
    left_problem = linear_problem_from_opl(left_model_text, left_data_text or None)
    right_problem = linear_problem_from_opl(right_model_text, right_data_text or None)
    left_columns = {name for pair in mapping for name, _ in pair.left.coefficients}
    right_columns = {name for pair in mapping for name, _ in pair.right.coefficients}
    unknown_left = sorted(left_columns - set(left_problem.var_names))
    unknown_right = sorted(right_columns - set(right_problem.var_names))
    if unknown_left or unknown_right:
        details = []
        if unknown_left:
            details.append(f"left: {', '.join(unknown_left)}")
        if unknown_right:
            details.append(f"right: {', '.join(unknown_right)}")
        raise ValueError("Generated mapping references non-grounded columns (" + "; ".join(details) + ")")


def _generate_dialog_mapping_text(
    left_model: str,
    right_model: str,
    left_data: str,
    right_data: str,
    strategy: str,
    model_name: str,
    llm_provider: Optional[str],
    progress: Callable[[str], None],
) -> str:
    """Generate and validate the mapping selected by the comparison dialog."""
    left_model_text, right_model_text, left_data_text, right_data_text = _read_mapping_generation_inputs(
        left_model, right_model, left_data, right_data
    )
    indexed_mode = strategy == "abstract" and not left_data and not right_data
    if indexed_mode:
        mapping_text = generative_indexed_observable_mapping(
            left_model_text,
            right_model_text,
            model_name=model_name,
            llm_provider=llm_provider,
            progress=progress,
        )
        parse_indexed_observable_mapping(mapping_text)
        return mapping_text

    mapping_text = generative_observable_mapping(
        left_model_text,
        right_model_text,
        left_data_text,
        right_data_text,
        model_name=model_name,
        llm_provider=llm_provider,
        progress=progress,
    )
    _validate_grounded_generated_mapping(
        mapping_text,
        left_model_text,
        right_model_text,
        left_data_text,
        right_data_text,
    )
    return mapping_text


def _format_comparison_validation_error(detail: str) -> str:
    """Format an expected model validation failure for the result panel."""
    lines = [
        "Model validation issue",
        "",
        detail,
    ]
    if "declared range" in detail or "cannot prove index" in detail:
        lines.extend(
            [
                "",
                "The comparison stopped before checking equivalence because an indexed access is not known to stay in its declared range.",
                "Check the index expression and its iterator filter. For example, an access using j + 1 over 1..N requires a guard such as j < N.",
            ]
        )
    return "\n".join(lines) + "\n"


def _format_equivalence_result(
    result: ModelComparisonResult,
    left_model: str,
    right_model: str,
    left_data: str = "",
    right_data: str = "",
    strategy: str = "abstract",
) -> str:
    """Format a comparison result without depending on the dialog widgets."""
    equivalence_label = {
        "equivalent": "Yes",
        "different": "No",
        "unknown": "Undetermined",
    }[result.status]
    lines = [
        "Compare models",
        "",
        f"Strategy: {strategy}",
        f"Status: {result.status}",
        f"Equivalent: {equivalence_label}",
        f"Level: {result.level}",
        f"Reason: {result.reason}",
        "",
        "Inputs:",
        f"  Left model: {left_model}",
        f"  Left data: {left_data or '(none)'}",
        f"  Right model: {right_model}",
        f"  Right data: {right_data or '(none)'}",
    ]
    if result.proof_steps:
        lines.extend(["", "Proof steps:"])
        lines.extend(f"  {index}. {step}" for index, step in enumerate(result.proof_steps, start=1))
    if result.counterexample:
        lines.extend(["", "Counterexample:", f"  {result.counterexample}"])
    return "\n".join(lines) + "\n"


class _CodeGenerator(Protocol):
    def generate_code(self) -> str: ...


class _DropTargetWidget(Protocol):
    def drop_target_register(self, *dndtypes: str) -> Any: ...

    def dnd_bind(self, sequence: str, func: Callable[[tk.Event], Any], add: Optional[str] = None) -> Any: ...


@dataclass
class _ForegroundOperation:
    kind: str
    label: str
    session_id: str
    solver_choice: Optional[str] = None
    model_file: Optional[str] = None
    data_file: Optional[str] = None
    explain_after_solve: bool = False
    cancel_requested: bool = False


@dataclass
class _SolverProcessState:
    process: Optional[multiprocessing.Process] = None
    result_queue: Optional[multiprocessing.Queue] = None
    session_id: Optional[str] = None
    stop_event: Optional[ProcessEvent] = None
    result_reader: Optional[Connection] = None

    def start(
        self, model_file: str, data_file: str, solver_choice: str, solver_settings: Optional[dict[str, Any]], session_id: str
    ) -> None:
        if self.process is not None or self.result_queue is not None:
            raise RuntimeError("Solver process resources are already in use")
        self.result_queue = multiprocessing.Queue()
        self.stop_event = multiprocessing.Event()
        self.result_reader, result_writer = multiprocessing.Pipe(duplex=False)
        try:
            self.process = multiprocessing.Process(
                target=_solve_wrapper,
                args=(
                    model_file,
                    data_file,
                    solver_choice,
                    solver_settings,
                    self.result_queue,
                    self.stop_event,
                    result_writer,
                ),
            )
            self.process.start()
            self.session_id = session_id
        except Exception:
            self.cleanup(cancel_queue_thread=True)
            raise
        finally:
            result_writer.close()

    def handles(self) -> Optional[tuple[multiprocessing.Process, multiprocessing.Queue]]:
        if self.process is None or self.result_queue is None:
            return None
        return self.process, self.result_queue

    def read_nowait(self) -> _SolverMessage:
        if self.result_queue is None:
            raise RuntimeError("Solver result queue is not available")
        message = self.result_queue.get_nowait()
        return self._validate_message(message)

    def read_result_nowait(self) -> _SolverMessage:
        if self.result_reader is None or not self.result_reader.poll():
            raise queue.Empty
        return self._validate_message(self.result_reader.recv())

    @staticmethod
    def _validate_message(message: Any) -> _SolverMessage:
        if not isinstance(message, tuple) or len(message) != 2:
            raise ValueError("expected a (kind, payload) solver message")
        kind, payload = message
        if kind == "success":
            if not isinstance(payload, dict):
                raise ValueError("solver success payload must be a dictionary")
            return "success", payload
        if kind == "progress":
            return "progress", payload
        if kind == "log":
            return "log", payload
        if kind == "error":
            return "error", payload
        raise ValueError(f"unknown solver message kind: {kind!r}")

    def request_stop(self) -> None:
        if self.stop_event is not None:
            self.stop_event.set()

    def stop(self) -> None:
        process = self.process
        if process is None or not process.is_alive():
            return
        try:
            process.terminate()
            process.join(timeout=1.0)
            if process.is_alive() and hasattr(process, "kill"):
                process.kill()
                process.join(timeout=1.0)
        except Exception:
            logging.getLogger(__name__).exception("Failed to stop solver process")

    def join(self, timeout: float) -> None:
        if self.process is None:
            return
        try:
            self.process.join(timeout=timeout)
        except Exception:
            logging.getLogger(__name__).exception("Failed to join solver process")

    def cleanup(self, *, cancel_queue_thread: bool) -> None:
        result_queue = self.result_queue
        result_reader = self.result_reader
        self.process = None
        self.result_queue = None
        self.result_reader = None
        self.session_id = None
        self.stop_event = None
        if result_reader is not None:
            result_reader.close()
        if result_queue is None:
            return
        try:
            result_queue.close()
        except Exception:
            logging.getLogger(__name__).exception("Failed to close solver result queue")
        try:
            if cancel_queue_thread:
                result_queue.cancel_join_thread()
            else:
                result_queue.join_thread()
        except Exception:
            logging.getLogger(__name__).exception("Failed to finish solver result queue thread")


@dataclass
class _EditorBufferState:
    path: Optional[str] = None
    saved_text: str = ""
    saved_stat: Optional[tuple[int, int]] = None
    marked_tab_text: Optional[str] = None
    dirty_check_after_id: Optional[str] = None
    dirty_check_version: int = 0
    highlight_after_ids: dict[str, str] = field(default_factory=dict)
    highlight_version: int = 0
    syntax_error: Optional[str] = None

    def consume_highlight(self, validate: bool, version: Optional[int]) -> bool:
        if version is not None and version != self.highlight_version:
            return False
        self.highlight_after_ids.pop("validate" if validate else "fast", None)
        return True


@dataclass
class _GenAIAttachments:
    paths: list[str] = field(default_factory=list)
    labels: dict[str, str] = field(default_factory=dict)
    pdf_temp_dir: Optional[str] = None

    def snapshot(self) -> tuple[str, ...]:
        return tuple(self.paths)

    def label(self, path: str) -> str:
        return self.labels.get(path) or path

    def list_label(self, path: str) -> str:
        label = self.label(path)
        if label == path:
            return os.path.basename(path)
        match = re.match(r"^(.*\.pdf)( page \d+)$", label, re.IGNORECASE)
        if match:
            return f"{os.path.basename(match.group(1))}{match.group(2)}"
        return label

    def add_paths(self, paths: list[str], on_error: Callable[[str], object], on_warning: Callable[[str], object]) -> None:
        supported_suffixes = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".pdf"}
        for path in paths:
            path_str = str(path)
            if not path_str or Path(path_str).suffix.lower() not in supported_suffixes:
                continue
            images = self.render_pdf(path_str, on_error, on_warning) if path_str.lower().endswith(".pdf") else (path_str,)
            for image in images:
                if image not in self.paths:
                    self.paths.append(image)

    def remove_at(self, index: int) -> None:
        if 0 <= index < len(self.paths):
            self.labels.pop(self.paths.pop(index), None)

    def clear(self) -> None:
        self.paths.clear()
        self.labels.clear()
        self.cleanup()

    def ensure_temp_dir(self) -> str:
        if self.pdf_temp_dir and os.path.isdir(self.pdf_temp_dir):
            return self.pdf_temp_dir
        self.pdf_temp_dir = tempfile.mkdtemp(prefix="rhetor_syntagm_pdf_")
        return self.pdf_temp_dir

    def cleanup(self) -> None:
        if self.pdf_temp_dir is None:
            return
        try:
            shutil.rmtree(self.pdf_temp_dir)
        except FileNotFoundError:
            pass
        except OSError:
            logging.getLogger(__name__).exception("Failed to clean up rendered GenAI PDF attachments")
            return
        self.pdf_temp_dir = None

    def render_pdf(self, pdf_path: str, on_error: Callable[[str], object], on_warning: Callable[[str], object]) -> list[str]:
        try:
            import fitz  # type: ignore[import-not-found]
        except ImportError:
            on_error("PDF attachments require PyMuPDF. Install it with: pip install PyMuPDF")
            return []

        try:
            document = fitz.open(pdf_path)
        except Exception as exc:
            on_error(f"Could not open PDF attachment:\n{exc}")
            return []

        try:
            return self._render_pdf_pages(document, pdf_path, lambda x, y: fitz.Matrix(x, y), on_warning)
        except Exception as exc:
            on_error(f"Could not render PDF attachment:\n{exc}")
            return []
        finally:
            document.close()

    def _render_pdf_pages(
        self,
        document: Any,
        pdf_path: str,
        matrix_factory: Callable[[float, float], Any],
        on_warning: Callable[[str], object],
    ) -> list[str]:
        raw_page_count = getattr(document, "page_count", None)
        page_count = int(raw_page_count if raw_page_count is not None else len(document))
        if page_count > GENAI_MAX_PDF_PAGES:
            on_warning(
                f"SyntAGM accepts PDFs up to {GENAI_MAX_PDF_PAGES} pages. "
                "For longer documents, attach screenshots of the relevant formulation."
            )
            return []

        stem = Path(pdf_path).stem or "attachment"
        temp_dir = tempfile.mkdtemp(prefix=f"{stem}_", dir=self.ensure_temp_dir())
        rendered_paths: list[str] = []
        try:
            matrix = matrix_factory(GENAI_PDF_RENDER_DPI / 72.0, GENAI_PDF_RENDER_DPI / 72.0)
            for page_index in range(page_count):
                page = document.load_page(page_index)
                pixmap = page.get_pixmap(matrix=matrix, alpha=False)
                image_path = os.path.join(temp_dir, f"page_{page_index + 1}.png")
                pixmap.save(image_path)
                self.labels[image_path] = f"{pdf_path} page {page_index + 1}"
                rendered_paths.append(image_path)
        except Exception:
            for path in rendered_paths:
                self.labels.pop(path, None)
            try:
                shutil.rmtree(temp_dir)
            except OSError:
                logging.getLogger(__name__).exception("Failed to clean up incomplete PDF rendering")
            raise
        return rendered_paths


@dataclass(frozen=True)
class _PendingGenAIRevision:
    revised_model: str
    revised_data: str
    current_model: str
    current_data: str
    model_path: str
    data_path: str
    safe_ts: str
    had_data_file: bool
    session_id: Optional[str]


@dataclass
class _GenAIRevisionState:
    pending: Optional[_PendingGenAIRevision] = None

    def set(self, pending: _PendingGenAIRevision) -> None:
        self.pending = pending

    def clear(self) -> None:
        self.pending = None

    def apply(self, apply_revision: Callable[[_PendingGenAIRevision], None]) -> bool:
        pending = self.pending
        if pending is None:
            return False
        apply_revision(pending)
        self.pending = None
        return True


@dataclass
class _ExemplarSearchState:
    worker: ExemplarRankingWorker
    exemplars: list[dict[str, Any]]
    generation: int = 0
    search_after_id: Optional[str] = None
    poll_after_id: Optional[str] = None
    worker_ready: bool = False
    closed: bool = False

    @staticmethod
    def classify_result(
        message: tuple[str, Optional[int], Any], generation: int, exemplars: list[dict[str, Any]]
    ) -> tuple[str, Any]:
        kind, message_generation, payload = message
        if kind == "ready":
            return "ready", None
        if kind == "startup_error":
            return "startup_error", payload
        if message_generation != generation:
            return "ignore", None
        if kind != "success" or not isinstance(payload, list):
            return "error", payload

        exemplar_by_description = {Path(exemplar["description_path"]).resolve(): exemplar for exemplar in exemplars}
        ranked = [
            exemplar_by_description[Path(hit["path"]).resolve()]
            for hit in payload
            if isinstance(hit, dict) and "path" in hit and Path(hit["path"]).resolve() in exemplar_by_description
        ]
        return "success", ranked

    def schedule_search(self, dialog: tk.Misc, callback: Callable[[], None]) -> None:
        if self.closed:
            return
        if self.search_after_id is not None:
            dialog.after_cancel(self.search_after_id)
        self.search_after_id = dialog.after(250, callback)

    def start_search(self, query: str) -> bool:
        self.search_after_id = None
        if self.closed:
            return False
        self.generation += 1
        if not query.strip():
            return False
        if not self.worker.is_alive():
            raise RuntimeError("Semantic search is unavailable.")
        self.worker.submit(self.generation, query)
        return True

    def drain(self) -> list[tuple[str, Any]]:
        self.poll_after_id = None
        if self.closed:
            return []
        messages: list[tuple[str, Any]] = []
        while True:
            try:
                message = self.worker.get_nowait()
            except queue.Empty:
                break
            action, payload = self.classify_result(message, self.generation, self.exemplars)
            if action == "ready":
                self.worker_ready = True
            if action != "ignore":
                messages.append((action, payload))
        return messages

    def schedule_poll(self, dialog: tk.Misc, callback: Callable[[], None]) -> None:
        if not self.closed:
            self.poll_after_id = dialog.after(50, callback)

    def close(self, dialog: tk.Misc) -> None:
        if self.closed:
            return
        self.closed = True
        for after_id in (self.search_after_id, self.poll_after_id):
            if after_id is not None:
                try:
                    dialog.after_cancel(after_id)
                except tk.TclError:
                    pass
        self.search_after_id = None
        self.poll_after_id = None
        self.worker.close(wait=False)


@dataclass(frozen=True)
class _ExemplarPreparation:
    name: str
    model: str
    data: str
    source_session: str
    provider: str
    model_name: str

    def prepare(self) -> ExemplarDraft:
        description = distill_exemplar_description(
            model=self.model,
            data=self.data,
            source_session=self.source_session,
            provider=self.provider,
            model_name=self.model_name,
        )
        return ExemplarDraft(self.name, self.model, self.data, description, self.source_session)


@dataclass
class _ExemplarSaveState:
    pending: bool = False
    closed: bool = False
    cancel_requested: bool = False

    def start(self, prepare: Callable[[], None]) -> None:
        self.pending = True
        self.cancel_requested = False
        try:
            threading.Thread(target=prepare, daemon=True).start()
        except Exception:
            self.pending = False
            raise

    def finish(self) -> None:
        self.pending = False
        self.cancel_requested = False


class _GenAIProgressLogHandler(logging.Handler):
    def __init__(self, progress: Callable[[str], None]) -> None:
        super().__init__()
        self._progress = progress

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = self.format(record)
        except Exception:
            message = record.getMessage()
        self._progress(message)


class _GenAIRequestRunner:
    def __init__(
        self,
        operation: _ForegroundOperation,
        provider: str,
        model_name: str,
        generator: Any,
        verbose: bool,
        schedule: Callable[..., Any],
        append_output: Callable[[str, Optional[str]], None],
    ) -> None:
        self.operation = operation
        self.provider = provider
        self.model_name = model_name
        self.generator = generator
        self.verbose = verbose
        self.schedule = schedule
        self.append_output = append_output
        self.logger = logging.getLogger(getattr(generator, "__name__", "pyopl.genai.pyopl_generative"))

    def progress(self, message: str) -> None:
        if not self.operation.cancel_requested:
            self.schedule(0, self._append_progress, message if message.endswith("\n") else message + "\n")

    def _append_progress(self, message: str) -> None:
        if not self.operation.cancel_requested:
            self.append_output(message, self.operation.session_id)

    def _invoke(self, call: Callable[[Callable[[str], None]], Any]) -> Any:
        handler: Optional[_GenAIProgressLogHandler] = None
        old_level = self.logger.level
        if self.verbose:
            handler = _GenAIProgressLogHandler(self.progress)
            handler.setLevel(logging.DEBUG)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.DEBUG)
        try:
            return call(self.progress)
        finally:
            if handler is not None:
                self.logger.removeHandler(handler)
                self.logger.setLevel(old_level)

    def generate(self, prompt_input: _PromptInput, model_path: str, data_path: str) -> Any:
        return self._invoke(
            lambda progress: self.generator.generative_solve(
                prompt_input,
                model_path,
                data_path,
                model_name=self.model_name,
                llm_provider=self.provider,
                progress=progress,
            )
        )

    def feedback(self, prompt_input: _PromptInput, model_path: str, data_path: Optional[str]) -> Any:
        return self._invoke(
            lambda progress: self.generator.generative_feedback(
                prompt_input,
                model_path,
                data_path,
                model_name=self.model_name,
                llm_provider=self.provider,
                progress=progress,
            )
        )

    def start(self, worker: Callable[[], None]) -> None:
        threading.Thread(target=worker, daemon=True).start()


def _unique_revision_path(base_path: str, extension: str) -> str:
    target = base_path + extension
    suffix = 1
    while os.path.exists(target):
        target = f"{base_path}_{suffix}{extension}"
        suffix += 1
    return target


def _write_genai_revision_files(
    pending: _PendingGenAIRevision,
    tmp_dir: str,
    model_path: str,
    data_path: str,
    safe_ts: str,
    current_model_text: str,
) -> tuple[str, Optional[str]]:
    def strip_ts_suffix(name: str) -> str:
        match = re.match(r"^(.*?)(?:_\d{4}-\d{2}-\d{2}_\d{2}(?:-|_)\d{2}(?:-|_)\d{2})(?:_\d+)?$", name)
        return match.group(1) if match and match.group(1) else name

    model_base_name, model_ext = os.path.splitext(os.path.basename(model_path))
    model_ext = model_ext or ".mod"
    model_base_name = strip_ts_suffix(model_base_name)
    if model_base_name == "temp_model":
        model_base_name = "tmp"
    model_base = os.path.join(tmp_dir, f"{model_base_name}_{safe_ts}")
    model_tgt = _unique_revision_path(model_base, model_ext)
    data_tgt = None
    try:
        with open(model_tgt, "w", encoding="utf-8") as file_obj:
            file_obj.write(pending.revised_model if pending.revised_model else current_model_text)

        if pending.revised_data:
            if pending.had_data_file:
                data_base_name, data_ext = os.path.splitext(os.path.basename(data_path))
                data_ext = data_ext or ".dat"
            else:
                data_base_name, data_ext = model_base_name, ".dat"
            data_base_name = strip_ts_suffix(data_base_name)
            data_base = os.path.join(tmp_dir, f"{data_base_name}_{safe_ts}")
            data_tgt = _unique_revision_path(data_base, data_ext)
            with open(data_tgt, "w", encoding="utf-8") as file_obj:
                file_obj.write(pending.revised_data)
    except OSError:
        for target in (model_tgt, data_tgt):
            if target is not None:
                try:
                    os.remove(target)
                except FileNotFoundError:
                    pass
                except OSError:
                    logging.getLogger(__name__).exception("Failed to clean up incomplete GenAI revision file: %s", target)
        raise
    return model_tgt, data_tgt


def _make_text_indexer(code: str) -> Callable[[int], str]:
    line_starts = [0] + [index + 1 for index, char in enumerate(code) if char == "\n"]

    def index(position: int) -> str:
        position = max(0, min(position, len(code)))
        line_index = bisect.bisect_right(line_starts, position) - 1
        return f"{line_index + 1}.{position - line_starts[line_index]}"

    return index


def _token_highlight_ranges(tokens: list[Any], index: Callable[[int], str]) -> dict[str, list[str]]:
    ranges: dict[str, list[str]] = {}
    for token in tokens:
        if token.type in TOKEN_COLORS:
            ranges.setdefault(token.type, []).extend((index(token.index), index(token.index + len(str(token.value)))))
    return ranges


def _data_highlight_ranges(code: str, index: Callable[[int], str]) -> dict[str, list[str]]:
    ranges: dict[str, list[str]] = {"PARAM": [], "SET": [], "BOOLEAN": []}
    for keyword in ("param", "set", "true", "false"):
        tag = "PARAM" if keyword == "param" else "SET" if keyword == "set" else "BOOLEAN"
        for match in re.finditer(r"\b" + keyword + r"\b", code):
            ranges[tag].extend((index(match.start()), index(match.end())))
    ranges["NUMBER"] = [
        position for match in re.finditer(r"\d+(\.\d+)?", code) for position in (index(match.start()), index(match.end()))
    ]
    return ranges


@dataclass
class _OutputSessionState:
    sessions: dict[str, str] = field(default_factory=dict)
    ids: list[str] = field(default_factory=list)
    display: dict[str, str] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)
    timestamps: dict[str, str] = field(default_factory=dict)
    artifacts: dict[str, dict[str, str]] = field(default_factory=dict)
    model_snapshots: dict[str, str] = field(default_factory=dict)
    data_snapshots: dict[str, str] = field(default_factory=dict)
    fold_view_states: dict[str, dict[str, Any]] = field(default_factory=dict)
    current_id: Optional[str] = None
    viewing_id: Optional[str] = None

    @staticmethod
    def label_for_header(header: str) -> str:
        header_lower = header.strip().lower()
        if header_lower.startswith("genai: generating"):
            return "Generate"
        if header_lower.startswith("genai: requesting feedback"):
            return "Ask"
        if header_lower.startswith("solve:"):
            return "Solve"
        if header_lower.startswith("export model"):
            return "Export"
        if header_lower.startswith("genai:"):
            return "GenAI"
        return "Session"

    def make_display(self, timestamp: str, label: str, exclude_session_id: Optional[str] = None) -> str:
        base = f"{timestamp} • {label}"
        existing = {display for sid, display in self.display.items() if sid != exclude_session_id}
        if base not in existing:
            return base
        suffix = 2
        while True:
            candidate = f"{base} ({suffix})"
            if candidate not in existing:
                return candidate
            suffix += 1

    def begin(self, header: str, created_at: datetime) -> tuple[str, str]:
        timestamp = created_at.strftime("%Y-%m-%d %H:%M:%S")
        label = self.label_for_header(header)
        display = self.make_display(timestamp, label)
        session_id = created_at.strftime("%Y-%m-%d %H:%M:%S.%f")
        self.sessions[session_id] = (header + "\n") if header else ""
        self.display[session_id] = display
        self.labels[session_id] = label
        self.timestamps[session_id] = timestamp
        self.artifacts.setdefault(session_id, {})
        self.ids.insert(0, session_id)
        return session_id, display

    def append(self, text: str, session_id: Optional[str] = None) -> Optional[str]:
        sid = session_id or self.current_id
        if sid:
            self.sessions[sid] = self.sessions.get(sid, "") + text
        return sid

    def remove(self, session_id: str, index: int) -> None:
        self.ids.pop(index)
        self.sessions.pop(session_id, None)
        self.display.pop(session_id, None)
        self.labels.pop(session_id, None)
        self.timestamps.pop(session_id, None)
        self.artifacts.pop(session_id, None)
        self.model_snapshots, self.data_snapshots = self.prune_snapshots(
            self.artifacts, self.model_snapshots, self.data_snapshots
        )
        if self.current_id == session_id:
            self.current_id = None
        if self.viewing_id == session_id:
            self.viewing_id = None

    def rename(self, session_id: str, label: str) -> str:
        timestamp = self.timestamps.get(session_id, session_id)
        display = self.make_display(timestamp, label, exclude_session_id=session_id)
        self.labels[session_id] = label
        self.display[session_id] = display
        return display

    def select(self, session_id: Optional[str], *, make_current: bool = False) -> None:
        self.viewing_id = session_id
        if session_id is not None and (make_current or not self.current_id):
            self.current_id = session_id

    def clear_history(self) -> None:
        self.sessions.clear()
        self.ids.clear()
        self.display.clear()
        self.labels.clear()
        self.timestamps.clear()
        self.artifacts.clear()
        self.fold_view_states.clear()
        self.current_id = None
        self.viewing_id = None

    def to_payload(self, model_file: Optional[str], data_file: Optional[str], saved_at: str) -> dict[str, Any]:
        return {
            "output_sessions": self.sessions,
            "output_session_ids": self.ids,
            "output_session_display": self.display,
            "output_session_label": self.labels,
            "output_session_timestamp": self.timestamps,
            "output_session_artifacts": self.artifacts,
            "model_snapshots": self.model_snapshots,
            "data_snapshots": self.data_snapshots,
            "current_output_session_id": self.current_id,
            "viewing_output_session_id": self.viewing_id,
            "model_file": model_file,
            "data_file": data_file,
            "fold_view_states": self.fold_view_states,
            "saved_at": saved_at,
        }

    @classmethod
    def from_payload(
        cls, payload: dict[str, Any], current_id: Optional[str], viewing_id: Optional[str]
    ) -> "_OutputSessionState":
        return cls(
            sessions=payload.get("output_sessions", {}) or {},
            ids=payload.get("output_session_ids", []) or [],
            display=payload.get("output_session_display", {}) or {},
            labels=payload.get("output_session_label", {}) or {},
            timestamps=payload.get("output_session_timestamp", {}) or {},
            artifacts=_normalize_session_artifacts(payload.get("output_session_artifacts")),
            model_snapshots=_normalize_session_snapshots(payload.get("model_snapshots")),
            data_snapshots=_normalize_session_snapshots(payload.get("data_snapshots")),
            current_id=payload.get("current_output_session_id") or current_id,
            viewing_id=payload.get("viewing_output_session_id") or viewing_id,
        )

    @staticmethod
    def snapshot_hash(content: str) -> str:
        return f"sha256:{hashlib.sha256(content.encode('utf-8')).hexdigest()}"

    @staticmethod
    def record_artifacts(
        artifacts: dict[str, dict[str, str]],
        model_snapshots: dict[str, str],
        data_snapshots: dict[str, str],
        session_id: str,
        model_text: Any,
        data_text: Any,
    ) -> None:
        artifact = dict(artifacts.get(session_id, {}))
        if model_text is not _SESSION_ARTIFACT_UNSET:
            content = str(model_text)
            content_hash = _OutputSessionState.snapshot_hash(content)
            model_snapshots[content_hash] = content
            artifact["model_hash"] = content_hash
        if data_text is not _SESSION_ARTIFACT_UNSET:
            content = str(data_text)
            content_hash = _OutputSessionState.snapshot_hash(content)
            data_snapshots[content_hash] = content
            artifact["data_hash"] = content_hash
        artifacts[session_id] = artifact

    @staticmethod
    def prune_snapshots(
        artifacts: dict[str, dict[str, str]], model_snapshots: dict[str, str], data_snapshots: dict[str, str]
    ) -> tuple[dict[str, str], dict[str, str]]:
        model_hashes = {artifact.get("model_hash") for artifact in artifacts.values()}
        data_hashes = {artifact.get("data_hash") for artifact in artifacts.values()}
        return (
            {key: value for key, value in model_snapshots.items() if key in model_hashes},
            {key: value for key, value in data_snapshots.items() if key in data_hashes},
        )

    @staticmethod
    def store_fold_state(states: dict[str, dict[str, Any]], path: str, folded_lines: set[int], *, touch: bool) -> None:
        key = _fold_state_key(path)
        previous = states.get(key, {})
        if not touch and not previous and not folded_lines:
            return
        edited_at = datetime.now(timezone.utc).isoformat() if touch else str(previous.get("edited_at") or "")
        states[key] = {"folded_lines": sorted(int(line) for line in folded_lines), "edited_at": edited_at}
        while len(states) > MAX_FOLD_VIEW_STATES:
            oldest_key = min(states, key=lambda state_key: (str(states[state_key].get("edited_at") or ""), state_key))
            del states[oldest_key]

    @staticmethod
    def normalize_fold_view_states(raw_states: Any) -> dict[str, dict[str, Any]]:
        states: dict[str, dict[str, Any]] = {}
        for path, state in (raw_states or {}).items():
            if not isinstance(path, str) or not isinstance(state, dict):
                continue
            raw_lines = state.get("folded_lines", [])
            if not isinstance(raw_lines, list):
                continue
            lines = sorted({line for line in raw_lines if isinstance(line, int) and line > 0})
            states[_fold_state_key(path)] = {"folded_lines": lines, "edited_at": str(state.get("edited_at") or "")}
        return dict(
            sorted(states.items(), key=lambda item: (item[1]["edited_at"], item[0]), reverse=True)[:MAX_FOLD_VIEW_STATES]
        )


def _normalize_session_snapshots(raw_snapshots: Any) -> dict[str, str]:
    return {str(content_hash): str(content) for content_hash, content in (raw_snapshots or {}).items()}


def _normalize_session_artifacts(raw_artifacts: Any) -> dict[str, dict[str, str]]:
    return {
        str(session_id): {key: str(artifact[key]) for key in ("model_hash", "data_hash") if key in artifact}
        for session_id, artifact in (raw_artifacts or {}).items()
        if isinstance(artifact, dict)
    }


def _fold_state_key(path: str) -> str:
    return os.path.normcase(os.path.abspath(os.path.expanduser(path)))


class _StatusVarProxy:
    """Adapter that preserves StringVar-like status_var.set(...) writes."""

    def __init__(self, setter: Callable[[str], None], getter: Callable[[], str]) -> None:
        self._setter = setter
        self._getter = getter

    def set(self, value: str) -> None:
        self._setter(value)

    def get(self) -> str:
        return self._getter()


class OPLIDE(TkinterDnD.Tk):
    """
    Main class for the Rhetor IDE. Handles UI setup, event binding, and core logic.
    """

    def __init__(self, debug: bool = False) -> None:
        super().__init__()
        # Whether the IDE was launched with debug/verbose CLI flags
        self.debug = bool(debug)
        self.title("Rhetor")
        self._configure_macos_application_identity("Rhetor")
        self.geometry("1150x700")
        self._model_editor_state = _EditorBufferState()
        self._data_editor_state = _EditorBufferState()
        self.current_font_size = 12
        self.editor_font_family = tkfont.nametofont("TkFixedFont").actual("family")
        self.interface_font_family = tkfont.nametofont("TkDefaultFont").actual("family")
        self.interface_button_font = "TkDefaultFont"
        self.solver = tk.StringVar(value="gurobi")  # 'gurobi' or 'highs'
        self.theme_var = tk.StringVar(value=_LIGHT_THEME)
        self.show_genai_panel_var = tk.BooleanVar(value=True)

        # Solver process
        self._solver_ipc = _SolverProcessState()
        self._solver_stop_requested = False
        self._current_solver_choice: str = "gurobi"
        self._solver_progress_window: Optional[tk.Toplevel] = None
        self._solver_progress_canvas: Optional[tk.Canvas] = None
        self._solver_progress_stats_frame: Optional[ttk.Frame] = None
        self._solver_progress_status_var: Optional[tk.StringVar] = None
        self._solver_progress_stat_vars: dict[str, tk.StringVar] = {}
        self._solver_progress_samples: list[dict[str, Any]] = []
        self._solver_progress_pending_sample: Optional[dict[str, Any]] = None
        self._solver_progress_update_after_id: Optional[str] = None
        self._solver_progress_rolling_seconds = 120.0

        # --- Run timer (status bar elapsed time while solving) ---
        self._run_started_at: Optional[float] = None
        self._run_timer_after_id: Optional[str] = None
        self._run_status_base: str = "Solving model..."
        self._initial_main_pane_ratio_applied = False
        self._initial_genai_panel_width = 300
        self._side_panel_width = 300
        self._genai_panel_visible = True
        self._panel_resize_after_id: Optional[str] = None
        self._genai_diff_preview_window: Optional[tk.Toplevel] = None
        self._genai_diff_preview_notebook: Optional[ttk.Notebook] = None
        self._genai_diff_preview_texts: dict[str, tk.Text] = {}
        self._exemplar_search_cleanup: Optional[Callable[[Any], None]] = None
        self._exemplar_save_state = _ExemplarSaveState()

        # --- Highlight scheduling (prevents UI lag on large files) ---
        self._highlight_debounce_ms = 150  # fast pass while typing
        self._highlight_validate_idle_ms = 800  # expensive lex/parse after idle

        # GenAI selection state
        self.genai_selection_var = tk.StringVar(value="")  # format: "provider|model"
        self.genai_provider: Optional[str] = None
        self.genai_model: Optional[str] = None
        self._genai_provider_models: dict[str, list[str]] = {}
        self._genai_loading: bool = False
        self.genai_panel_mode_var = tk.StringVar(value="generate")
        self.genai_attach_output_var = tk.BooleanVar(value=False)
        self.genai_prompt_title_var = tk.StringVar(value="Describe the optimization problem")
        self.genai_submit_label_var = tk.StringVar(value="Generate")
        self.genai_context_var = tk.StringVar(value="No GenAI model selected")
        self.genai_pending_var = tk.StringVar(value="")
        self._genai_attachments = _GenAIAttachments()
        self._genai_revisions = _GenAIRevisionState()

        self._session_state = _OutputSessionState()
        self._active_operation: Optional[_ForegroundOperation] = None

        desired_theme, loaded_settings = self._initialize_preferences()

        self.style = tb.Style(theme=_LIGHT_THEME)
        text_padding = self.style.scaling.logical(5)
        self.option_add("*Text.padX", text_padding, "widgetDefault")
        self.option_add("*Text.padY", text_padding, "widgetDefault")
        self.option_add("*Listbox.borderWidth", text_padding, "widgetDefault")
        self.option_add("*Listbox.relief", tk.FLAT, "widgetDefault")

        self._set_icon()
        self._setup_menu()
        # Build GenAI model menus asynchronously
        self._build_genai_model_menus_async()
        self._setup_panes()
        self._setup_status_bar()
        self._setup_tag_configs()
        # Apply theme-specific colors
        self._apply_theme_colors()

        # Apply saved theme after widgets exist
        if desired_theme in (_LIGHT_THEME, _DARK_THEME) and desired_theme != self.theme_var.get():
            self.set_theme(desired_theme)

        # Load previous IDE session if present in current working directory
        try:
            self._load_session()
        except Exception:
            pass
        self._mark_editor_baselines_saved()

        # Initial status update
        self._update_caret_position(self.model_text)

        # Global shortcuts
        self._bind_shortcuts()
        self._setup_file_drop_targets()

        # Save settings on close
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._register_macos_quit_handler()
        self.after(0, self._stabilize_initial_side_panel_width)
        self.bind("<Configure>", self._on_window_resize, add="+")
        self._ide_bridge = RhetorIDEBridge()
        try:
            self._ide_bridge.start()
            self.after(50, self._poll_ide_bridge)
        except OSError as exc:
            logging.getLogger(__name__).warning("Could not start Rhetor IDE MCP bridge: %s", exc)

    def _editor_state_for_widget(self, text_widget: tk.Text) -> _EditorBufferState:
        if text_widget is self.model_text:
            return self._model_editor_state
        if text_widget is self.data_text:
            return self._data_editor_state
        raise ValueError("Unknown editor widget")

    def _poll_ide_bridge(self) -> None:
        """Dispatch pending MCP bridge requests on Tk's event thread."""
        if getattr(self, "_shutting_down", False):
            return
        self._ide_bridge.process_pending(self._handle_ide_bridge_request)
        self.after(50, self._poll_ide_bridge)

    def _handle_ide_bridge_request(
        self,
        method: str,
        path: str,
        payload: Optional[dict[str, Any]],
        cancelled: Optional[threading.Event] = None,
    ) -> dict[str, Any]:
        """Read or update the model and data editors for an MCP request."""
        if path != "/editors":
            raise ValueError(f"Unknown Rhetor IDE bridge path: {path}")
        if method == "GET":
            return OPLIDE._editor_buffer_texts(self)
        if method != "PUT" or payload is None:
            raise ValueError(f"Unsupported Rhetor IDE bridge method: {method}")
        return OPLIDE._update_ide_bridge_editors(self, payload, cancelled)

    def _update_ide_bridge_editors(self, payload: dict[str, Any], cancelled: Optional[threading.Event]) -> dict[str, Any]:
        updates = (("model_text", self.model_text, False), ("data_text", self.data_text, True))
        for payload_field, _text_widget, _is_data in updates:
            if payload_field in payload and not isinstance(payload[payload_field], str):
                raise ValueError(f"{payload_field} must be a string")

        changed = [field for field, _, _ in updates if field in payload]
        if not changed:
            raise ValueError("Supply model_text, data_text, or both")
        if not self._resolve_editor_replacement(
            "Update from MCP",
            model="model_text" in changed and payload.get("model_text") != self._get_editor_text(self.model_text),
            data="data_text" in changed and payload.get("data_text") != self._get_editor_text(self.data_text),
            cancelled=cancelled.is_set if cancelled is not None else None,
        ) or (cancelled is not None and cancelled.is_set()):
            raise ValueError("Editor update cancelled by user or request timeout")

        for payload_field, text_widget, is_data in updates:
            if payload_field not in payload:
                continue
            OPLIDE._replace_editor_buffer(self, text_widget, payload[payload_field], is_data=is_data)
        self.status_var.set("Updated from MCP")
        return {"updated": changed, **OPLIDE._editor_buffer_texts(self)}

    def _editor_buffer_texts(self) -> dict[str, str]:
        return {
            "model_text": self._get_editor_text(self.model_text),
            "data_text": self._get_editor_text(self.data_text),
        }

    def _replace_editor_buffer(self, text_widget: tk.Text, text: str, *, is_data: bool) -> None:
        text_widget.delete("1.0", tk.END)
        text_widget.insert("1.0", text)
        self._on_text_change(text_widget, is_data)

    def _initialize_preferences(self) -> tuple[Any, dict[str, Any]]:
        self._init_settings_storage()
        loaded_settings = self._load_settings()
        if not isinstance(loaded_settings, dict):
            loaded_settings = {}

        preferences = _parse_ide_preferences(loaded_settings, self.current_font_size, self.debug)
        self.current_font_size = preferences.font_size
        if preferences.solver is not None:
            self.solver.set(preferences.solver)
            self._current_solver_choice = preferences.solver

        self.verbose_llm_var = tk.BooleanVar(value=preferences.verbose_llm_logs)
        self.display_solver_progress_var = tk.BooleanVar(value=preferences.display_solver_progress)
        self.font_size_var = tk.IntVar(value=self.current_font_size)

        self._genai_methods = list(GENAI_METHODS)
        self.genai_method_var = tk.StringVar(value=preferences.genai_method)
        self._desired_genai_provider: Optional[str] = None
        self._desired_genai_model: Optional[str] = None
        self._restore_genai_selection(loaded_settings.get("genai-selection"))
        return preferences.theme, loaded_settings

    def _restore_genai_selection(self, saved_selection: Any) -> None:
        selection = _parse_genai_selection(saved_selection)
        if selection is not None:
            self._desired_genai_provider, self._desired_genai_model = selection
            self.genai_selection_var.set("|".join(selection))

    def _register_macos_quit_handler(self) -> None:
        """Route macOS app-menu Quit through the IDE close handler."""
        if sys.platform != "darwin":
            return
        try:
            self.createcommand("::pyopl_macos_quit", self._on_close)
            self.tk.call("proc", "::tk::mac::Quit", "", "::pyopl_macos_quit")
        except Exception:
            pass

    def _configure_macos_application_identity(self, app_name: str) -> None:
        """Best-effort macOS app naming so the menu bar does not keep the generic Python label."""
        if sys.platform != "darwin":
            return
        try:
            self.tk.call("tk", "appname", app_name)
        except Exception:
            pass
        try:
            import ctypes

            objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")

            objc.objc_getClass.restype = ctypes.c_void_p
            objc.objc_getClass.argtypes = [ctypes.c_char_p]
            objc.sel_registerName.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]
            objc.objc_msgSend.restype = ctypes.c_void_p

            ns_process_info = objc.objc_getClass(b"NSProcessInfo")
            ns_string = objc.objc_getClass(b"NSString")
            sel_process_info = objc.sel_registerName(b"processInfo")
            sel_set_process_name = objc.sel_registerName(b"setProcessName:")
            sel_string_with_utf8 = objc.sel_registerName(b"stringWithUTF8String:")

            objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            process_info = objc.objc_msgSend(ns_process_info, sel_process_info)
            objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
            ns_app_name = objc.objc_msgSend(ns_string, sel_string_with_utf8, app_name.encode("utf-8"))
            objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            objc.objc_msgSend(process_info, sel_set_process_name, ns_app_name)

            ns_bundle = objc.objc_getClass(b"NSBundle")
            sel_main_bundle = objc.sel_registerName(b"mainBundle")
            objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            main_bundle = objc.objc_msgSend(ns_bundle, sel_main_bundle)
            if main_bundle:
                sel_info_dictionary = objc.sel_registerName(b"infoDictionary")
                sel_set_object = objc.sel_registerName(b"setObject:forKey:")
                info_dict = objc.objc_msgSend(main_bundle, sel_info_dictionary)
                for bundle_key in (b"CFBundleName", b"CFBundleDisplayName"):
                    objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
                    ns_key = objc.objc_msgSend(ns_string, sel_string_with_utf8, bundle_key)
                    objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
                    objc.objc_msgSend(info_dict, sel_set_object, ns_app_name, ns_key)
        except Exception:
            pass

    def _apply_macos_theme_appearance(self, theme_name: str) -> None:
        """Best-effort sync of the native macOS window chrome with the active app theme."""
        if sys.platform != "darwin":
            return
        try:
            import ctypes

            objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
            objc.objc_getClass.restype = ctypes.c_void_p
            objc.objc_getClass.argtypes = [ctypes.c_char_p]
            objc.sel_registerName.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]
            objc.objc_msgSend.restype = ctypes.c_void_p

            ns_app_class = objc.objc_getClass(b"NSApplication")
            ns_appearance_class = objc.objc_getClass(b"NSAppearance")
            ns_string_class = objc.objc_getClass(b"NSString")
            if not ns_app_class or not ns_appearance_class or not ns_string_class:
                return

            sel_shared_application = objc.sel_registerName(b"sharedApplication")
            sel_set_appearance = objc.sel_registerName(b"setAppearance:")
            sel_string_with_utf8 = objc.sel_registerName(b"stringWithUTF8String:")
            sel_appearance_named = objc.sel_registerName(b"appearanceNamed:")

            objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            ns_app = objc.objc_msgSend(ns_app_class, sel_shared_application)
            if not ns_app:
                return

            appearance_name = b"NSAppearanceNameDarkAqua" if theme_name == _DARK_THEME else b"NSAppearanceNameAqua"
            objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
            ns_appearance_name = objc.objc_msgSend(ns_string_class, sel_string_with_utf8, appearance_name)
            if not ns_appearance_name:
                return

            objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            appearance = objc.objc_msgSend(ns_appearance_class, sel_appearance_named, ns_appearance_name)
            objc.objc_msgSend(ns_app, sel_set_appearance, appearance)
        except Exception:
            pass

    # --- UI Setup Methods ---
    def _set_icon(self) -> None:
        """Set the application window icon if Pillow is available and the icon is present."""
        if PILImage and PILImageTk:
            try:
                import importlib.resources as pkg_resources

                try:
                    from importlib.resources import files

                    icon_path = files("pyopl.icon").joinpath("mindset.png")
                    with icon_path.open("rb") as icon_file:
                        img = PILImage.open(icon_file)
                        photo_image = PILImageTk.PhotoImage(img)
                        self.iconphoto(False, photo_image)
                except Exception:
                    with pkg_resources.path("pyopl.icon", "mindset.png") as icon_path:
                        img = PILImage.open(icon_path)
                        photo_image = PILImageTk.PhotoImage(img)
                        self.iconphoto(False, photo_image)
            except Exception as e:
                print(f"Error loading icon: {e}")
        else:
            print("Pillow not installed. Cannot set application icon.")

    def _setup_menu(self) -> None:
        """Create the application menu bar."""
        menubar = tk.Menu(self)
        self.menubar = menubar

        # File
        filemenu = tk.Menu(menubar, tearoff=0)
        filemenu.add_command(label="New Model", command=self.new_model, accelerator=self._accel("N"))
        filemenu.add_separator()
        filemenu.add_command(label="Open...", command=self.open_file, accelerator=self._accel("O"))
        filemenu.add_command(label="Retrieve Exemplar...", command=self.retrieve_exemplar)
        filemenu.add_separator()
        filemenu.add_command(label="Save", command=self.save_current_buffer, accelerator=self._accel("S"))
        filemenu.add_command(label="Save As...", command=self.save_current_buffer_as)
        filemenu.add_command(label="Save Exemplar...", command=lambda: self.after_idle(self.save_exemplar))
        filemenu.add_separator()
        filemenu.add_command(label="Import model...", command=self.import_model)
        filemenu.add_command(label="Export Model...", command=self.export_model)
        filemenu.add_separator()
        filemenu.add_command(label="Compare Models...", command=self.compare_models)
        filemenu.add_separator()
        filemenu.add_command(label="Clear Session...", command=self.new_session)
        if sys.platform != "darwin":
            filemenu.add_separator()
            filemenu.add_command(
                label="Exit" if sys.platform == "win32" else "Quit",
                command=self._on_close,
                accelerator=self._accel("Q"),
            )
        menubar.add_cascade(label="File", menu=filemenu)

        # Edit
        editmenu = tk.Menu(menubar, tearoff=0)
        editmenu.add_command(label="Undo", command=self._undo, accelerator=self._accel("Z"))
        editmenu.add_command(label="Redo", command=self._redo, accelerator=f"Shift+{self._accel('Z')}")
        editmenu.add_separator()
        editmenu.add_command(label="Cut", command=lambda: self._generate_edit_event("<<Cut>>"), accelerator=self._accel("X"))
        editmenu.add_command(label="Copy", command=lambda: self._generate_edit_event("<<Copy>>"), accelerator=self._accel("C"))
        editmenu.add_command(
            label="Paste", command=lambda: self._generate_edit_event("<<Paste>>"), accelerator=self._accel("V")
        )
        editmenu.add_separator()
        editmenu.add_command(label="Find...", command=self._open_find_replace_dialog, accelerator=self._accel("F"))
        editmenu.add_command(label="Replace...", command=lambda: self._open_find_replace_dialog(replace=True))
        editmenu.add_separator()
        editmenu.add_command(label="Toggle Comment", command=self._toggle_comment, accelerator=self._accel("/"))
        editmenu.add_command(label="Toggle Paragraph", command=self._toggle_paragraph, accelerator=self._accel("."))
        editmenu.add_separator()
        editmenu.add_command(label="Indent", command=self._indent_lines, accelerator=self._accel("]"))
        editmenu.add_command(label="Unindent", command=self._unindent_lines, accelerator=self._accel("["))
        menubar.add_cascade(label="Edit", menu=editmenu)

        # Run
        runmenu = tk.Menu(menubar, tearoff=0)
        self.run_menu = runmenu
        runmenu.add_command(
            label="Solve",
            command=self.run_model,
            accelerator=self._accel("R"),
        )
        solver_menu = tk.Menu(runmenu, tearoff=0)
        solver_menu.add_radiobutton(label="Gurobi", variable=self.solver, value="gurobi", command=self._on_solver_selected)
        solver_menu.add_radiobutton(label="HiGHS", variable=self.solver, value="highs", command=self._on_solver_selected)
        solver_menu.add_separator()
        solver_menu.add_checkbutton(
            label="Display Solver Progress",
            onvalue=True,
            offvalue=False,
            variable=self.display_solver_progress_var,
            command=self._on_display_solver_progress_toggled,
        )
        runmenu.add_cascade(label="Solver", menu=solver_menu)
        menubar.add_cascade(label="Solve", menu=runmenu)

        # GenAI (populated after discovery)
        self.genai_menu = tk.Menu(menubar, tearoff=0)
        self.genai_menu.add_command(label="Loading models...", state="disabled")
        menubar.add_cascade(label="GenAI", menu=self.genai_menu)

        # Settings
        settings_menu = tk.Menu(menubar, tearoff=0)

        # Font Size
        font_size_menu = tk.Menu(settings_menu, tearoff=0)
        for size, label in zip(
            [10, 12, 14, 16],
            ["Small (10)", "Medium (12)", "Large (14)", "Extra Large (16)"],
        ):
            font_size_menu.add_radiobutton(
                label=label,
                variable=self.font_size_var,
                value=size,
                command=self._make_change_font_cmd(size),
            )
        settings_menu.add_cascade(label="Font Size", menu=font_size_menu)

        # Theme
        theme_menu = tk.Menu(settings_menu, tearoff=0)
        theme_menu.add_radiobutton(
            label="Light",
            variable=self.theme_var,
            value=_LIGHT_THEME,
            command=self._make_theme_cmd(_LIGHT_THEME),
        )
        theme_menu.add_radiobutton(
            label="Dark",
            variable=self.theme_var,
            value=_DARK_THEME,
            command=self._make_theme_cmd(_DARK_THEME),
        )
        settings_menu.add_cascade(label="Theme", menu=theme_menu)

        menubar.add_cascade(label="Settings", menu=settings_menu)

        # Help
        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(
            label="User Guide",
            command=lambda: self._open_url("https://github.com/gwr3n/rhetor/blob/main/docs/PyOPL%20user%20guide.md"),
        )
        help_menu.add_command(
            label="Examples",
            command=lambda: self._open_url("https://github.com/gwr3n/rhetor/blob/main/docs/PyOPL%20examples%20overview.md"),
        )
        help_menu.add_command(
            label="GitHub",
            command=lambda: self._open_url("https://gwr3n.github.io/rhetor/"),
        )
        help_menu.add_separator()
        help_menu.add_command(label="About", command=self.show_about)
        menubar.add_cascade(label="Help", menu=help_menu)

        self.config(menu=menubar)

    def _find_run_stop_menu_index(self) -> Optional[int]:
        """
        Find the index of the Run/Stop menu entry by its label.
        This avoids relying on a fixed numeric index.
        """
        if not hasattr(self, "run_menu"):
            return None
        try:
            last = self.run_menu.index("end")
            if last is None:
                return None
            for i in range(int(last) + 1):
                try:
                    label = self.run_menu.entrycget(i, "label")
                except Exception:
                    continue
                if label in ("Solve", "Stop"):
                    return i
        except Exception:
            return None
        return None

    def _set_run_menu_running(self, running: bool) -> None:
        """Toggle Run/Stop menu item."""
        idx = self._find_run_stop_menu_index()
        if idx is None:
            return

        if running:
            # Requirement: Stop has no shortcut (clear displayed accelerator)
            self.run_menu.entryconfigure(
                idx,
                label="Stop",
                command=self.stop_model,
                accelerator="",
            )
        else:
            self.run_menu.entryconfigure(
                idx,
                label="Solve",
                command=self.run_model,
                accelerator=self._accel("R"),
            )

    def _ensure_no_active_operation(self, requested_label: str) -> bool:
        """Return True when no foreground operation is active; otherwise notify the user."""
        active = getattr(self, "_active_operation", None)
        if active is None:
            return True

        msg = f"{active.label} is already running. Wait for it to finish before starting {requested_label}."
        try:
            self.status_var.set(msg)
        except Exception:
            pass
        try:
            messagebox.showinfo(requested_label, msg)
        except Exception:
            pass
        return False

    def _start_foreground_operation(
        self,
        *,
        kind: str,
        label: str,
        header: str,
        status: str,
        solver_choice: Optional[str] = None,
        model_file: Optional[str] = None,
        data_file: Optional[str] = None,
        explain_after_solve: bool = False,
    ) -> Optional[_ForegroundOperation]:
        """Create a new output session and bind it to a single foreground operation."""
        if not self._ensure_no_active_operation(label):
            return None

        session_id = self._clear_output(header)
        operation = _ForegroundOperation(
            kind=kind,
            label=label,
            session_id=session_id,
            solver_choice=solver_choice,
            model_file=model_file,
            data_file=data_file,
            explain_after_solve=explain_after_solve,
        )
        self._active_operation = operation
        self.status_var.set(status)
        self._refresh_foreground_operation_ui()
        return operation

    def _finish_foreground_operation(self, operation: Optional[_ForegroundOperation]) -> None:
        """Clear the active foreground operation when the matching request completes."""
        if operation is None:
            return
        if getattr(self, "_active_operation", None) is operation:
            self._active_operation = None
            self._refresh_foreground_operation_ui()

    def _set_editors_locked(self, locked: bool) -> None:
        """Toggle the editor widgets between editable and read-only states."""
        desired = "disabled" if locked else "normal"
        for widget_name in ("model_text", "data_text"):
            widget = getattr(self, widget_name, None)
            if widget is None:
                continue
            try:
                if str(widget.cget("state")) != desired:
                    widget.config(state=desired)
            except Exception:
                pass

    def _refresh_foreground_operation_ui(self) -> None:
        """Refresh UI elements that depend on foreground-operation state."""
        self._set_editors_locked(getattr(self, "_active_operation", None) is not None)
        if getattr(self, "_genai_loading", False) and not getattr(self, "_genai_provider_models", None):
            try:
                self.genai_menu.delete(0, tk.END)
            except Exception:
                pass
            try:
                self.genai_menu.add_command(label="Loading models...", state="disabled")
                active = getattr(self, "_active_operation", None)
                if active is not None:
                    self.genai_menu.add_separator()
                    self.genai_menu.add_command(label=f"Interrupt {active.label}", command=self.interrupt_active_operation)
                self.menubar.entryconfig("GenAI", state="normal")
            except Exception:
                pass
            return
        if hasattr(self, "genai_menu"):
            self._populate_genai_model_menus(getattr(self, "_genai_provider_models", {}))
        if hasattr(self, "_refresh_genai_panel_state"):
            self._refresh_genai_panel_state()

    def interrupt_active_operation(self) -> None:
        """Interrupt the current foreground operation."""
        active = getattr(self, "_active_operation", None)
        if active is None:
            return
        if active.kind == "solve" and self._solver_ipc.process and self._solver_ipc.process.is_alive():
            self.stop_model()
            return

        active.cancel_requested = True
        self._append_output("\nOperation interrupted by user.\n", active.session_id)
        self.status_var.set(f"{active.label} interrupted.")
        self._finish_foreground_operation(active)

    def _accel(self, key: str) -> str:
        """Return platform-aware accelerator label."""
        return f"{'Cmd' if sys.platform == 'darwin' else 'Ctrl'}+{key}"

    def new_model(self) -> None:
        """Clear editors, reset file paths, and prepare for a new model."""
        if not self._ensure_no_active_operation("New Model"):
            return
        if not self._resolve_editor_replacement("New Model", model=True, data=True):
            return
        self.model_text.delete(1.0, tk.END)
        self.data_text.delete(1.0, tk.END)
        self._model_editor_state.path = None
        self._data_editor_state.path = None

        # Reset tab labels
        self.editor_notebook.tab(self.model_frame, text="Model")
        self.editor_notebook.tab(self.data_frame, text="Data")
        self.editor_notebook.select(self.model_frame)

        self.highlight(self.model_text)
        self.highlight(self.data_text, is_data=True)
        self._mark_editor_baselines_saved()
        self.status_var.set("New model created. Ready.")

        # Clear output with a message
        self.output_text.config(state="normal")
        self.output_text.delete("1.0", tk.END)
        self.output_text.insert(tk.END, "New model created. Ready.\n")
        self.output_text.config(state="disabled")

    def new_session(self) -> None:
        """Clear saved and in-memory session history and start a fresh session."""
        if not self._ensure_no_active_operation("New Session"):
            return
        if not messagebox.askyesno(
            "New Session",
            "Are you sure you want to proceed? This will clear the current editors and session history.",
        ):
            return
        if not self._resolve_editor_replacement("New Session", model=True, data=True):
            return
        try:
            OPLIDE._reset_editors_for_new_session(self)
            OPLIDE._clear_output_session_state(self)
            OPLIDE._remove_persisted_session(self)
            OPLIDE._clear_session_widgets(self)
            self.status_var.set("Session cleared.")
        except Exception as e:
            logging.getLogger(__name__).exception("Error while creating new session")
            try:
                messagebox.showerror("Session Error", f"Failed to clear session: {e}")
            except Exception:
                pass

    def _reset_editors_for_new_session(self) -> None:
        for text_widget in (self.model_text, self.data_text):
            try:
                text_widget.delete(1.0, tk.END)
            except Exception:
                pass
        self._model_editor_state.path = None
        self._data_editor_state.path = None
        self._mark_editor_baselines_saved()
        try:
            self.editor_notebook.tab(self.model_frame, text="Model")
            self.editor_notebook.tab(self.data_frame, text="Data")
            self.editor_notebook.select(self.model_frame)
        except Exception:
            pass
        try:
            self.highlight(self.model_text, is_data=False)
            self.highlight(self.data_text, is_data=True)
            self._update_caret_position(self.model_text)
        except Exception:
            pass

    def _clear_output_session_state(self) -> None:
        self._session_state.clear_history()

    def _remove_persisted_session(self) -> None:
        try:
            path = self._session_file_path()
            if os.path.exists(path):
                os.remove(path)
        except Exception:
            logging.getLogger(__name__).exception("Failed to remove .pyopl_session file during new_session")

    def _clear_session_widgets(self) -> None:
        listbox = getattr(self, "request_listbox", None)
        if listbox is not None:
            try:
                listbox.delete(0, tk.END)
            except Exception:
                pass
        output_text = getattr(self, "output_text", None)
        try:
            if output_text is not None and output_text.winfo_exists():
                output_text.config(state="normal")
                output_text.delete("1.0", tk.END)
                output_text.insert(tk.END, "Session cleared.\n")
                output_text.config(state="disabled")
        except Exception:
            pass

    def _setup_panes(self) -> None:
        """Set up vertical editor/output rows with independent top and bottom side panels."""
        editor_output_paned = tk.PanedWindow(
            self,
            orient=tk.VERTICAL,
            sashrelief=tk.FLAT,
            bd=0,
            bg="#e9ecef",
            sashwidth=6,
            showhandle=False,
            relief=tk.FLAT,
        )
        editor_output_paned.pack(fill=tk.BOTH, expand=1, padx=5, pady=5)

        self.editor_output_paned = editor_output_paned

        top_row_paned = tk.PanedWindow(
            editor_output_paned,
            orient=tk.HORIZONTAL,
            sashrelief=tk.FLAT,
            bd=0,
            bg="#e9ecef",
            sashwidth=6,
            showhandle=False,
            relief=tk.FLAT,
        )
        self.top_row_paned = top_row_paned
        editor_output_paned.add(top_row_paned, stretch="always")

        bottom_row_paned = tk.PanedWindow(
            editor_output_paned,
            orient=tk.HORIZONTAL,
            sashrelief=tk.FLAT,
            bd=0,
            bg="#e9ecef",
            sashwidth=6,
            showhandle=False,
            relief=tk.FLAT,
        )
        self.bottom_row_paned = bottom_row_paned
        editor_output_paned.add(bottom_row_paned, minsize=150)

        self._setup_editors(top_row_paned)
        self._setup_genai_panel(top_row_paned)
        self._setup_output(bottom_row_paned)
        self._setup_sessions_panel(bottom_row_paned)

        self.top_row_paned.bind("<Configure>", self._on_main_paned_configure, add="+")
        self.top_row_paned.bind("<ButtonRelease-1>", self._sync_side_panel_width_from_top, add="+")
        self.bottom_row_paned.bind("<ButtonRelease-1>", self._sync_side_panel_width_from_bottom, add="+")

    def _on_main_paned_configure(self, event: Optional[tk.Event] = None) -> None:
        """Apply the initial side-panel widths once the panes have real sizes."""
        if self._initial_main_pane_ratio_applied:
            return
        self._apply_initial_main_pane_ratio()

    def _apply_initial_main_pane_ratio(self) -> None:
        """Set the initial widths for the GenAI and session side panels."""
        if not hasattr(self, "top_row_paned") or not self.top_row_paned.winfo_exists():
            return
        try:
            self.update_idletasks()
            top_width = int(self.top_row_paned.winfo_width())
            bottom_width = int(self.bottom_row_paned.winfo_width()) if hasattr(self, "bottom_row_paned") else top_width
        except Exception:
            return
        if top_width <= 1 or bottom_width <= 1:
            return
        try:
            self._sync_side_panel_width(self._initial_genai_panel_width)
            self._initial_main_pane_ratio_applied = True
            self.after_idle(self._stabilize_initial_side_panel_width)
        except Exception:
            pass

    def _stabilize_initial_side_panel_width(self, attempts: int = 6) -> None:
        """Re-apply the startup side-panel width until Tk finishes settling geometry."""
        try:
            self.update_idletasks()
            self._sync_side_panel_width(self._initial_genai_panel_width)
            top_width = (
                int(self.genai_panel.winfo_width()) if hasattr(self, "genai_panel") else self._initial_genai_panel_width
            )
            bottom_width = (
                int(self.genai_sessions_panel.winfo_width())
                if hasattr(self, "genai_sessions_panel")
                else self._initial_genai_panel_width
            )
        except Exception:
            return
        if attempts <= 0:
            return
        if top_width != self._initial_genai_panel_width or bottom_width != self._initial_genai_panel_width:
            self.after(10, lambda: self._stabilize_initial_side_panel_width(attempts - 1))

    def _place_side_panel_width(self, paned: tk.PanedWindow, side_width: int) -> None:
        """Place a paned-window sash so the right pane gets a target width."""
        try:
            total_width = int(paned.winfo_width())
        except Exception:
            return
        if total_width <= 1:
            return
        try:
            sash_width = int(paned.cget("sashwidth"))
        except Exception:
            sash_width = 0
        left_width = max(200, total_width - int(side_width) - sash_width)
        try:
            paned.sash_place(0, left_width, 0)
        except Exception:
            pass

    def _sync_side_panel_width(self, side_width: int) -> None:
        """Keep the GenAI and session side panels at the same width."""
        if side_width <= 1:
            return
        self._side_panel_width = int(side_width)
        if self._genai_panel_visible and hasattr(self, "top_row_paned") and self.top_row_paned.winfo_exists():
            self._place_side_panel_width(self.top_row_paned, self._side_panel_width)
        if hasattr(self, "bottom_row_paned") and self.bottom_row_paned.winfo_exists():
            self._place_side_panel_width(self.bottom_row_paned, self._side_panel_width)

    def _sync_side_panel_width_from_top(self, event: Optional[tk.Event] = None) -> None:
        """After dragging the GenAI sash, mirror its width onto the session list."""
        if not self._genai_panel_visible or not hasattr(self, "genai_panel"):
            return
        try:
            self.update_idletasks()
            self._sync_side_panel_width(int(self.genai_panel.winfo_width()))
        except Exception:
            pass

    def _sync_side_panel_width_from_bottom(self, event: Optional[tk.Event] = None) -> None:
        """After dragging the session-list sash, mirror its width onto the GenAI panel."""
        if not hasattr(self, "genai_sessions_panel"):
            return
        try:
            self.update_idletasks()
            self._sync_side_panel_width(int(self.genai_sessions_panel.winfo_width()))
        except Exception:
            pass

    def _on_window_resize(self, event: Optional[tk.Event] = None) -> None:
        """Reapply the current side-panel width after top-level window resizes."""
        if event is not None and getattr(event, "widget", None) is not self:
            return
        if self._panel_resize_after_id is not None:
            try:
                self.after_cancel(self._panel_resize_after_id)
            except Exception:
                pass
        self._panel_resize_after_id = self.after(10, self._apply_panel_resize_sync)

    def _apply_panel_resize_sync(self) -> None:
        """Apply the current shared side-panel width after a debounced resize."""
        self._panel_resize_after_id = None
        try:
            self.update_idletasks()
            self._sync_side_panel_width(self._side_panel_width)
            self._sync_genai_mode_width()
        except Exception:
            pass

    def _on_genai_prompt_configure(self, event: Optional[tk.Event] = None) -> None:
        """Resync the segmented control after prompt widget size changes."""
        self.after_idle(self._sync_genai_mode_width)

    def _sync_genai_mode_width(self) -> None:
        """Match the segmented control width to the prompt text area."""
        if not hasattr(self, "genai_mode_frame") or not hasattr(self, "genai_prompt_text"):
            return
        try:
            prompt_width = int(self.genai_prompt_text.winfo_width())
            gap_width = 4 + (1 if (prompt_width - 4) % 2 else 0)
            self.genai_mode_frame.columnconfigure(1, minsize=gap_width)
            self.genai_mode_frame.grid_configure(padx=0)
        except Exception:
            pass

    def _get_selected_request_session_id(self) -> Optional[str]:
        """Return the currently selected session id from the request list."""
        try:
            sel = self.request_listbox.curselection()
            index = int(sel[0]) if sel else getattr(self, "_last_request_popup_index", None)
        except Exception:
            index = getattr(self, "_last_request_popup_index", None)
        if index is None or index < 0 or index >= len(self._session_state.ids):
            return None
        return self._session_state.ids[index]

    def _record_output_session_artifacts(
        self,
        session_id: Optional[str],
        model_text: Any = _SESSION_ARTIFACT_UNSET,
        data_text: Any = _SESSION_ARTIFACT_UNSET,
    ) -> None:
        """Associate a session with content-addressed model/data snapshots."""
        if not session_id:
            return
        _OutputSessionState.record_artifacts(
            self._session_state.artifacts,
            self._session_state.model_snapshots,
            self._session_state.data_snapshots,
            session_id,
            model_text,
            data_text,
        )

    @staticmethod
    def _session_snapshot_hash(content: str) -> str:
        return _OutputSessionState.snapshot_hash(content)

    def _prune_session_snapshots(self) -> None:
        self._session_state.model_snapshots, self._session_state.data_snapshots = _OutputSessionState.prune_snapshots(
            self._session_state.artifacts, self._session_state.model_snapshots, self._session_state.data_snapshots
        )

    def _snapshot_output_session_artifacts(self, session_id: Optional[str]) -> None:
        """Snapshot the current editor state for a session when possible."""
        if not session_id:
            return
        if not hasattr(self, "model_text") or not hasattr(self, "data_text"):
            return
        if self._text_too_large_for_highlight(self.data_text):
            logging.getLogger(__name__).info("Skipping in-memory session snapshot of large data file")
            return
        model_text = self.model_text.get("1.0", tk.END).rstrip("\n")
        data_text = self.data_text.get("1.0", tk.END).rstrip("\n")
        OPLIDE._record_output_session_artifacts(self, session_id, model_text=model_text, data_text=data_text)

    def _get_output_session_artifacts(self, session_id: Optional[str]) -> dict[str, str]:
        """Return the stored model/data snapshot content for a session."""
        if not session_id:
            return {}
        artifact = self._session_state.artifacts.get(session_id, {})
        resolved: dict[str, str] = {}
        model_hash = artifact.get("model_hash")
        data_hash = artifact.get("data_hash")
        if isinstance(model_hash, str) and model_hash in self._session_state.model_snapshots:
            resolved["model_text"] = self._session_state.model_snapshots[model_hash]
        if isinstance(data_hash, str) and data_hash in self._session_state.data_snapshots:
            resolved["data_text"] = self._session_state.data_snapshots[data_hash]
        return resolved

    def _show_session_model_preview(self) -> None:
        """Preview the selected session's model/data snapshot in a read-only window."""
        session_id = self._get_selected_request_session_id()
        artifacts = self._get_output_session_artifacts(session_id)
        has_model = "model_text" in artifacts
        has_data = "data_text" in artifacts
        model_text = str(artifacts.get("model_text", ""))
        data_text = str(artifacts.get("data_text", ""))
        if not has_model and not has_data:
            messagebox.showinfo("Models", "No saved model/data pair is associated with the selected session.")
            return
        try:
            window = tk.Toplevel(self)
            window.title("Preview Session Model")
            window.geometry("980x700")
            window.transient(self)
            window.rowconfigure(0, weight=1)
            window.columnconfigure(0, weight=1)
            notebook = ttk.Notebook(window)
            notebook.grid(row=0, column=0, sticky="nsew", padx=10, pady=(10, 8))
            preview_texts: dict[str, tk.Text] = {}
            for label, content, is_present in (("Model", model_text, has_model), ("Data", data_text, has_data)):
                if not is_present:
                    continue
                frame = ttk.Frame(notebook, padding=(0, 0, 0, 0))
                text_widget = self._create_diff_preview_text(frame)
                text_widget.configure(state="normal")
                text_widget.delete("1.0", tk.END)
                text_widget.insert(tk.END, content)
                text_widget.configure(state="disabled")
                notebook.add(frame, text=label)
                preview_texts[str(frame)] = text_widget
            notebook.bind(
                "<<NotebookTabChanged>>",
                lambda _event: self.after_idle(lambda: OPLIDE._expose_selected_diff_preview(notebook, preview_texts)),
                add="+",
            )
            ttk.Button(window, text="Close", command=window.destroy).grid(row=1, column=0, sticky="e", padx=10, pady=(0, 10))
        except Exception:
            pass

    def _show_session_model_diff(self) -> None:
        """Diff the selected session's model/data snapshot against the currently loaded editors."""
        session_id = self._get_selected_request_session_id()
        artifacts = self._get_output_session_artifacts(session_id)
        has_model = "model_text" in artifacts
        has_data = "data_text" in artifacts
        selected_model = str(artifacts.get("model_text", ""))
        selected_data = str(artifacts.get("data_text", ""))
        if not has_model and not has_data:
            messagebox.showinfo("Models", "No saved model/data pair is associated with the selected session.")
            return
        try:
            window = tk.Toplevel(self)
            window.title("Diff Against Current Model")
            window.geometry("980x700")
            window.transient(self)
            window.rowconfigure(0, weight=1)
            window.columnconfigure(0, weight=1)
            notebook = ttk.Notebook(window)
            notebook.grid(row=0, column=0, sticky="nsew", padx=10, pady=(10, 8))
            current_model = self.model_text.get("1.0", tk.END)
            current_data = self.data_text.get("1.0", tk.END)
            preview_texts: dict[str, tk.Text] = {}
            for label, current_text, selected_text, is_present in (
                ("Model", current_model, selected_model, has_model),
                ("Data", current_data, selected_data, has_data),
            ):
                if not is_present:
                    continue
                frame = ttk.Frame(notebook, padding=(0, 0, 0, 0))
                text_widget = self._create_diff_preview_text(frame)
                self._populate_diff_preview_text(text_widget, selected_text, current_text)
                notebook.add(frame, text=label)
                preview_texts[str(frame)] = text_widget
            notebook.bind(
                "<<NotebookTabChanged>>",
                lambda _event: self.after_idle(lambda: OPLIDE._expose_selected_diff_preview(notebook, preview_texts)),
                add="+",
            )
            ttk.Button(window, text="Close", command=window.destroy).grid(row=1, column=0, sticky="e", padx=10, pady=(0, 10))
        except Exception:
            pass

    def _restore_session_model(self) -> None:
        """Restore the selected session's model/data snapshot into the editors."""
        session_id = self._get_selected_request_session_id()
        artifacts = self._get_output_session_artifacts(session_id)
        has_model = "model_text" in artifacts
        has_data = "data_text" in artifacts
        model_text = str(artifacts.get("model_text", ""))
        data_text = str(artifacts.get("data_text", ""))
        if not has_model and not has_data:
            messagebox.showinfo("Models", "No saved model/data pair is associated with the selected session.")
            return
        if not messagebox.askyesno("Restore Model", "Restore the selected model/data pair into the editors?"):
            return
        if not self._resolve_editor_replacement("Restore Model", model=has_model, data=has_data):
            return
        if has_model:
            self.model_text.delete("1.0", tk.END)
            self.model_text.insert(tk.END, model_text)
            self._model_editor_state.path = None
        if has_data:
            self.data_text.delete("1.0", tk.END)
            self.data_text.insert(tk.END, data_text)
            self._data_editor_state.path = None
        if has_model:
            self.editor_notebook.tab(self.model_frame, text="Model: session snapshot")
        if has_data:
            self.editor_notebook.tab(self.data_frame, text="Data: session snapshot")
        self.highlight(self.model_text, is_data=False)
        self.highlight(self.data_text, is_data=True)
        self.status_var.set("Model restored from session")

    def _populate_request_context_menu(self, session_id: Optional[str]) -> None:
        """Populate the session list context menu."""
        try:
            self.request_context_menu.delete(0, tk.END)
        except Exception:
            pass
        artifacts = self._get_output_session_artifacts(session_id)
        has_artifacts = "model_text" in artifacts or "data_text" in artifacts
        self.request_context_menu.add_command(
            label="Preview",
            command=self._show_session_model_preview,
            state=("normal" if has_artifacts else "disabled"),
        )
        self.request_context_menu.add_command(
            label="Diff",
            command=self._show_session_model_diff,
            state=("normal" if has_artifacts else "disabled"),
        )
        self.request_context_menu.add_command(
            label="Restore",
            command=self._restore_session_model,
            state=("normal" if has_artifacts else "disabled"),
        )
        self.request_context_menu.add_separator()
        self.request_context_menu.add_command(label="Change label", command=self._rename_selected_request)
        self.request_context_menu.add_command(label="Delete entry", command=self._delete_selected_request)

    def _setup_editors(self, parent: tk.PanedWindow) -> None:
        """Create model and data editor frames inside a Notebook."""
        editor_frame = ttk.Frame(parent, relief=tk.FLAT, borderwidth=0)
        parent.add(editor_frame, stretch="always")

        # Notebook
        self.editor_notebook = ttk.Notebook(editor_frame)
        self.editor_notebook.pack(fill=tk.BOTH, expand=1)

        # Model editor
        self.model_frame = ttk.Frame(self.editor_notebook, style="Editor.TFrame")
        model_editor_container = ttk.Frame(self.model_frame, style="Editor.TFrame")
        model_editor_container.pack(fill=tk.BOTH, expand=1, padx=5, pady=_EDITOR_CONTAINER_PADDING)
        model_gutter_canvas = tk.Canvas(model_editor_container, width=48, highlightthickness=0, bd=0)
        model_gutter_canvas.pack(side=tk.LEFT, fill=tk.Y)
        self.model_text = scrolledtext.ScrolledText(
            model_editor_container,
            wrap=tk.NONE,
            undo=True,
            font=(self.editor_font_family, self.current_font_size),
            bg="#ffffff",
            fg="#212529",
            insertbackground="#212529",
            relief=tk.FLAT,
            bd=0,
        )
        self._replace_scrolled_text_vbar(self.model_text)
        self.model_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=1)
        self.model_gutter = _EditorGutter(self, self.model_text, model_gutter_canvas)
        self._overlay_scrollbar(self.model_text, self.model_text.vbar, on_scroll=self.model_gutter.schedule_redraw)

        def _on_model_changed(event: tk.Event) -> None:
            self._on_text_change(self.model_text, False)

        def _on_data_changed(event: tk.Event) -> None:
            self._on_text_change(self.data_text, True)

        self.model_text.bind("<KeyRelease>", _on_model_changed)
        self.model_text.bind("<ButtonRelease-1>", _on_model_changed)
        self.model_text.bind(
            "<B1-Motion>",
            lambda _event: self.after_idle(self._update_active_line_highlight, self.model_text),
            add="+",
        )
        self.model_text.bind("<<Modified>>", lambda _event: self._on_editor_modified(self.model_text))
        self.model_text.bind("<Control-Key-a>", self._select_all_model)

        # Data editor
        # Use the same styled frame for consistent background
        self.data_frame = ttk.Frame(self.editor_notebook, style="Editor.TFrame")
        data_editor_container = ttk.Frame(self.data_frame, style="Editor.TFrame")
        data_editor_container.pack(fill=tk.BOTH, expand=1, padx=5, pady=_EDITOR_CONTAINER_PADDING)
        data_gutter_canvas = tk.Canvas(data_editor_container, width=48, highlightthickness=0, bd=0)
        data_gutter_canvas.pack(side=tk.LEFT, fill=tk.Y)
        self.data_text = scrolledtext.ScrolledText(
            data_editor_container,
            wrap=tk.NONE,
            undo=True,
            font=(self.editor_font_family, self.current_font_size),
            bg="#ffffff",
            fg="#212529",
            insertbackground="#212529",
            relief=tk.FLAT,
            bd=0,
        )
        self._replace_scrolled_text_vbar(self.data_text)
        self.data_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=1)
        self.data_gutter = _EditorGutter(self, self.data_text, data_gutter_canvas)
        self._overlay_scrollbar(self.data_text, self.data_text.vbar, on_scroll=self.data_gutter.schedule_redraw)
        self.data_text.bind("<KeyRelease>", _on_data_changed)
        self.data_text.bind("<ButtonRelease-1>", _on_data_changed)
        self.data_text.bind(
            "<B1-Motion>",
            lambda _event: self.after_idle(self._update_active_line_highlight, self.data_text),
            add="+",
        )
        self.data_text.bind("<<Modified>>", lambda _event: self._on_editor_modified(self.data_text))
        self.data_text.bind("<Control-Key-a>", self._select_all_data)

        # Undo/Redo on widgets (overrides Text default bindings)
        self.model_text.bind("<Control-z>", self._undo_shortcut)
        self.model_text.bind("<Control-Shift-Z>", self._redo_shortcut)
        self.model_text.bind("<Control-Shift-z>", self._redo_shortcut)
        self.data_text.bind("<Control-z>", self._undo_shortcut)
        self.data_text.bind("<Control-Shift-Z>", self._redo_shortcut)
        self.data_text.bind("<Control-Shift-z>", self._redo_shortcut)
        if sys.platform == "darwin":
            self.model_text.bind("<Command-z>", self._undo_shortcut)
            self.model_text.bind("<Command-Shift-Z>", self._redo_shortcut)
            self.data_text.bind("<Command-z>", self._undo_shortcut)
            self.data_text.bind("<Command-Shift-Z>", self._redo_shortcut)

        # Tabs
        self.editor_notebook.add(self.model_frame, text="Model")
        self.editor_notebook.add(self.data_frame, text="Data")

        # Update caret/highlighting when switching tabs
        self.editor_notebook.bind("<<NotebookTabChanged>>", self.on_tab_changed)

        for text_widget, gutter in (
            (self.model_text, self.model_gutter),
            (self.data_text, self.data_gutter),
        ):
            text_widget.bind("<Configure>", gutter.schedule_redraw, add="+")
            gutter.refresh()

        self.editor_frame = editor_frame

    def _setup_output(self, parent: tk.PanedWindow) -> None:
        """Create the output panel."""
        output_frame = tk.Frame(parent, bd=0, highlightthickness=1)
        self.output_frame = output_frame

        container = ttk.Frame(output_frame)
        container.pack(fill=tk.BOTH, expand=1)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(0, weight=1)

        # Output text
        left = ttk.Frame(container)
        self.output_text_container = left
        self._solver_log_text: Optional[scrolledtext.ScrolledText] = None
        left.grid(row=0, column=0, sticky="nsew")
        self.output_text = scrolledtext.ScrolledText(
            left,
            wrap=tk.WORD,
            height=12,
            font=(self.editor_font_family, self.current_font_size - 1),
            state="disabled",
            bg="#f8f9fa",
            fg="#212529",
            relief=tk.FLAT,
            bd=0,
            highlightthickness=0,
            padx=self.style.scaling.logical(5),
            pady=self.style.scaling.logical(5),
        )
        self._replace_scrolled_text_vbar(self.output_text)
        self.output_text.pack(fill=tk.BOTH, expand=1)
        self._overlay_scrollbar(self.output_text, self.output_text.vbar)

        parent.add(output_frame, minsize=150)

    def _show_solver_log_textbox(self) -> None:
        """Temporarily replace the persistent output pane with solver logs."""
        if not hasattr(self, "output_text_container"):
            return
        try:
            existing_log_text = self._solver_log_text
            if existing_log_text is not None and existing_log_text.winfo_exists():
                existing_log_text.config(state="normal")
                existing_log_text.delete("1.0", tk.END)
                existing_log_text.config(state="disabled")
                return
        except Exception:
            self._solver_log_text = None

        try:
            if hasattr(self, "output_text") and self.output_text.winfo_exists():
                self.output_text.pack_forget()
        except Exception:
            pass

        try:
            log_text = scrolledtext.ScrolledText(
                self.output_text_container,
                wrap=tk.WORD,
                height=12,
                font=(self.editor_font_family, self.current_font_size - 1),
                state="disabled",
                bg="#f8f9fa",
                fg="#212529",
                relief=tk.FLAT,
                bd=0,
                highlightthickness=0,
                padx=self.style.scaling.logical(5),
                pady=self.style.scaling.logical(5),
            )
            self._replace_scrolled_text_vbar(log_text)
            log_text.pack(fill=tk.BOTH, expand=1)
            self._overlay_scrollbar(log_text, log_text.vbar)
            self._solver_log_text = log_text
            self._apply_theme_colors()
        except Exception:
            self._solver_log_text = None
            try:
                self._destroy_scrolled_text(log_text)
                self.output_text.pack(fill=tk.BOTH, expand=1)
            except Exception:
                pass

    def _destroy_scrolled_text(self, text_widget: Any) -> None:
        """Destroy a ScrolledText widget and its wrapper frame when present."""
        if text_widget is None:
            return
        try:
            frame = getattr(text_widget, "frame", None)
            if frame is not None and frame.winfo_exists():
                frame.destroy()
                return
        except Exception:
            pass
        try:
            if text_widget.winfo_exists():
                text_widget.destroy()
        except Exception:
            pass

    def _append_solver_log_text(self, text: str) -> None:
        log_text = getattr(self, "_solver_log_text", None)
        if log_text is None:
            return
        try:
            if not log_text.winfo_exists():
                return
            log_text.config(state="normal")
            log_text.insert(tk.END, str(text))
            log_text.see(tk.END)
            log_text.config(state="disabled")
        except Exception:
            pass

    @staticmethod
    def _get_solver_log_text(ide: Any) -> str:
        log_text = getattr(ide, "_solver_log_text", None)
        if log_text is None:
            return ""
        try:
            return str(log_text.get("1.0", tk.END)).rstrip()
        except Exception:
            return ""

    def _restore_output_textbox(self) -> None:
        log_text = getattr(self, "_solver_log_text", None)
        if log_text is not None:
            self._destroy_scrolled_text(log_text)
        self._solver_log_text = None
        try:
            if hasattr(self, "output_text") and self.output_text.winfo_exists():
                self.output_text.pack(fill=tk.BOTH, expand=1)
            if hasattr(self, "output_text") and self.output_text.winfo_exists():
                session_id = self._session_state.viewing_id or self._session_state.current_id
                if session_id:
                    content = self._session_state.sessions.get(session_id, "")
                    self.output_text.config(state="normal")
                    self.output_text.delete("1.0", tk.END)
                    self.output_text.insert(tk.END, content)
                    self.output_text.see(tk.END)
                    self.output_text.config(state="disabled")
        except Exception:
            pass

    def _setup_genai_panel(self, parent: tk.PanedWindow) -> None:
        """Create the GenAI composer panel for the top row."""
        panel = ttk.Frame(parent, style="Sidebar.TFrame", width=300, padding=(5, 0, 5, 10))
        parent.add(panel, minsize=180)
        panel.pack_propagate(False)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(0, weight=1)
        self.genai_panel = panel

        composer_panel = ttk.Frame(panel, style="Sidebar.TFrame", padding=(0, 0, 0, 0))
        composer_panel.columnconfigure(0, weight=1)
        composer_panel.grid(row=0, column=0, sticky="nsew")

        mode_frame = ttk.Frame(composer_panel, style="Sidebar.TFrame")
        mode_frame.grid(row=1, column=0, sticky="ew")
        self.genai_mode_frame = mode_frame
        mode_frame.columnconfigure(0, weight=1, uniform="genai-mode")
        mode_frame.columnconfigure(1, minsize=4)
        mode_frame.columnconfigure(2, weight=1, uniform="genai-mode")
        mode_button_width = max(len("Generate"), len("Ask"))
        self.genai_generate_mode_button = ttk.Button(
            mode_frame,
            text="Generate",
            style="GenaiPanelModeActive.TButton",
            width=mode_button_width,
            command=lambda: self._set_genai_panel_mode("generate"),
        )
        self.genai_generate_mode_button.grid(row=0, column=0, sticky="ew")
        self.genai_ask_mode_button = ttk.Button(
            mode_frame,
            text="Ask",
            style="GenaiMode.TButton",
            width=mode_button_width,
            command=lambda: self._set_genai_panel_mode("ask"),
        )
        self.genai_ask_mode_button.grid(row=0, column=2, sticky="ew")

        def align_prompt_with_editor(event: tk.Event) -> None:
            # The notebook and sidebar share a top edge; include the editor inset below the tab strip.
            composer_panel.rowconfigure(1, minsize=event.y + _EDITOR_CONTAINER_PADDING)

        for tab in (self.model_frame, self.data_frame):
            tab.bind("<Configure>", align_prompt_with_editor, add="+")

        composer = ttk.Frame(composer_panel, style="Sidebar.TFrame")
        composer.grid(row=3, column=0, sticky="nsew", pady=(0, 0))
        composer.columnconfigure(0, weight=1)
        composer_panel.rowconfigure(3, weight=1)
        self.genai_prompt_text = scrolledtext.ScrolledText(
            composer,
            wrap=tk.WORD,
            height=12,
            font=(self.editor_font_family, self.current_font_size),
            relief=tk.FLAT,
            bd=0,
        )
        self._replace_scrolled_text_vbar(self.genai_prompt_text)
        self.genai_prompt_text.grid(row=0, column=0, sticky="nsew")
        self._overlay_scrollbar(self.genai_prompt_text, self.genai_prompt_text.vbar)
        self._genai_prompt_placeholder_active = False
        self._refresh_genai_prompt_placeholder()
        self.genai_prompt_text.edit_modified(False)
        self.genai_prompt_text.bind("<KeyPress>", self._on_genai_prompt_key)
        self.genai_prompt_text.bind("<Button-1>", self._on_genai_prompt_click)
        self.genai_prompt_text.bind("<B1-Motion>", self._on_genai_prompt_click)
        self.genai_prompt_text.bind("<Double-Button-1>", self._on_genai_prompt_click)
        self.genai_prompt_text.bind("<Triple-Button-1>", self._on_genai_prompt_click)
        self.genai_prompt_text.bind("<<Paste>>", self._clear_genai_prompt_placeholder)
        self.genai_prompt_text.bind("<<Cut>>", self._clear_genai_prompt_placeholder)
        self.genai_prompt_text.bind("<<Modified>>", self._on_genai_prompt_modified)
        self.genai_prompt_text.bind("<Control-Return>", self._submit_genai_from_event)
        self.genai_prompt_text.bind("<Command-Return>", self._submit_genai_from_event)
        self.genai_prompt_text.bind("<Configure>", self._on_genai_prompt_configure, add="+")
        composer.rowconfigure(0, weight=1)

        self.genai_attach_output_check = ttk.Checkbutton(
            composer,
            text="Attach output",
            variable=self.genai_attach_output_var,
            style="Sidebar.TCheckbutton",
        )
        self.genai_attach_output_check.grid(row=2, column=0, sticky="w", pady=(8, 0))

        attachments = ttk.Frame(composer, style="Sidebar.TFrame")
        attachments.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        attachments.columnconfigure(0, weight=1)
        self.genai_attachment_listbox = tk.Listbox(attachments, height=4, exportselection=False, activestyle="none")
        self.genai_attachment_listbox.grid(row=0, column=0, sticky="ew")
        with files("pyopl.icon").joinpath("attachments.png").open("rb") as icon_file:
            self._genai_attachment_image = tk.PhotoImage(data=icon_file.read()).subsample(16)
        self.genai_attachment_empty_icon = tk.Label(
            self.genai_attachment_listbox, image=self._genai_attachment_image, bd=0, highlightthickness=0
        )
        self.genai_attachment_menu = tk.Menu(self, tearoff=0)
        self.genai_attachment_menu.add_command(label="Attach images or short PDFs...", command=self._genai_add_images)
        self.genai_attachment_menu.add_command(label="Remove selected", command=self._genai_remove_selected_image)
        self.genai_attachment_menu.add_separator()
        self.genai_attachment_menu.add_command(label="Clear all", command=self._genai_clear_images)
        self._genai_attachment_dialog_pending = False
        self.genai_attachment_listbox.bind("<Button-3>", self._on_genai_attachment_right_click)
        self.genai_attachment_listbox.bind("<Double-Button-1>", self._on_genai_attachment_double_click)
        self.genai_attachment_empty_icon.bind("<Double-Button-1>", self._on_genai_attachment_double_click)
        self.genai_attachment_empty_icon.bind("<Button-3>", self._on_genai_attachment_right_click)
        if sys.platform == "darwin":
            self.genai_attachment_listbox.bind("<Button-2>", self._on_genai_attachment_right_click)
            self.genai_attachment_listbox.bind("<Control-Button-1>", self._on_genai_attachment_right_click)
            self.genai_attachment_empty_icon.bind("<Button-2>", self._on_genai_attachment_right_click)
            self.genai_attachment_empty_icon.bind("<Control-Button-1>", self._on_genai_attachment_right_click)

        pending = ttk.Frame(composer_panel, style="Sidebar.TFrame")
        pending.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        pending.columnconfigure(0, weight=1)
        self.genai_pending_frame = pending
        self.genai_pending_label = ttk.Label(pending, textvariable=self.genai_pending_var, style="SidebarSection.TLabel")
        self.genai_pending_label.grid(row=0, column=0, sticky="w")
        actions = ttk.Frame(pending, style="Sidebar.TFrame")
        actions.grid(row=1, column=0, sticky="e", pady=(6, 0))
        self.genai_preview_button = ttk.Button(actions, text="Review", command=self._show_pending_genai_diff_preview)
        self.genai_preview_button.grid(row=0, column=0)
        self.genai_apply_button = ttk.Button(actions, text="Apply", command=self._apply_pending_genai_revisions)
        self.genai_apply_button.grid(row=0, column=1, padx=(6, 0))
        self.genai_dismiss_button = ttk.Button(actions, text="Dismiss", command=self._clear_pending_genai_revisions)
        self.genai_dismiss_button.grid(row=0, column=2, padx=(6, 0))

        footer = ttk.Frame(composer_panel, style="Sidebar.TFrame")
        footer.grid(row=5, column=0, sticky="ew", pady=(10, 0))
        footer.columnconfigure(0, weight=1)
        self.genai_submit_button = ttk.Button(
            footer, textvariable=self.genai_submit_label_var, command=self._submit_genai_request
        )
        self.genai_submit_button.grid(row=0, column=0, sticky="e")

    def _setup_sessions_panel(self, parent: tk.PanedWindow) -> None:
        """Create the output-session list panel for the bottom row."""
        sessions_panel = ttk.Frame(parent, style="Sidebar.TFrame", width=300, padding=0)
        parent.add(sessions_panel, minsize=180)
        sessions_panel.pack_propagate(False)
        sessions_panel.columnconfigure(0, weight=1)
        sessions_panel.rowconfigure(0, weight=1)
        self.genai_sessions_panel = sessions_panel

        sessions_list = tk.Frame(sessions_panel, bd=0, highlightthickness=1)
        sessions_list.grid(row=0, column=0, sticky="nsew")
        sessions_list.columnconfigure(0, weight=1)
        sessions_list.rowconfigure(0, weight=1)
        self.sessions_surface = sessions_list

        self.request_listbox = tk.Listbox(
            sessions_list,
            exportselection=False,
            height=10,
            activestyle="none",
            borderwidth=self.style.scaling.logical(5),
            highlightthickness=0,
        )
        request_scroll = ttk.Scrollbar(sessions_list, orient=tk.VERTICAL, command=self.request_listbox.yview)
        self.request_listbox.configure(yscrollcommand=request_scroll.set)
        self.request_listbox.grid(row=0, column=0, sticky="nsew")
        self._overlay_scrollbar(self.request_listbox, request_scroll)

        self.request_listbox.bind("<<ListboxSelect>>", self._on_request_select)

        self.request_context_menu = tk.Menu(self, tearoff=0)
        self.request_listbox.bind("<Button-3>", self._on_request_right_click)
        if sys.platform == "darwin":
            self.request_listbox.bind("<Button-2>", self._on_request_right_click)
            self.request_listbox.bind("<Control-Button-1>", self._on_request_right_click)

        self._clear_pending_genai_revisions()
        self._refresh_genai_panel_state()

    def _set_genai_panel_visible(self, visible: bool) -> None:
        """Show or hide the top-row GenAI composer while keeping the session list visible."""
        visible = bool(visible)
        self.show_genai_panel_var.set(visible)
        if visible == self._genai_panel_visible:
            return
        self._genai_panel_visible = visible
        try:
            if visible:
                self.top_row_paned.add(self.genai_panel, minsize=180)
                self.update_idletasks()
                self._sync_side_panel_width(self._side_panel_width)
            else:
                self.top_row_paned.forget(self.genai_panel)
        except Exception:
            pass

    def _toggle_genai_panel_visibility(self) -> None:
        """Menu command for the GenAI composer visibility toggle."""
        self._set_genai_panel_visible(self.show_genai_panel_var.get())

    def _setup_status_bar(self) -> None:
        """Create a segmented status bar at the bottom of the window."""
        self.status_message_var = tk.StringVar(value="Ready")
        self.status_syntax_var = tk.StringVar(value="Syntax OK")
        self.status_caret_var = tk.StringVar(value="Ln 1, Col 0")
        self.status_solver_var = tk.StringVar(value="Solver: Gurobi")
        self.status_genai_var = tk.StringVar(value="GenAI: none")
        self.status_runtime_var = tk.StringVar(value="")
        self.status_var = _StatusVarProxy(self._set_status_message, lambda: self.status_message_var.get())

        status_bar = ttk.Frame(self, style="StatusBar.TFrame", padding=(6, 1))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        status_bar.columnconfigure(0, weight=1)
        self.status_bar = status_bar
        self.status_bar_labels: list[ttk.Label] = []

        segments: list[tuple[tk.StringVar, Literal["w", "e"], int]] = [
            (self.status_message_var, "w", 0),
            (self.status_syntax_var, "w", 1),
            (self.status_caret_var, "w", 2),
            (self.status_solver_var, "w", 3),
            (self.status_genai_var, "w", 4),
            (self.status_runtime_var, "e", 5),
        ]

        for idx, (var, anchor, column) in enumerate(segments):
            label = ttk.Label(
                status_bar,
                textvariable=var,
                anchor=anchor,
                style="StatusBar.TLabel" if column == 0 else "StatusBarMeta.TLabel",
            )
            label.grid(row=0, column=idx, sticky=("ew" if column == 0 else "w"), padx=((0, 0) if idx == 0 else (10, 0)))
            self.status_bar_labels.append(label)

        self._refresh_status_context()

    def _set_status_message(self, message: str) -> None:
        """Update the primary status message segment."""
        self.status_message_var.set(str(message or "Ready"))

    def _refresh_status_context(self) -> None:
        """Refresh footer context segments that derive from current IDE state."""
        solver_name = "Gurobi" if getattr(self, "solver", None) and self.solver.get() == "gurobi" else "HiGHS"
        self.status_solver_var.set(f"Solver: {solver_name}")
        provider = getattr(self, "genai_provider", None)
        model = getattr(self, "genai_model", None)
        method = self._label_for_method(self.genai_method_var.get()) if hasattr(self, "genai_method_var") else "SyntAGM"
        if provider and model:
            self.status_genai_var.set(f"GenAI: {provider} • {model} • {method}")
        else:
            self.status_genai_var.set("GenAI: none")

    def _on_solver_selected(self) -> None:
        """Persist solver menu selection and refresh dependent status UI."""
        solver_choice = self.solver.get() if hasattr(self, "solver") else "gurobi"
        if solver_choice in ("gurobi", "highs"):
            self._current_solver_choice = solver_choice
        self._refresh_status_context()
        self._save_settings()

    def _setup_tag_configs(self) -> None:
        """Configure syntax highlighting tags for editors."""
        self.model_text.tag_configure("CURRENT_LINE")
        self.data_text.tag_configure("CURRENT_LINE")
        for token, color in TOKEN_COLORS.items():
            self.model_text.tag_configure(token, foreground=color)
            self.data_text.tag_configure(token, foreground=color)
        # Error tag
        self.model_text.tag_configure("ERROR", background="#e06c75", foreground="black")
        self.data_text.tag_configure("ERROR", background="#e06c75", foreground="black")
        # Comments
        self.model_text.tag_configure("COMMENT", font=(self.editor_font_family, self.current_font_size, "italic"))

    def _on_genai_mode_changed(self) -> None:
        """Update composer copy when the GenAI panel mode changes."""
        self._refresh_genai_panel_state()

    def _refresh_genai_prompt_placeholder(self) -> None:
        hint = self.genai_prompt_title_var.get()
        if self._genai_prompt_placeholder_active:
            if self.genai_prompt_text.get("1.0", "end-1c") == hint:
                return
            self._clear_genai_prompt_placeholder()
        if not self.genai_prompt_text.get("1.0", "end-1c"):
            self.genai_prompt_text.insert("1.0", hint, ("genai_placeholder",))
            self.genai_prompt_text.mark_set(tk.INSERT, "1.0")
            self._genai_prompt_placeholder_active = True

    def _clear_genai_prompt_placeholder(self, _event: Optional[tk.Event] = None) -> None:
        if self._genai_prompt_placeholder_active:
            self._genai_prompt_placeholder_active = False
            self.genai_prompt_text.delete("1.0", tk.END)

    def _on_genai_prompt_key(self, event: tk.Event) -> Optional[str]:
        if not self._genai_prompt_placeholder_active:
            return None
        if event.char or event.keysym in ("BackSpace", "Delete"):
            self._clear_genai_prompt_placeholder()
            return None
        return "break"

    def _on_genai_prompt_click(self, _event: tk.Event) -> Optional[str]:
        if self._genai_prompt_placeholder_active:
            self.genai_prompt_text.focus_set()
            self.genai_prompt_text.mark_set(tk.INSERT, "1.0")
            return "break"
        return None

    def _on_genai_prompt_modified(self, _event: tk.Event) -> None:
        if self.genai_prompt_text.edit_modified():
            if not self._genai_prompt_placeholder_active:
                self._refresh_genai_prompt_placeholder()
            self.genai_prompt_text.edit_modified(False)

    def _set_genai_panel_mode(self, mode: str) -> None:
        """Switch the GenAI composer mode from the segmented control."""
        if mode not in ("generate", "ask"):
            return
        self.genai_panel_mode_var.set(mode)
        self._refresh_genai_panel_state()

    def _refresh_genai_mode_buttons(self) -> None:
        """Keep the segmented mode buttons visually aligned with the selected mode."""
        mode = self.genai_panel_mode_var.get() if hasattr(self, "genai_panel_mode_var") else "generate"
        if hasattr(self, "genai_generate_mode_button"):
            self.genai_generate_mode_button.configure(
                style=("GenaiPanelModeActive.TButton" if mode == "generate" else "GenaiMode.TButton")
            )
        if hasattr(self, "genai_ask_mode_button"):
            self.genai_ask_mode_button.configure(
                style=("GenaiPanelModeActive.TButton" if mode == "ask" else "GenaiMode.TButton")
            )

    def _refresh_genai_panel_state(self) -> None:
        """Refresh docked GenAI panel labels and enabled state."""
        mode = self.genai_panel_mode_var.get() if hasattr(self, "genai_panel_mode_var") else "generate"
        self._refresh_genai_mode_buttons()
        if mode == "ask":
            self.genai_prompt_title_var.set("Ask about the current model and data")
            self.genai_submit_label_var.set("Ask")
        else:
            self.genai_prompt_title_var.set("Describe the optimization problem")
            self.genai_submit_label_var.set("Generate")
        if getattr(self, "_genai_prompt_placeholder_active", False):
            OPLIDE._refresh_genai_prompt_placeholder(self)

        if hasattr(self, "genai_attach_output_check"):
            if mode == "ask":
                self.genai_attach_output_check.grid()
            else:
                self.genai_attach_output_check.grid_remove()

        empty_icon = getattr(self, "genai_attachment_empty_icon", None)
        if empty_icon is not None:
            if self._genai_attachments.paths:
                empty_icon.place_forget()
            else:
                empty_icon.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

        active = getattr(self, "_active_operation", None)
        composer_state = "normal" if active is None else "disabled"
        for widget_name in (
            "genai_prompt_text",
            "genai_attach_output_check",
            "genai_generate_mode_button",
            "genai_ask_mode_button",
            "genai_attachment_listbox",
        ):
            widget = getattr(self, widget_name, None)
            if widget is not None:
                widget.configure(state=composer_state)
        if hasattr(self, "genai_submit_button"):
            self._refresh_genai_submit_button(active)
        if hasattr(self, "status_genai_var"):
            self._refresh_status_context()

    def _refresh_genai_submit_button(self, active: Optional[_ForegroundOperation]) -> None:
        if active is not None and active.kind.startswith("genai"):
            self.genai_submit_label_var.set("Interrupt")
            self.genai_submit_button.configure(command=self.interrupt_active_operation, state="normal")
        elif active is None and self._exemplar_save_state.pending and not self._exemplar_save_state.cancel_requested:
            self.genai_submit_label_var.set("Interrupt")
            self.genai_submit_button.configure(command=self._interrupt_exemplar_preparation, state="normal")
        else:
            self.genai_submit_button.configure(
                command=self._submit_genai_request, state=("normal" if active is None else "disabled")
            )

    def _open_genai_panel(self, mode: str, initial_text: str = "") -> None:
        """Focus the docked GenAI composer and set its mode."""
        if mode not in ("generate", "ask"):
            mode = "generate"
        self._set_genai_panel_visible(True)
        self.genai_panel_mode_var.set(mode)
        self._refresh_genai_panel_state()
        if initial_text and hasattr(self, "genai_prompt_text"):
            self._clear_genai_prompt_placeholder()
            self.genai_prompt_text.delete("1.0", tk.END)
            self.genai_prompt_text.insert("1.0", initial_text)
        if hasattr(self, "genai_prompt_text"):
            self.genai_prompt_text.focus_set()

    def _clear_genai_composer(self) -> None:
        """Clear the docked GenAI composer state."""
        if hasattr(self, "genai_prompt_text"):
            self.genai_prompt_text.delete("1.0", tk.END)
            self._genai_prompt_placeholder_active = False
            self._refresh_genai_prompt_placeholder()
        self._genai_attachments.clear()
        self._refresh_genai_attachment_list()

    def _refresh_genai_attachment_list(self) -> None:
        """Refresh the composer attachment list."""
        if hasattr(self, "genai_attachment_listbox"):
            self.genai_attachment_listbox.delete(0, tk.END)
            for path in self._genai_attachments.paths:
                self.genai_attachment_listbox.insert(tk.END, self._genai_attachments.list_label(path))
        self._refresh_genai_panel_state()

    def _on_genai_attachment_double_click(self, _event: tk.Event) -> str:
        if self._genai_attachment_dialog_pending:
            return "break"
        self._genai_attachment_dialog_pending = True

        def open_dialog() -> None:
            try:
                self._genai_add_images()
            finally:
                self.after_idle(lambda: setattr(self, "_genai_attachment_dialog_pending", False))

        self.after_idle(open_dialog)
        return "break"

    def _genai_add_images(self) -> None:
        """Attach one or more visual files to the docked GenAI composer."""
        try:
            paths = filedialog.askopenfilenames(
                title="Attach images or short PDFs",
                filetypes=[
                    ("Images and short PDFs", "*.png *.jpg *.jpeg *.webp *.bmp *.gif *.tif *.tiff *.pdf"),
                    ("Image files", "*.png *.jpg *.jpeg *.webp *.bmp *.gif *.tif *.tiff"),
                    ("PDF files", "*.pdf"),
                    ("All files", "*.*"),
                ],
            )
        except Exception:
            paths = ()
        if not paths:
            return
        OPLIDE._add_genai_attachment_paths(self, [str(path) for path in paths])

    def _add_genai_attachment_paths(self, paths: list[str]) -> None:
        """Add supported visual paths to the docked GenAI composer."""
        self._genai_attachments.add_paths(
            paths,
            lambda message: messagebox.showerror("GenAI", message, parent=self),
            lambda message: messagebox.showwarning("GenAI", message, parent=self),
        )
        self._refresh_genai_attachment_list()

    def _genai_remove_selected_image(self) -> None:
        """Remove the selected attachment from the composer."""
        if not hasattr(self, "genai_attachment_listbox"):
            return
        sel = self.genai_attachment_listbox.curselection()
        if not sel:
            return
        idx = int(sel[0])
        self._genai_attachments.remove_at(idx)
        self._refresh_genai_attachment_list()

    def _genai_clear_images(self) -> None:
        """Clear all attached images from the composer."""
        self._genai_attachments.clear()
        self._refresh_genai_attachment_list()

    def _on_genai_attachment_right_click(self, event: Optional[tk.Event]) -> None:
        """Show attachment actions from the image list context menu."""
        if event is None or not hasattr(self, "genai_attachment_listbox"):
            return
        try:
            size = self.genai_attachment_listbox.size()
            self.genai_attachment_listbox.selection_clear(0, tk.END)
            selected_index: Optional[int] = None
            if size > 0:
                idx = int(self.genai_attachment_listbox.nearest(event.y))
                bbox = self.genai_attachment_listbox.bbox(idx)
                if bbox is not None:
                    x1, y1, width, height = bbox
                    if y1 <= event.y <= y1 + height and x1 <= event.x <= x1 + width:
                        self.genai_attachment_listbox.selection_set(idx)
                        self.genai_attachment_listbox.activate(idx)
                        selected_index = idx

            has_any = bool(self._genai_attachments.paths)
            self.genai_attachment_menu.entryconfigure(
                "Remove selected", state=("normal" if selected_index is not None else "disabled")
            )
            self.genai_attachment_menu.entryconfigure("Clear all", state=("normal" if has_any else "disabled"))
            self.genai_attachment_menu.tk_popup(event.x_root, event.y_root)
        finally:
            try:
                self.genai_attachment_menu.grab_release()
            except Exception:
                pass

    def _collect_genai_prompt_input(self) -> Optional[_PromptInput]:
        """Build PromptInput from the docked composer."""
        if not hasattr(self, "genai_prompt_text"):
            return None
        text_val = (
            ""
            if getattr(self, "_genai_prompt_placeholder_active", False)
            else self.genai_prompt_text.get("1.0", tk.END).rstrip()
        )
        prompt_input: Optional[_PromptInput]
        attachment_paths = self._genai_attachments.snapshot()
        if attachment_paths:
            prompt_input = {"text": text_val, "images": [{"path": path} for path in attachment_paths]}
        else:
            if not text_val.strip():
                return None
            prompt_input = text_val

        if (
            self.genai_panel_mode_var.get() == "ask"
            and hasattr(self, "genai_attach_output_var")
            and self.genai_attach_output_var.get()
        ):
            prompt_input = self._append_output_to_prompt_input(prompt_input, self._get_selected_output_session_text())
        return prompt_input

    def _get_selected_output_session_text(self) -> str:
        """Return the currently selected output session content, if any."""
        session_id: Optional[str] = None
        if hasattr(self, "request_listbox"):
            try:
                sel = self.request_listbox.curselection()
                if sel:
                    index = int(sel[0])
                    if 0 <= index < len(self._session_state.ids):
                        session_id = self._session_state.ids[index]
            except Exception:
                session_id = None
        if not session_id:
            session_id = self._session_state.viewing_id
        if not session_id:
            session_id = self._session_state.current_id
        if not session_id:
            return ""
        return str(self._session_state.sessions.get(session_id, "")).rstrip()

    def _append_output_to_prompt_input(self, prompt_input: _PromptInput, session_output: str) -> _PromptInput:
        """Append selected output history to the prompt text while preserving attachments."""
        output_text = str(session_output or "").rstrip()
        if not output_text:
            return prompt_input
        wrapped_output = f"<session_output>\n{output_text}\n</session_output>"
        if isinstance(prompt_input, dict):
            merged_input = dict(prompt_input)
            prompt_text = str(merged_input.get("text", "")).rstrip()
            merged_input["text"] = f"{prompt_text}\n\n{wrapped_output}" if prompt_text else wrapped_output
            return merged_input
        prompt_text = str(prompt_input).rstrip()
        return f"{prompt_text}\n\n{wrapped_output}" if prompt_text else wrapped_output

    def _submit_genai_from_event(self, event: Optional[tk.Event] = None) -> str:
        """Submit the active GenAI composer via keyboard."""
        self._submit_genai_request()
        return "break"

    def _selected_genai_method_supports_images(self) -> bool:
        """Return whether the selected GenAI method can consume attached images."""
        try:
            return self.genai_method_var.get() == "pyopl_generative"
        except Exception:
            return False

    def _submit_genai_request(self) -> None:
        """Dispatch the docked GenAI composer based on the selected mode."""
        if not self.genai_provider or not self.genai_model:
            messagebox.showwarning("GenAI", "No GenAI model selected.")
            return

        if self._genai_attachments.paths and not self._selected_genai_method_supports_images():
            method_label = self._label_for_method(self.genai_method_var.get())
            messagebox.showwarning(
                "GenAI",
                f"{method_label} does not support image attachments. Use SyntAGM or remove the attached images.",
            )
            return

        prompt_input = self._collect_genai_prompt_input()
        if prompt_input is None:
            self.status_var.set("GenAI: enter a prompt or attach an image")
            return

        if self.genai_panel_mode_var.get() == "ask":
            self._run_genai_feedback(prompt_input)
        else:
            self._run_genai_generate(prompt_input)

    def _set_pending_genai_revisions(self, pending: _PendingGenAIRevision) -> None:
        """Expose pending revised model/data through inline panel actions."""
        self._genai_revisions.set(pending)
        revised_model = bool(pending.revised_model)
        revised_data = bool(pending.revised_data)
        labels = []
        if revised_model:
            labels.append("model")
        if revised_data:
            labels.append("data")
        self.genai_pending_var.set(f"Pending revised {' and '.join(labels)} from Ask")
        if hasattr(self, "genai_pending_frame"):
            self.genai_pending_frame.grid()
        self._show_pending_genai_diff_preview()

    def _clear_pending_genai_revisions(self) -> None:
        """Hide inline revision actions when no revisions are pending."""
        self._genai_revisions.clear()
        self.genai_pending_var.set("")
        if hasattr(self, "genai_pending_frame"):
            self.genai_pending_frame.grid_remove()
        self._close_pending_genai_diff_preview()

    def _close_pending_genai_diff_preview(self) -> None:
        """Close the pending Ask revision preview window if it is open."""
        window = getattr(self, "_genai_diff_preview_window", None)
        self._genai_diff_preview_texts = {}
        self._genai_diff_preview_notebook = None
        self._genai_diff_preview_window = None
        if window is None:
            return
        try:
            if window.winfo_exists():
                window.destroy()
        except Exception:
            pass

    def _create_diff_preview_text(self, parent: ttk.Frame) -> tk.Text:
        """Create a read-only text widget for Ask revision previews."""
        container = ttk.Frame(parent, style="Review.TFrame")
        container.pack(fill=tk.BOTH, expand=1)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(0, weight=1)
        text_widget = tk.Text(
            container,
            wrap=tk.NONE,
            font=(self.editor_font_family, max(10, self.current_font_size - 1)),
            relief=tk.FLAT,
            bd=0,
            highlightthickness=0,
            padx=8,
            pady=8,
        )
        y_scroll = ttk.Scrollbar(container, orient=tk.VERTICAL, command=text_widget.yview)
        x_scroll = ttk.Scrollbar(container, orient=tk.HORIZONTAL, command=text_widget.xview)
        text_widget.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
        text_widget.grid(row=0, column=0, sticky="nsew")
        self._overlay_scrollbar(text_widget, y_scroll)
        self._overlay_scrollbar(text_widget, x_scroll, orient=tk.HORIZONTAL)
        return text_widget

    @staticmethod
    def _expose_selected_diff_preview(notebook: ttk.Notebook, preview_texts: dict[str, tk.Text]) -> None:
        """Invalidate the selected preview so Tk redraws it after a tab switch."""
        try:
            text_widget = preview_texts.get(str(notebook.select()))
            if text_widget is not None and text_widget.winfo_exists():
                text_widget.event_generate("<Expose>", when="tail")
        except tk.TclError:
            pass

    def _configure_diff_preview_tags(self, text_widget: tk.Text) -> None:
        """Match preview surfaces to the IDE while retaining diff highlights."""
        colors = OPLIDE._theme_palette(self.theme_var.get())
        if self.theme_var.get() == _DARK_THEME:
            add_bg = "#12261b"
            add_fg = "#7ee787"
            remove_bg = "#30151b"
            remove_fg = "#ffa198"
        else:
            add_bg = "#e6ffec"
            add_fg = "#1a7f37"
            remove_bg = "#ffebe9"
            remove_fg = "#cf222e"
        text_widget.configure(
            bg=colors["root_bg"],
            fg=colors["editor_fg"],
            highlightthickness=0,
            insertbackground=colors["caret_fg"],
            selectbackground=colors["list_select_bg"],
            selectforeground=colors["editor_fg"],
        )
        text_widget.tag_configure("diff_header", foreground=colors["sidebar_muted"])
        text_widget.tag_configure("diff_add", background=add_bg, foreground=add_fg)
        text_widget.tag_configure("diff_remove", background=remove_bg, foreground=remove_fg)
        text_widget.tag_configure("diff_context", foreground=colors["editor_fg"])

    def _populate_diff_preview_text(self, text_widget: tk.Text, original: str, revised: str) -> None:
        """Render a line-oriented diff preview into a read-only text widget."""
        self._configure_diff_preview_tags(text_widget)
        original_lines = original.splitlines()
        revised_lines = revised.splitlines()
        text_widget.configure(state="normal")
        text_widget.delete("1.0", tk.END)
        text_widget.insert(tk.END, "--- Historical\n", ("diff_header",))
        text_widget.insert(tk.END, "+++ Current\n\n", ("diff_header",))
        for line in difflib.ndiff(original_lines, revised_lines):
            if line.startswith("? "):
                continue
            if line.startswith("+ "):
                tag = "diff_add"
            elif line.startswith("- "):
                tag = "diff_remove"
            else:
                tag = "diff_context"
            text_widget.insert(tk.END, f"{line}\n", (tag,))
        text_widget.configure(state="disabled")

    def _show_pending_genai_diff_preview(self) -> None:
        """Show a VS Code-like diff preview for pending Ask revisions."""
        pending = self._genai_revisions.pending
        if pending is None:
            return
        try:
            self._ensure_pending_genai_diff_preview_window()
            window = self._genai_diff_preview_window
            preview_notebook = self._genai_diff_preview_notebook
            if window is None or preview_notebook is None:
                return
            notebook = cast(ttk.Notebook, preview_notebook)
            for tab_id in notebook.tabs():
                notebook.forget(tab_id)
            OPLIDE._populate_pending_genai_diff_tabs(self, notebook, pending)
            try:
                window.deiconify()
                window.lift()
                window.focus_force()
            except Exception:
                pass
        except Exception:
            pass

    def _ensure_pending_genai_diff_preview_window(self) -> None:
        if self._genai_diff_preview_window is not None and self._genai_diff_preview_window.winfo_exists():
            return
        window = tk.Toplevel(self)
        window.title("Review Changes")
        OPLIDE._theme_dialog(self, window)
        window.geometry("980x700")
        window.transient(self)
        window.rowconfigure(0, weight=1)
        window.columnconfigure(0, weight=1)
        notebook = ttk.Notebook(window, style="Review.TNotebook")
        notebook.grid(row=0, column=0, sticky="nsew", padx=10, pady=(10, 8))
        notebook.bind(
            "<<NotebookTabChanged>>",
            lambda _event: self.after_idle(
                lambda: OPLIDE._expose_selected_diff_preview(notebook, self._genai_diff_preview_texts)
            ),
            add="+",
        )
        footer = ttk.Frame(window, style="Review.TFrame")
        footer.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 10))
        footer.columnconfigure(0, weight=1)
        ttk.Button(footer, text="Close", command=window.withdraw).grid(row=0, column=1)
        ttk.Button(footer, text="Apply revisions", command=self._apply_pending_genai_revisions).grid(
            row=0, column=2, padx=(6, 0)
        )
        window.protocol("WM_DELETE_WINDOW", window.withdraw)
        self._genai_diff_preview_window = window
        self._genai_diff_preview_notebook = notebook
        self._genai_diff_preview_texts = {}

    def _populate_pending_genai_diff_tabs(self, notebook: ttk.Notebook, pending: _PendingGenAIRevision) -> None:
        tabs: list[tuple[str, str, str]] = []
        if pending.revised_model:
            tabs.append(("Model", pending.current_model, pending.revised_model))
        if pending.revised_data:
            tabs.append(("Data", pending.current_data, pending.revised_data))
        self._genai_diff_preview_texts = {}
        for label, original, revised in tabs:
            frame = ttk.Frame(notebook, style="Review.TFrame", padding=(0, 0, 0, 0))
            text_widget = self._create_diff_preview_text(frame)
            self._populate_diff_preview_text(text_widget, original, revised)
            notebook.add(frame, text=label)
            self._genai_diff_preview_texts[str(frame)] = text_widget

    def _apply_pending_genai_revisions(self) -> None:
        """Apply pending Ask revisions from the docked GenAI panel."""
        pending = self._genai_revisions.pending
        if pending is None or not self._resolve_editor_replacement(
            "Apply revisions", model=bool(pending.revised_model), data=bool(pending.revised_data)
        ):
            return
        try:
            applied = self._genai_revisions.apply(lambda pending: OPLIDE._apply_pending_revision(self, pending))
        except Exception as exc:
            logging.getLogger(__name__).exception("Failed to apply GenAI revisions")
            self.status_var.set("GenAI: failed to apply revisions")
            messagebox.showerror("GenAI Error", f"Failed to apply revisions:\n{_concise_genai_error(exc)}", parent=self)
            return
        if not applied:
            return

        self.status_var.set("GenAI: revisions applied")
        self._clear_pending_genai_revisions()
        try:
            self._save_session()
        except Exception:
            pass

    def _apply_pending_revision(self, pending: _PendingGenAIRevision) -> None:
        model_path = pending.model_path or self._model_editor_state.path or ""
        data_path = pending.data_path or self._data_editor_state.path or ""
        safe_ts = pending.safe_ts or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        tmp_dir = os.path.join(os.getcwd(), "tmp")
        os.makedirs(tmp_dir, exist_ok=True)
        model_tgt, data_tgt = _write_genai_revision_files(
            pending, tmp_dir, model_path, data_path, safe_ts, self.model_text.get("1.0", tk.END)
        )
        OPLIDE._apply_pending_revision_editors(
            self, pending.revised_model, pending.revised_data, model_tgt, data_tgt, pending.session_id
        )

    def _apply_pending_revision_editors(
        self,
        revised_model: str,
        revised_data: str,
        model_tgt: str,
        data_tgt: Optional[str],
        session_id: Optional[str],
    ) -> None:
        if revised_model:
            self.model_text.delete("1.0", tk.END)
            self.model_text.insert(tk.END, revised_model)
        if revised_data:
            self.data_text.delete("1.0", tk.END)
            self.data_text.insert(tk.END, revised_data)

        self._model_editor_state.path = model_tgt
        if data_tgt:
            self._data_editor_state.path = data_tgt
        self._record_output_session_artifacts(
            session_id,
            model_text=self.model_text.get("1.0", tk.END).rstrip("\n"),
            data_text=self.data_text.get("1.0", tk.END).rstrip("\n"),
        )

        self.editor_notebook.tab(self.model_frame, text=f"Model: {os.path.basename(self._model_editor_state.path or '')}")
        if data_tgt:
            self.editor_notebook.tab(self.data_frame, text=f"Data: {os.path.basename(self._data_editor_state.path or '')}")
        self.highlight(self.model_text, is_data=False)
        self.highlight(self.data_text, is_data=True)
        self._model_editor_state.saved_text = self._get_editor_text(self.model_text)
        if data_tgt:
            self._data_editor_state.saved_text = self._get_editor_text(self.data_text)
        self._append_output("\nRevisions applied to editors.\n", session_id)

    def _get_active_editor(self) -> scrolledtext.ScrolledText:
        """Return the currently active editor widget (model or data)."""
        try:
            idx = self.editor_notebook.index(self.editor_notebook.select())
            return self.model_text if idx == 0 else self.data_text
        except Exception:
            return self.model_text

    def _open_find_replace_dialog(self, replace: bool = False) -> None:
        """Open a modal Find/Replace dialog with optional regex support."""
        if not self._ensure_no_active_operation("Find and Replace"):
            return
        _FindReplaceDialog(self).open()

    # --- Event Handlers and Core Logic ---
    def _on_request_right_click(self, event: Optional[tk.Event]) -> None:
        """Show context menu at right-click position and select the item."""
        if event is None:
            return
        try:
            index = self.request_listbox.nearest(event.y)
            self.request_listbox.selection_clear(0, tk.END)
            if index >= 0:
                self.request_listbox.selection_set(index)
                self.request_listbox.activate(index)
                self._last_request_popup_index = index
            else:
                self._last_request_popup_index = None
            self._populate_request_context_menu(self._get_selected_request_session_id())
            self.request_context_menu.tk_popup(event.x_root, event.y_root)
        finally:
            try:
                self.request_context_menu.grab_release()
            except Exception:
                pass

    def _delete_selected_request(self) -> None:
        """Delete the currently selected output session."""
        try:
            index = self._selected_request_index()
            if index is None or index < 0 or index >= len(self._session_state.ids):
                return

            sid = self._session_state.ids[index]
            active = getattr(self, "_active_operation", None)
            if active is not None and active.session_id == sid:
                self._show_active_session_delete_warning()
                return
            if not messagebox.askyesno("Delete Session", "Delete the selected session?"):
                return

            self._session_state.remove(sid, index)
            self._select_session_after_delete(index)
            self.status_var.set("Session deleted.")
        except Exception:
            pass

    def _selected_request_index(self) -> Optional[int]:
        selection = self.request_listbox.curselection()
        if selection:
            return int(selection[0])
        return getattr(self, "_last_request_popup_index", None)

    @staticmethod
    def _show_active_session_delete_warning() -> None:
        try:
            messagebox.showinfo(
                "Delete Session",
                "The active output session cannot be deleted while its operation is running.",
            )
        except Exception:
            pass

    def _select_session_after_delete(self, deleted_index: int) -> None:
        try:
            self.request_listbox.delete(deleted_index)
        except Exception:
            pass
        count = self.request_listbox.size()
        if count <= 0:
            self._session_state.select(None)
            self._clear_output_widget_after_delete()
            return
        new_index = min(deleted_index, count - 1)
        self.request_listbox.selection_clear(0, tk.END)
        self.request_listbox.selection_set(new_index)
        self.request_listbox.activate(new_index)
        new_sid = self._session_state.ids[new_index]
        self._session_state.select(new_sid)
        self._show_output_session(new_sid)

    def _clear_output_widget_after_delete(self) -> None:
        if hasattr(self, "output_text") and self.output_text.winfo_exists():
            self.output_text.config(state="normal")
            self.output_text.delete("1.0", tk.END)
            self.output_text.config(state="disabled")

    def _rename_selected_request(self) -> None:
        """Rename the currently selected output session."""
        session_id = self._get_selected_request_session_id()
        if not session_id:
            return

        timestamp = self._session_state.timestamps.get(session_id, session_id)
        current_label = self._session_state.labels.get(session_id, "")
        if not current_label:
            display = self._session_state.display.get(session_id, "")
            prefix = f"{timestamp} • "
            current_label = display[len(prefix) :] if display.startswith(prefix) else (display or "Session")

        new_label = self._ask_short_text(
            title="Change label",
            prompt="Enter a short label (max 50 characters):",
            initial_text=current_label,
        )
        if new_label is None:
            return

        new_label = str(new_label).strip()
        if not new_label:
            messagebox.showerror("Change label", "The session label cannot be empty.")
            return
        if len(new_label) > 50:
            messagebox.showerror("Change label", "The session label cannot exceed 50 characters.")
            return

        display = self._session_state.rename(session_id, new_label)

        try:
            index = self._session_state.ids.index(session_id)
        except ValueError:
            return

        try:
            self.request_listbox.delete(index)
            self.request_listbox.insert(index, display)
            self.request_listbox.selection_clear(0, tk.END)
            self.request_listbox.selection_set(index)
            self.request_listbox.activate(index)
        except Exception:
            pass

        try:
            self._save_session()
        except Exception:
            pass

    def _ask_short_text(self, title: str, prompt: str, initial_text: str = "", *, placeholder: bool = False) -> Optional[str]:
        """Show a themed short-text dialog and return the entered text or None."""
        dlg = tk.Toplevel(self)
        dlg.title(title)
        OPLIDE._theme_dialog(self, dlg)
        dlg.transient(self)
        dlg.resizable(False, False)

        frm = ttk.Frame(dlg, padding=12)
        frm.grid(row=0, column=0, sticky="nsew")
        dlg.columnconfigure(0, weight=1)
        dlg.rowconfigure(0, weight=1)
        frm.columnconfigure(0, weight=1)

        if not placeholder:
            ttk.Label(frm, text=prompt, anchor="w", style="TLabel").grid(row=0, column=0, sticky="ew", pady=(0, 6))

        text_var = tk.StringVar(value=initial_text)
        entry = ttk.Entry(frm, textvariable=text_var, width=48)
        entry.grid(row=0 if placeholder else 1, column=0, sticky="ew")

        hint_active = False
        if placeholder:
            self.style.configure("ShortTextHint.TEntry", foreground=self._theme_palette(self.theme_var.get())["sidebar_muted"])

            def show_hint(_event: Any = None) -> None:
                nonlocal hint_active
                if not hint_active and not text_var.get():
                    hint_active = True
                    entry.configure(style="ShortTextHint.TEntry")
                    text_var.set(prompt)
                    entry.icursor(0)

            def clear_hint(_event: Any = None) -> None:
                nonlocal hint_active
                if hint_active:
                    hint_active = False
                    text_var.set("")
                    entry.configure(style="TEntry")

            def on_key(event: tk.Event) -> Optional[str]:
                if not hint_active:
                    return None
                if event.char or event.keysym in ("BackSpace", "Delete"):
                    clear_hint()
                elif event.keysym not in ("Tab", "ISO_Left_Tab", "Return", "KP_Enter", "Escape"):
                    return "break"
                return None

            def on_click(_event: tk.Event) -> Optional[str]:
                if hint_active:
                    entry.focus_set()
                    entry.icursor(0)
                    return "break"
                return None

            def on_cut(_event: tk.Event) -> Optional[str]:
                if hint_active:
                    return "break"
                dlg.after_idle(show_hint)
                return None

            entry.bind("<KeyPress>", on_key)
            entry.bind("<KeyRelease>", show_hint)
            entry.bind("<Button-1>", on_click)
            entry.bind("<B1-Motion>", on_click)
            entry.bind("<Double-Button-1>", on_click)
            entry.bind("<Triple-Button-1>", on_click)
            entry.bind("<<Paste>>", clear_hint)
            entry.bind("<<Cut>>", on_cut)
            show_hint()

        btns = ttk.Frame(frm)
        btns.grid(row=1 if placeholder else 2, column=0, sticky="e", pady=(10, 0))
        result: dict[str, Optional[str]] = {"value": None}

        def on_ok(event: Optional[tk.Event] = None) -> None:
            result["value"] = "" if hint_active else text_var.get()
            dlg.destroy()

        def on_cancel(event: Optional[tk.Event] = None) -> None:
            result["value"] = None
            dlg.destroy()

        ok_btn = ttk.Button(btns, text="OK", command=on_ok)
        cancel_btn = ttk.Button(btns, text="Cancel", command=on_cancel)
        cancel_btn.grid(row=0, column=1, padx=(6, 0))
        ok_btn.grid(row=0, column=0)

        dlg.bind("<Return>", on_ok)
        dlg.bind("<Escape>", on_cancel)
        dlg.wait_visibility()
        dlg.grab_set()
        entry.focus_set()
        if not hint_active:
            entry.selection_range(0, tk.END)
        dlg.wait_window()
        return result["value"]

    def _on_editor_modified(self, text_widget: tk.Text) -> None:
        if text_widget is self.data_text and getattr(self, "_loading_data_file", False):
            if text_widget.edit_modified():
                text_widget.edit_modified(False)
            return
        if text_widget.edit_modified():
            text_widget.edit_modified(False)
            self._update_editor_tab(text_widget)

    def _update_editor_tab(self, text_widget: tk.Text) -> None:
        editor = OPLIDE._editor_state_for_widget(self, text_widget)
        if text_widget is self.data_text and OPLIDE._text_too_large_for_highlight(self, text_widget):
            OPLIDE._set_editor_tab_dirty(self, text_widget, True)
            OPLIDE._schedule_large_data_dirty_check(self, text_widget)
            return
        if text_widget is self.data_text:
            OPLIDE._cancel_large_data_dirty_check(self, editor)
        OPLIDE._set_editor_tab_dirty(
            self,
            text_widget,
            self._get_editor_text(text_widget) != editor.saved_text,
        )

    def _set_editor_tab_dirty(self, text_widget: tk.Text, dirty: bool) -> None:
        editor = OPLIDE._editor_state_for_widget(self, text_widget)
        frame = self.model_frame if text_widget is self.model_text else self.data_frame
        current_label = self.editor_notebook.tab(frame, "text")
        label = current_label
        if label == editor.marked_tab_text:
            label = label[:-3]
        display_label = f"{label} • " if dirty else label
        editor.marked_tab_text = display_label if dirty else None
        if display_label != current_label:
            self.editor_notebook.tab(frame, text=display_label)

    def _cancel_large_data_dirty_check(self, editor: _EditorBufferState) -> None:
        editor.dirty_check_version += 1
        if editor.dirty_check_after_id:
            try:
                self.after_cancel(editor.dirty_check_after_id)
            except tk.TclError:
                pass
            editor.dirty_check_after_id = None

    def _schedule_large_data_dirty_check(self, text_widget: tk.Text) -> None:
        editor = OPLIDE._editor_state_for_widget(self, text_widget)
        OPLIDE._cancel_large_data_dirty_check(self, editor)
        version = editor.dirty_check_version
        editor.dirty_check_after_id = self.after(
            DIRTY_TAB_CHECK_DEBOUNCE_MS,
            OPLIDE._check_large_data_dirty_tab,
            self,
            text_widget,
            version,
            editor.saved_text,
            0,
        )

    def _check_large_data_dirty_tab(self, text_widget: tk.Text, version: int, saved_text: str, offset: int) -> None:
        editor = OPLIDE._editor_state_for_widget(self, text_widget)
        if version != editor.dirty_check_version:
            return
        editor.dirty_check_after_id = None
        if editor.saved_text is not saved_text:
            return
        if offset == 0:
            count = text_widget.count("1.0", "end-1c", "chars")
            current_length = int(count[0]) if count else len(self._get_editor_text(text_widget))
            if current_length != len(saved_text):
                return

        chunk_end = min(offset + DIRTY_TAB_CHECK_CHARS_PER_IDLE, len(saved_text))
        start = text_widget.index(f"1.0 + {offset} chars")
        end = text_widget.index(f"1.0 + {chunk_end} chars")
        if text_widget.get(start, end) != saved_text[offset:chunk_end]:
            return
        if chunk_end == len(saved_text):
            OPLIDE._set_editor_tab_dirty(self, text_widget, False)
            return
        editor.dirty_check_after_id = self.after_idle(
            OPLIDE._check_large_data_dirty_tab,
            self,
            text_widget,
            version,
            saved_text,
            chunk_end,
        )

    def _on_text_change(self, text_widget: tk.Text, is_data: bool = False) -> None:
        """Update caret position and syntax highlighting on text change."""
        self._update_active_line_highlight(text_widget)
        # Keep caret responsive immediately
        self._update_caret_position(text_widget)
        gutter = self.data_gutter if is_data else self.model_gutter
        gutter.refresh()
        # Debounce highlighting so we don't re-lex/parse on every keystroke
        self._schedule_highlight(text_widget, is_data)

    def _update_active_line_highlight(self, text_widget: tk.Text) -> None:
        text_widget.tag_remove("CURRENT_LINE", "1.0", tk.END)
        if text_widget.tag_ranges("sel"):
            return
        text_widget.tag_add("CURRENT_LINE", "insert linestart", "insert lineend +1c")

    def _cancel_scheduled_highlight(self, text_widget: tk.Text, kind: str) -> None:
        editor = OPLIDE._editor_state_for_widget(self, text_widget)
        after_id = editor.highlight_after_ids.pop(kind, None)
        if after_id:
            try:
                self.after_cancel(after_id)
            except Exception:
                pass

    def _cancel_editor_highlights(self) -> None:
        for editor in (self._model_editor_state, self._data_editor_state):
            editor.highlight_version += 1
            for after_id in editor.highlight_after_ids.values():
                try:
                    self.after_cancel(after_id)
                except tk.TclError:
                    pass
            editor.highlight_after_ids.clear()

    def _text_too_large_for_highlight(self, text_widget: tk.Text) -> bool:
        try:
            count = text_widget.count("1.0", "end-1c", "chars")
            if count:
                return int(count[0]) > MAX_HIGHLIGHT_CHARS
        except Exception:
            pass
        try:
            return len(text_widget.get("1.0", "end-1c")) > MAX_HIGHLIGHT_CHARS
        except Exception:
            return False

    def _clear_highlight_tags(self, text_widget: tk.Text) -> None:
        for previous_tag in TOKEN_COLORS.keys():
            try:
                text_widget.tag_remove(previous_tag, "1.0", tk.END)
            except Exception:
                pass
        try:
            text_widget.tag_remove("ERROR", "1.0", tk.END)
        except Exception:
            pass

    def _disable_highlight_for_large_text(self, text_widget: tk.Text) -> None:
        self._clear_highlight_tags(text_widget)
        if text_widget is not self.model_text and text_widget is not self.data_text:
            return
        OPLIDE._editor_state_for_widget(self, text_widget).syntax_error = None
        try:
            self.status_syntax_var.set("Syntax validation disabled for large text")
        except Exception:
            pass

    def _schedule_highlight(self, text_widget: tk.Text, is_data: bool) -> None:
        """Debounce highlight work to keep typing responsive."""
        if getattr(self, "_shutting_down", False):
            return

        # Cancel any pending runs for this widget
        self._cancel_scheduled_highlight(text_widget, "fast")
        self._cancel_scheduled_highlight(text_widget, "validate")
        editor = OPLIDE._editor_state_for_widget(self, text_widget)
        editor.highlight_version += 1
        version = editor.highlight_version

        if self._text_too_large_for_highlight(text_widget):
            self._disable_highlight_for_large_text(text_widget)
            return

        if is_data:
            # Data: fast regex highlight shortly after typing, then expensive validate after idle
            editor.highlight_after_ids["fast"] = self.after(
                self._highlight_debounce_ms,
                self._run_scheduled_highlight,
                text_widget,
                True,
                False,  # validate=False => regex-only path for .dat
                version,
            )
            editor.highlight_after_ids["validate"] = self.after(
                self._highlight_validate_idle_ms,
                self._run_scheduled_highlight,
                text_widget,
                True,
                True,  # validate=True => lexer+parser
                version,
            )
        else:
            # Model: skip any fast pass; only lex/parse after user pauses
            editor.highlight_after_ids["validate"] = self.after(
                self._highlight_validate_idle_ms,
                self._run_scheduled_highlight,
                text_widget,
                False,
                True,
                version,
            )

    def _run_scheduled_highlight(
        self, text_widget: tk.Text, is_data: bool, validate: bool, version: Optional[int] = None
    ) -> None:
        """Run highlight if widget still exists."""
        editor = OPLIDE._editor_state_for_widget(self, text_widget)
        if not editor.consume_highlight(validate, version):
            return
        if getattr(self, "_shutting_down", False):
            return
        try:
            if not text_widget.winfo_exists():
                return
        except Exception:
            return

        self.highlight(text_widget, is_data=is_data, validate=validate)

        # Only refresh the status bar if this is the currently selected editor
        try:
            idx = self.editor_notebook.index(self.editor_notebook.select())
            selected = self.model_text if idx == 0 else self.data_text
            if text_widget is selected:
                self._update_caret_position(text_widget)
        except Exception:
            pass

    def on_tree_select(self, event: Optional[tk.Event]) -> None:
        """Compatibility handler: focus Model editor (no file tree in this UI)."""
        self.editor_notebook.select(self.model_frame)
        self.model_text.focus_set()
        self.highlight(self.model_text, is_data=False)
        self._update_caret_position(self.model_text)

    def on_tab_changed(self, event: Optional[tk.Event] = None) -> None:
        """Switch focus and update status/highlighting when the active tab changes."""
        idx = self.editor_notebook.index(self.editor_notebook.select())
        if idx == 0:
            self.model_text.focus_set()
            self.highlight(self.model_text, is_data=False)
            self._update_caret_position(self.model_text)
        else:
            self.data_text.focus_set()
            self.highlight(self.data_text, is_data=True)
            self._update_caret_position(self.data_text)

    # --- File Operations ---
    @staticmethod
    def _available_exemplars(models_dirs: Optional[list[Path]] = None) -> list[dict[str, Any]]:
        """Return complete exemplar triplets from the packaged and local model roots."""
        roots = models_dirs if models_dirs is not None else GenAIStrategyBase.default_models_dirs()
        exemplars: dict[Path, dict[str, Any]] = {}
        for index, root in enumerate(roots):
            if not root.is_dir():
                continue
            source = "Packaged exemplars" if index == 0 else "Local exemplars"
            for description_path in sorted(root.rglob("*.md")):
                if not description_path.is_file():
                    continue
                model_path, data_path = GenAIStrategyBase.find_pair_in_folder(description_path)
                if model_path is None or data_path is None:
                    continue
                resolved_description = description_path.resolve()
                exemplars.setdefault(
                    resolved_description,
                    {
                        "name": description_path.parent.name or description_path.stem,
                        "folders": (source, *description_path.relative_to(root).parts[:-2]),
                        "description_path": description_path,
                        "model_path": model_path,
                        "data_path": data_path,
                    },
                )
        return sorted(exemplars.values(), key=lambda exemplar: str(exemplar["name"]).casefold())

    def retrieve_exemplar(self) -> None:
        """Browse exemplars and load the selected model and data pair."""
        if not self._ensure_no_active_operation("Retrieve Exemplar"):
            return
        if self._exemplar_search_cleanup is not None:
            self._exemplar_search_cleanup(None)

        models_dirs = GenAIStrategyBase.default_models_dirs()
        exemplars = self._available_exemplars(models_dirs)
        dialog = tk.Toplevel(self)
        dialog.title("Retrieve Exemplar")
        OPLIDE._theme_dialog(self, dialog)
        dialog.geometry("760x480")
        dialog.minsize(600, 320)
        dialog.transient(self)
        dialog.grab_set()
        dialog.rowconfigure(2, weight=1)
        dialog.columnconfigure(0, weight=1)
        colors = self._theme_palette(self.theme_var.get())
        dialog.configure(bg=colors["root_bg"])

        search_var = tk.StringVar()
        search_entry = ttk.Entry(dialog, textvariable=search_var)
        search_entry.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 4))
        hint = "Search exemplars"
        hint_active = False
        self.style.configure(
            "ExemplarSearchHint.TEntry", foreground=self._theme_palette(self.theme_var.get())["sidebar_muted"]
        )

        def show_search_hint() -> None:
            nonlocal hint_active
            if not hint_active and not search_var.get():
                hint_active = True
                search_entry.configure(style="ExemplarSearchHint.TEntry")
                search_var.set(hint)
                search_entry.icursor(0)

        def clear_search_hint(_event: Any = None) -> None:
            nonlocal hint_active
            if hint_active:
                hint_active = False
                search_var.set("")
                search_entry.configure(style="TEntry")

        def on_search_key(event: tk.Event) -> Optional[str]:
            if not hint_active:
                return None
            if event.char or event.keysym in ("BackSpace", "Delete"):
                clear_search_hint()
            elif event.keysym not in ("Tab", "ISO_Left_Tab", "Return", "KP_Enter", "Escape"):
                return "break"
            return None

        def on_search_click(_event: tk.Event) -> Optional[str]:
            if hint_active:
                search_entry.focus_set()
                search_entry.icursor(0)
                return "break"
            return None

        show_search_hint()

        content_frame = ttk.Frame(dialog, style="Editor.TFrame")
        content_frame.grid(row=2, column=0, sticky="nsew", padx=12, pady=4)
        content_frame.rowconfigure(0, weight=1)
        content_frame.columnconfigure(0, weight=1, minsize=180)
        content_frame.columnconfigure(1, weight=2, minsize=180)

        list_frame = tk.Frame(
            content_frame,
            bg=colors["editor_bg"],
            highlightthickness=1,
            highlightbackground=colors["inset_border"],
            highlightcolor=colors["inset_border"],
        )
        list_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        list_frame.rowconfigure(0, weight=1)
        list_frame.columnconfigure(0, weight=1)
        self.style.configure(
            "Exemplar.Treeview",
            font=self.interface_button_font,
            indent=self.style.scaling.logical(10),
            background=colors["editor_bg"],
            fieldbackground=colors["editor_bg"],
            foreground=colors["editor_fg"],
            borderwidth=0,
        )
        self.style.map(
            "Exemplar.Treeview",
            background=[("selected", colors["list_select_bg"])],
            foreground=[("selected", colors["editor_fg"])],
        )
        exemplar_list = ttk.Treeview(list_frame, style="Exemplar.Treeview", show="tree", selectmode="browse")
        exemplar_list.column("#0", width=180, minwidth=0)
        exemplar_list.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=exemplar_list.yview)
        exemplar_list.configure(yscrollcommand=scrollbar.set)
        self._overlay_scrollbar(exemplar_list, scrollbar)

        description_frame = ttk.Frame(content_frame, style="Editor.TFrame")
        description_frame.grid(row=0, column=1, sticky="nsew")
        description_frame.rowconfigure(0, weight=1)
        description_frame.columnconfigure(0, weight=1)
        description_text = tk.Text(
            description_frame,
            width=35,
            wrap="word",
            state="disabled",
            font=self.interface_button_font,
            bg=colors["editor_bg"],
            fg=colors["editor_fg"],
            relief=tk.FLAT,
            bd=0,
            highlightthickness=1,
            highlightbackground=colors["inset_border"],
            highlightcolor=colors["inset_border"],
        )
        description_text.grid(row=0, column=0, sticky="nsew")
        description_scrollbar = ttk.Scrollbar(
            description_frame,
            orient="vertical",
            command=description_text.yview,
        )
        description_text.configure(yscrollcommand=description_scrollbar.set)
        self._overlay_scrollbar(description_text, description_scrollbar)
        empty_var = tk.StringVar()
        ttk.Label(dialog, textvariable=empty_var, style="SidebarSubtle.TLabel", font=(self.interface_font_family, 12)).grid(
            row=3, column=0, sticky="w", padx=12, pady=4
        )

        search = _ExemplarSearchState(ExemplarRankingWorker(models_dirs), exemplars)
        visible_exemplars: dict[str, dict[str, Any]] = {}
        remote_entries: Optional[list[dict[str, Any]]] = None
        remote_repository = ""
        remote_loading = False
        remote_busy = False
        remote_after_id: Optional[str] = None
        remote_pending = 0
        remote_results: queue.Queue[tuple[Callable[..., None], Any, Optional[Exception]]] = queue.Queue()

        def poll_remote() -> None:
            nonlocal remote_after_id, remote_pending
            remote_after_id = None
            if search.closed:
                return
            try:
                callback, result, error = remote_results.get_nowait()
            except queue.Empty:
                remote_after_id = dialog.after(50, poll_remote)
                return
            remote_pending -= 1
            callback(result, error)
            if remote_pending and remote_after_id is None and not search.closed:
                remote_after_id = dialog.after(50, poll_remote)

        def start_remote(work: Callable[[], Any], callback: Callable[..., None]) -> None:
            nonlocal remote_pending

            def run() -> None:
                try:
                    remote_results.put((callback, work(), None))
                except Exception as exc:
                    remote_results.put((callback, None, exc))

            remote_pending += 1
            try:
                threading.Thread(target=run, daemon=True).start()
            except RuntimeError as exc:
                remote_pending -= 1
                callback(None, exc)
                return
            if remote_after_id is None:
                poll_remote()

        def populate_remote() -> None:
            if not remote_repository or remote_entries is None:
                return
            exemplar_list.delete(*exemplar_list.get_children(remote_repository))
            folders: dict[tuple[str, ...], str] = {(): remote_repository}
            for exemplar in remote_entries:
                folder_path: tuple[str, ...] = ()
                for name in exemplar["folders"][2:]:
                    parent = folders[folder_path]
                    folder_path += (name,)
                    if folder_path not in folders:
                        folders[folder_path] = exemplar_list.insert(parent, tk.END, text=name)
                row = exemplar_list.insert(folders[folder_path], tk.END, text=exemplar["name"])
                visible_exemplars[row] = exemplar
            if not remote_entries:
                exemplar_list.insert(remote_repository, tk.END, text="No complete exemplars.")

        def show_entries(entries: list[dict[str, Any]], *, browse: bool = False) -> None:
            nonlocal remote_repository
            exemplar_list.delete(*exemplar_list.get_children())
            visible_exemplars.clear()
            remote_repository = ""
            folders: dict[tuple[str, ...], str] = {}
            for exemplar in entries:
                parent = ""
                folder_path: tuple[str, ...] = ()
                for name in exemplar["folders"] if browse else ():
                    folder_path += (name,)
                    if folder_path not in folders:
                        folders[folder_path] = exemplar_list.insert(parent, tk.END, text=name, open=False)
                    parent = folders[folder_path]
                row = exemplar_list.insert(parent, tk.END, text=str(exemplar["name"]))
                visible_exemplars[row] = exemplar
            if browse:
                remote_root = exemplar_list.insert("", tk.END, text="Remote exemplars", open=False)
                remote_repository = exemplar_list.insert(remote_root, tk.END, text="MIPLIB-PyOPL", open=False)
                if remote_entries is None:
                    exemplar_list.insert(remote_repository, tk.END, text="Expand to load")
                else:
                    populate_remote()
            empty_var.set("No matching exemplars." if not entries and not browse else "")
            if visible_exemplars and not browse:
                first_row = next(iter(visible_exemplars))
                exemplar_list.selection_set(first_row)
                exemplar_list.focus(first_row)
            exemplar_list.yview_moveto(0)
            update_description()

        def selected_exemplar() -> Optional[dict[str, Any]]:
            selection = exemplar_list.selection()
            return visible_exemplars.get(selection[0]) if selection else None

        def update_description(_event: Any = None) -> None:
            exemplar = selected_exemplar()
            retrieve_button.state(["!disabled" if exemplar is not None and not remote_busy else "disabled"])
            description = ""
            if exemplar is not None:
                if "description_url" in exemplar:
                    description = exemplar.get("description", "Loading description...")
                    if "description" not in exemplar and not exemplar.get("description_loading"):
                        exemplar["description_loading"] = True

                        def description_ready(result: Any, error: Optional[Exception]) -> None:
                            exemplar.pop("description_loading", None)
                            if error is not None:
                                logging.getLogger(__name__).warning("Failed to load remote exemplar description: %s", error)
                                exemplar["description"] = f"Failed to load description: {error}"
                            else:
                                exemplar["description"] = result
                            if selected_exemplar() is exemplar:
                                update_description()

                        start_remote(
                            lambda: _remote_exemplar_read(exemplar["description_url"]).decode("utf-8"), description_ready
                        )
                        description = exemplar.get("description", description)
                else:
                    description_path = Path(exemplar["description_path"])
                    try:
                        description = description_path.read_text(encoding="utf-8")
                    except (OSError, UnicodeError):
                        logging.getLogger(__name__).debug("Unable to read exemplar description: %s", description_path)
            description_text.configure(state="normal")
            description_text.delete("1.0", tk.END)
            description_text.insert("1.0", description)
            description_text.configure(state="disabled")

        def open_remote(_event: Any = None) -> None:
            nonlocal remote_loading
            if exemplar_list.focus() != remote_repository or remote_entries is not None or remote_loading:
                return
            remote_loading = True
            exemplar_list.delete(*exemplar_list.get_children(remote_repository))
            exemplar_list.insert(remote_repository, tk.END, text="Loading...")

            def catalog_ready(result: Any, error: Optional[Exception]) -> None:
                nonlocal remote_loading, remote_entries
                remote_loading = False
                if error is not None:
                    logging.getLogger(__name__).warning("Failed to load remote exemplars: %s", error)
                    if remote_repository:
                        exemplar_list.delete(*exemplar_list.get_children(remote_repository))
                        exemplar_list.insert(remote_repository, tk.END, text="Collapse and expand to retry")
                    messagebox.showerror("Retrieve Exemplar", f"Failed to load remote exemplars:\n{error}", parent=dialog)
                    return
                remote_entries = result
                populate_remote()

            start_remote(_miplib_exemplars, catalog_ready)

        def poll_search() -> None:
            if search.closed:
                return
            if not dialog.winfo_exists():
                search.close(dialog)
                if self._exemplar_search_cleanup is close_dialog:
                    self._exemplar_search_cleanup = None
                return
            for action, payload in search.drain():
                if action == "startup_error":
                    empty_var.set("Semantic search is unavailable.")
                    logging.getLogger(__name__).debug("Exemplar search startup failed: %s", payload)
                elif action == "success":
                    show_entries(payload)
                elif action == "error":
                    logging.getLogger(__name__).warning("Exemplar search failed: %s", payload)
                    show_entries([])
                    empty_var.set("Semantic search failed.")
            if search.worker.is_alive():
                search.schedule_poll(dialog, poll_search)
            elif not search.worker_ready:
                empty_var.set("Semantic search is unavailable.")

        def run_search() -> None:
            if search.closed:
                return
            query = "" if hint_active else search_var.get()
            try:
                searching = search.start_search(query)
            except RuntimeError as exc:
                empty_var.set(str(exc))
                return
            if not searching:
                show_entries(exemplars, browse=True)
                return
            empty_var.set("Searching...")

        def schedule_search(_event: Any = None) -> None:
            show_search_hint()
            search.schedule_search(dialog, run_search)

        def on_search_paste(_event: tk.Event) -> None:
            clear_search_hint()
            dialog.after_idle(schedule_search)

        def on_search_cut(_event: tk.Event) -> Optional[str]:
            if hint_active:
                return "break"
            dialog.after_idle(schedule_search)
            return None

        def retrieve(_event: Any = None) -> None:
            nonlocal remote_busy
            exemplar = selected_exemplar()
            if search.closed or exemplar is None or remote_busy:
                return
            if "model_url" not in exemplar and not self._resolve_editor_replacement(
                "Retrieve Exemplar", model=True, data=True
            ):
                return

            def finish_retrieve(sources: Any, error: Optional[Exception]) -> None:
                nonlocal remote_busy
                remote_busy = False
                empty_var.set("")
                update_description()
                if error is not None:
                    logging.getLogger(__name__).warning("Failed to download exemplar: %s", error)
                    messagebox.showerror("Retrieve Exemplar", f"Failed to download exemplar:\n{error}", parent=dialog)
                    return
                if "model_url" in exemplar and not self._resolve_editor_replacement(
                    "Retrieve Exemplar", model=True, data=True
                ):
                    return
                try:
                    model_path, data_path = self._copy_exemplar_to_tmp(sources[0], sources[1], str(exemplar["name"]))
                except (OSError, UnicodeError) as exc:
                    logging.getLogger(__name__).exception("Failed to retrieve exemplar")
                    messagebox.showerror("Retrieve Exemplar", f"Failed to copy exemplar:\n{exc}", parent=dialog)
                    return
                self._open_model_path(model_path, confirm_changes=False)
                self._open_data_path(data_path, confirm_changes=False)
                self.status_var.set(f"Retrieved exemplar: {exemplar['name']}")
                close_dialog()

            if "model_url" in exemplar:
                remote_busy = True
                retrieve_button.state(["disabled"])
                empty_var.set("Downloading exemplar...")
                start_remote(
                    lambda: (_remote_exemplar_read(exemplar["model_url"]), _remote_exemplar_read(exemplar["data_url"])),
                    finish_retrieve,
                )
                return
            finish_retrieve((Path(exemplar["model_path"]), Path(exemplar["data_path"])), None)

        def retrieve_on_double_click(event: tk.Event) -> Optional[str]:
            row = exemplar_list.identify_row(event.y)
            if row not in visible_exemplars:
                return None
            exemplar_list.selection_set(row)
            retrieve()
            return "break"

        def close_dialog(_event: Any = None) -> None:
            if search.closed:
                return
            search.close(dialog)
            if remote_after_id is not None:
                dialog.after_cancel(remote_after_id)
            if self._exemplar_search_cleanup is close_dialog:
                self._exemplar_search_cleanup = None
            dialog.destroy()

        self._exemplar_search_cleanup = close_dialog

        actions = ttk.Frame(dialog)
        actions.grid(row=4, column=0, sticky="e", padx=12, pady=(4, 12))
        retrieve_button = ttk.Button(actions, text="Retrieve", command=retrieve)
        retrieve_button.grid(row=0, column=0)
        ttk.Button(actions, text="Cancel", command=close_dialog).grid(row=0, column=1, padx=(8, 0))
        search_entry.bind("<KeyPress>", on_search_key)
        search_entry.bind("<Button-1>", on_search_click)
        search_entry.bind("<B1-Motion>", on_search_click)
        search_entry.bind("<Double-Button-1>", on_search_click)
        search_entry.bind("<Triple-Button-1>", on_search_click)
        search_entry.bind("<KeyRelease>", schedule_search)
        search_entry.bind("<<Paste>>", on_search_paste)
        search_entry.bind("<<Cut>>", on_search_cut)
        exemplar_list.bind("<<TreeviewSelect>>", update_description)
        exemplar_list.bind("<<TreeviewOpen>>", open_remote)
        exemplar_list.bind("<Double-Button-1>", retrieve_on_double_click)
        dialog.bind("<Return>", retrieve)
        dialog.bind("<Escape>", close_dialog)
        dialog.protocol("WM_DELETE_WINDOW", close_dialog)
        show_entries(exemplars, browse=True)
        try:
            search.worker.start()
        except Exception as exc:
            close_dialog()
            logging.getLogger(__name__).exception("Failed to start exemplar search")
            messagebox.showerror("Retrieve Exemplar", f"Semantic search is unavailable:\n{exc}", parent=self)
            return
        search.schedule_poll(dialog, poll_search)
        search_entry.focus_set()

    @staticmethod
    def _unique_timestamped_model_data_paths(tmp_dir: Path, file_stem: str, safe_timestamp: str) -> tuple[Path, Path]:
        base_path = tmp_dir / f"{file_stem}_{safe_timestamp}"
        model_path = Path(f"{base_path}.mod")
        data_path = Path(f"{base_path}.dat")
        suffix = 1
        while model_path.exists() or data_path.exists():
            model_path = Path(f"{base_path}_{suffix}.mod")
            data_path = Path(f"{base_path}_{suffix}.dat")
            suffix += 1
        return model_path, data_path

    @staticmethod
    def _copy_exemplar_to_tmp(model_source: Path | bytes, data_source: Path | bytes, exemplar_name: str) -> tuple[str, str]:
        tmp_dir = Path.cwd() / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        safe_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        model_path, data_path = OPLIDE._unique_timestamped_model_data_paths(
            tmp_dir, exemplar_name or "exemplar", safe_timestamp
        )
        created: list[Path] = []
        try:
            for source, target in ((model_source, model_path), (data_source, data_path)):
                with (
                    source.open("rb") if isinstance(source, Path) else BytesIO(source) as source_file,
                    target.open("xb") as target_file,
                ):
                    created.append(target)
                    shutil.copyfileobj(source_file, target_file)
        except Exception:
            for target in created:
                try:
                    target.unlink(missing_ok=True)
                except OSError:
                    logging.getLogger(__name__).exception("Failed to clean up incomplete exemplar copy: %s", target)
            raise
        return str(model_path), str(data_path)

    def open_file(self) -> None:
        """Open a model or data file into the matching editor."""
        if not self._ensure_no_active_operation("Open File"):
            return
        fname = filedialog.askopenfilename(
            filetypes=[
                ("Model files", ("*.mod", "*.opl")),
                ("Data files", "*.dat"),
                ("All files", "*.*"),
            ]
        )
        if not fname:
            return
        suffix = Path(fname).suffix.lower()
        if suffix in (".mod", ".opl"):
            self._open_model_path(fname)
        elif suffix == ".dat":
            self._open_data_path(fname)
        else:
            self.status_var.set(f"Ignored unsupported file: {os.path.basename(fname)}")

    def open_model(self) -> None:
        """Open a model file into the model editor."""
        if not self._ensure_no_active_operation("Open Model"):
            return
        fname = filedialog.askopenfilename(filetypes=[("Model files", "*.mod"), ("All files", "*.*")])
        if fname:
            self._open_model_path(fname)

    def _open_model_path(self, path: str, *, confirm_changes: bool = True) -> bool:
        """Open a model path into the model editor."""
        if confirm_changes and not self._resolve_editor_replacement("Open Model", model=True, data=False):
            return False
        self._store_fold_state(self._model_editor_state.path, self.model_gutter, touch=False)
        with open(path, "r", encoding="utf-8") as model_handle:
            self.model_text.delete(1.0, tk.END)
            self.model_text.insert(tk.END, model_handle.read())
        self._model_editor_state.path = path
        self._model_editor_state.saved_text = self._get_editor_text(self.model_text)
        self._model_editor_state.marked_tab_text = None
        self.highlight(self.model_text)
        self._restore_fold_state(path, self.model_gutter)
        self._update_caret_position(self.model_text)
        self.editor_notebook.tab(self.model_frame, text=f"Model: {os.path.basename(path)}")
        self.editor_notebook.select(self.model_frame)
        self.on_tab_changed(None)
        self._save_session()
        return True

    def open_data(self) -> None:
        """Open a data file into the data editor."""
        if not self._ensure_no_active_operation("Open Data"):
            return
        fname = filedialog.askopenfilename(filetypes=[("Data files", "*.dat"), ("All files", "*.*")])
        if fname:
            self._open_data_path(fname)

    def _open_data_path(self, path: str, *, confirm_changes: bool = True) -> bool:
        """Open a data path into the data editor."""
        if confirm_changes and not self._resolve_editor_replacement("Open Data", model=False, data=True):
            return False
        if Path(path).stat().st_size > 1_000_000:
            dialog = tk.Toplevel(self)
            dialog.title("Open data file")
            dialog.transient(self)
            dialog.configure(bg=self._theme_palette(self.theme_var.get())["root_bg"])
            dialog.resizable(False, False)
            dialog.protocol("WM_DELETE_WINDOW", lambda: None)
            content = ttk.Frame(dialog, padding=20)
            content.grid(row=0, column=0, sticky="nsew")
            ttk.Label(content, text="Opening data file...").grid(row=0, column=0, sticky="w", pady=(0, 12))
            bar = ttk.Progressbar(content, mode="determinate", maximum=100, length=280)
            bar.grid(row=1, column=0, sticky="ew")

            def show_error(exc: Exception) -> None:
                logging.getLogger(__name__).error("Failed to open data file", exc_info=(type(exc), exc, exc.__traceback__))
                dialog.destroy()
                self.status_var.set(f"Failed to open data file: {exc}")
                messagebox.showerror("Open data file", f"Failed to open data file:\n{exc}")

            dialog.after(
                0, lambda: self._load_large_data_path(path, dialog, bar, on_complete=dialog.destroy, on_error=show_error)
            )
            dialog.wait_visibility()
            dialog.grab_set()
            return True
        self._store_fold_state(self._data_editor_state.path, self.data_gutter, touch=False)
        with open(path, "r", encoding="utf-8") as data_handle:
            self.data_text.delete(1.0, tk.END)
            self.data_text.insert(tk.END, data_handle.read())
        self.data_text.edit_modified(False)
        self._data_editor_state.path = path
        self._data_editor_state.saved_text = self._get_editor_text(self.data_text)
        self._data_editor_state.marked_tab_text = None
        stat = os.stat(path)
        self._data_editor_state.saved_stat = (stat.st_size, stat.st_mtime_ns)
        self.highlight(self.data_text, is_data=True)
        self._restore_fold_state(path, self.data_gutter)
        self._update_caret_position(self.data_text)
        self.editor_notebook.tab(self.data_frame, text=f"Data: {os.path.basename(path)}")
        self.editor_notebook.select(self.data_frame)
        self.on_tab_changed(None)
        self._save_session()
        return True

    def _load_large_data_path(
        self,
        path: str,
        dialog: tk.Toplevel,
        bar: ttk.Progressbar,
        *,
        on_complete: Callable[[], None],
        on_error: Callable[[Exception], None],
    ) -> None:
        data_path = Path(path)
        try:
            size = data_path.stat().st_size
            handle = data_path.open("r", encoding="utf-8")
        except Exception as exc:
            on_error(exc)
            return
        try:
            self._store_fold_state(self._data_editor_state.path, self.data_gutter, touch=False)
            self.data_text.delete("1.0", tk.END)
            self._loading_data_file = True
        except Exception as exc:
            handle.close()
            on_error(exc)
            return
        loaded = 0
        saved_chunks: list[str] = []

        def load_chunk() -> None:
            nonlocal loaded
            try:
                chunk = handle.read(128 * 1024)
                if chunk:
                    self.data_text.insert(tk.END, chunk)
                    saved_chunks.append(chunk)
                    loaded += len(chunk.encode("utf-8"))
                    bar["value"] = min(100, 100 * loaded // max(1, size))
                    dialog.after(1, load_chunk)
                    return
                handle.close()
                self._data_editor_state.path = path
                self._data_editor_state.saved_text = "".join(saved_chunks)
                self._data_editor_state.marked_tab_text = None
                stat = data_path.stat()
                self._data_editor_state.saved_stat = (stat.st_size, stat.st_mtime_ns)
                self.editor_notebook.tab(self.data_frame, text=f"Data: {data_path.name}")
                self.editor_notebook.select(self.data_frame)
                self.on_tab_changed(None)
                self._restore_fold_state(path, self.data_gutter)
                self._save_session()
                self.data_text.edit_modified(False)
                self._loading_data_file = False
                on_complete()
            except Exception as exc:
                handle.close()
                self._loading_data_file = False
                on_error(exc)

        dialog.after(0, load_chunk)

    def _setup_file_drop_targets(self) -> None:
        """Register model/data editors and the attachment list for file drops."""
        for widget in (self.model_text, self.data_text, self.editor_notebook):
            drop_target = cast(_DropTargetWidget, widget)
            drop_target.drop_target_register(DND_FILES)
            drop_target.dnd_bind("<<Drop>>", self._on_editor_files_dropped)
        attachment_drop_target = cast(_DropTargetWidget, self.genai_attachment_listbox)
        attachment_drop_target.drop_target_register(DND_FILES)
        attachment_drop_target.dnd_bind("<<Drop>>", self._on_attachment_files_dropped)
        empty_icon_drop_target = cast(_DropTargetWidget, self.genai_attachment_empty_icon)
        empty_icon_drop_target.drop_target_register(DND_FILES)
        empty_icon_drop_target.dnd_bind("<<Drop>>", self._on_attachment_files_dropped)

    def _dropped_paths(self, event: Any) -> list[str]:
        """Parse a platform-native Tk drop payload into filesystem paths."""
        data = str(getattr(event, "data", ""))
        return [str(path) for path in self.tk.splitlist(data) if str(path)]

    def _on_editor_files_dropped(self, event: tk.Event) -> str:
        """Open OPL files or import a dropped LP/MPS model."""
        paths = self._dropped_paths(event)
        imports = [path for path in paths if Path(path).suffix.lower() in (".lp", ".mps")]
        if imports:
            if len(paths) != 1:
                detail = "Drop one LP or MPS file at a time, without other files."
                self.status_var.set(detail)
                messagebox.showwarning("Import model", detail, parent=self)
            else:
                self.import_model(imports[0])
            return "break"
        if not self._ensure_no_active_operation("Open dropped files"):
            return "break"
        if not self._resolve_editor_replacement(
            "Open dropped files",
            model=any(Path(path).suffix.lower() in (".mod", ".opl") for path in paths),
            data=any(Path(path).suffix.lower() == ".dat" for path in paths),
        ):
            return "break"
        unsupported: list[str] = []
        for path in paths:
            suffix = Path(path).suffix.lower()
            if suffix in (".mod", ".opl"):
                self._open_model_path(path, confirm_changes=False)
            elif suffix == ".dat":
                self._open_data_path(path, confirm_changes=False)
            else:
                unsupported.append(os.path.basename(path))
        if unsupported:
            self.status_var.set(f"Ignored unsupported dropped file(s): {', '.join(unsupported)}")
        return "break"

    def _on_attachment_files_dropped(self, event: tk.Event) -> str:
        """Add dropped image or PDF files to the GenAI attachment list."""
        self._add_genai_attachment_paths(self._dropped_paths(event))
        return "break"

    def compare_models(self) -> None:
        """Open a dialog for comparing two model/data file pairs."""
        if not self._ensure_no_active_operation("Compare models"):
            return

        _ComparisonDialog(self).open()

    def save_model(self) -> None:
        """Save the contents of the model editor to a file."""
        path = self._model_editor_state.path
        if not path:
            path = filedialog.asksaveasfilename(
                defaultextension=".mod",
                filetypes=[("Model files", "*.mod"), ("All files", "*.*")],
            )
        if path:
            OPLIDE._save_editor_to_path(self, self._model_editor_state, self.model_text, self.model_frame, path, "Model")

    def save_data(self) -> None:
        """Save the contents of the data editor to a file."""
        path = self._data_editor_state.path
        if not path:
            path = filedialog.asksaveasfilename(
                defaultextension=".dat",
                filetypes=[("Data files", "*.dat"), ("All files", "*.*")],
            )
        if path:
            OPLIDE._save_editor_to_path(self, self._data_editor_state, self.data_text, self.data_frame, path, "Data")

    def save_model_as(self) -> None:
        """Save the model to a new file and update the tab title."""
        fname = filedialog.asksaveasfilename(
            defaultextension=".mod",
            filetypes=[("Model files", "*.mod"), ("All files", "*.*")],
        )
        if not fname:
            return
        OPLIDE._save_editor_to_path(self, self._model_editor_state, self.model_text, self.model_frame, fname, "Model")

    def save_data_as(self) -> None:
        """Save the data to a new file and update the tab title."""
        fname = filedialog.asksaveasfilename(
            defaultextension=".dat",
            filetypes=[("Data files", "*.dat"), ("All files", "*.*")],
        )
        if not fname:
            return
        OPLIDE._save_editor_to_path(self, self._data_editor_state, self.data_text, self.data_frame, fname, "Data")

    def _save_editor_to_path(
        self, editor: _EditorBufferState, widget: tk.Text, frame: ttk.Frame, path: str, label: str
    ) -> None:
        if OPLIDE._editor_text_length(widget) > 1_000_000:
            OPLIDE._save_large_editor_to_path(self, editor, widget, frame, path, label)
            return
        content = self._get_editor_text(widget)
        try:
            with open(path, "w", encoding="utf-8") as file_obj:
                file_obj.write(content)
        except (OSError, UnicodeError) as exc:
            logging.getLogger(__name__).exception("Failed to save %s file", label.lower())
            messagebox.showerror(f"Save {label}", f"Could not save {label.lower()} file:\n{exc}", parent=self)
            return
        editor.path = path
        editor.saved_text = content
        editor.marked_tab_text = None
        if widget is self.data_text:
            stat = os.stat(path)
            editor.saved_stat = (stat.st_size, stat.st_mtime_ns)
        self.editor_notebook.tab(frame, text=f"{label}: {os.path.basename(path)}")
        try:
            self._save_session()
        except Exception:
            pass

    @staticmethod
    def _editor_text_length(widget: tk.Text) -> int:
        try:
            count = widget.count("1.0", "end-1c", "chars")
        except AttributeError:
            return len(widget.get("1.0", "end-1c"))
        return int(count[0]) if count else 0

    def _file_progress_dialog(self, title: str, stage: str) -> tuple[tk.Toplevel, ttk.Label, ttk.Progressbar, ttk.Button]:
        dialog = tk.Toplevel(self)
        dialog.title(title)
        dialog.transient(self)
        dialog.configure(bg=self._theme_palette(self.theme_var.get())["root_bg"])
        dialog.resizable(False, False)
        content = ttk.Frame(dialog, padding=20)
        content.grid(row=0, column=0, sticky="nsew")
        content.columnconfigure(0, weight=1)
        label = ttk.Label(content, text=stage)
        label.grid(row=0, column=0, sticky="w", pady=(0, 12))
        bar = ttk.Progressbar(content, mode="determinate", maximum=100, length=280)
        bar.grid(row=1, column=0, sticky="ew")
        stop_button = ttk.Button(content, text="Stop")
        stop_button.grid(row=2, column=0, sticky="e", pady=(16, 0))
        return dialog, label, bar, stop_button

    def _write_editor_chunks(
        self,
        widget: tk.Text,
        path: Path,
        dialog: tk.Toplevel,
        bar: ttk.Progressbar,
        on_complete: Callable[[Optional[str]], None],
        on_error: Callable[[Exception], None],
        *,
        capture_text: bool = False,
    ) -> Callable[[], None]:
        total = OPLIDE._editor_text_length(widget)
        final_index = widget.index("end-1c")
        output = path.open("w", encoding="utf-8")
        chunks: list[str] = []
        cursor = "1.0"
        copied = 0
        scheduled: Optional[str] = None

        def write_chunk() -> None:
            nonlocal cursor, copied, scheduled
            try:
                end = widget.index(f"{cursor} + {128 * 1024} chars")
                if widget.compare(end, ">", final_index):
                    end = final_index
                chunk = widget.get(cursor, end)
                output.write(chunk)
                if capture_text:
                    chunks.append(chunk)
                count = widget.count(cursor, end, "chars")
                copied += int(count[0]) if count else 0
                cursor = end
                bar["value"] = 100 * copied // max(1, total)
                if widget.compare(cursor, "<", final_index):
                    scheduled = dialog.after(1, write_chunk)
                    return
                output.close()
                on_complete("".join(chunks) if capture_text else None)
            except Exception as exc:
                output.close()
                on_error(exc)

        scheduled = dialog.after(0, write_chunk)

        def cancel_stream() -> None:
            if scheduled is not None:
                dialog.after_cancel(scheduled)
            output.close()

        return cancel_stream

    def _save_large_editor_to_path(
        self, editor: _EditorBufferState, widget: tk.Text, frame: ttk.Frame, path: str, label: str
    ) -> None:
        dialog, _stage, bar, stop_button = self._file_progress_dialog(f"Save {label}", f"Saving {label.lower()}...")
        destination = Path(path)
        try:
            temporary = tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", prefix=f".{destination.name}.", dir=destination.parent, delete=False
            )
            temporary_path = Path(temporary.name)
            temporary.close()
        except OSError as exc:
            dialog.destroy()
            logging.getLogger(__name__).exception("Failed to start saving %s", label.lower())
            messagebox.showerror(f"Save {label}", f"Could not save {label.lower()} file:\n{exc}", parent=self)
            return
        pending: Optional[Callable[[], None]] = None

        def cancel() -> None:
            if pending is not None:
                pending()
            temporary_path.unlink(missing_ok=True)
            dialog.destroy()
            self.status_var.set(f"Save {label.lower()} stopped")

        def fail(exc: Exception) -> None:
            temporary_path.unlink(missing_ok=True)
            dialog.destroy()
            logging.getLogger(__name__).error("Failed to save %s", label.lower(), exc_info=(type(exc), exc, exc.__traceback__))
            messagebox.showerror(f"Save {label}", f"Could not save {label.lower()} file:\n{exc}", parent=self)

        def complete(content: Optional[str]) -> None:
            try:
                os.replace(temporary_path, destination)
                editor.path = path
                editor.saved_text = content if content is not None else ""
                editor.marked_tab_text = None
                if widget is self.data_text:
                    stat = destination.stat()
                    editor.saved_stat = (stat.st_size, stat.st_mtime_ns)
                self.editor_notebook.tab(frame, text=f"{label}: {destination.name}")
            except Exception as exc:
                fail(exc)
                return
            dialog.destroy()
            try:
                self._save_session()
            except Exception:
                logging.getLogger(__name__).exception("Failed to save IDE session after saving %s", label.lower())

        stop_button.config(command=cancel)
        dialog.protocol("WM_DELETE_WINDOW", cancel)
        try:
            pending = self._write_editor_chunks(widget, temporary_path, dialog, bar, complete, fail, capture_text=True)
        except Exception as exc:
            fail(exc)
            return
        dialog.wait_visibility()
        dialog.grab_set()

    # --- Syntax Highlighting ---
    @staticmethod
    def _is_transient_live_parse_error(exc: Exception) -> bool:
        """Return True for parser errors that are expected while typing incomplete text."""
        message = str(exc).splitlines()[0] if str(exc) else ""
        return "end of file (EOF)" in message

    def highlight(self, text_widget: tk.Text, is_data: bool = False, validate: bool = True) -> None:
        """Apply syntax highlighting to the given text widget."""
        is_main_editor = text_widget is getattr(self, "model_text", None) or text_widget is getattr(self, "data_text", None)
        gutter = getattr(self, "data_gutter" if is_data else "model_gutter", None) if is_main_editor else None
        if gutter is not None:
            gutter.refresh()
        if (not is_data) and (not validate):
            return

        if self._text_too_large_for_highlight(text_widget):
            self._disable_highlight_for_large_text(text_widget)
            return

        # Remove previous tags
        self._clear_highlight_tags(text_widget)

        code = text_widget.get("1.0", tk.END)
        fast_index = _make_text_indexer(code)

        # Store the most recent error for status bar display (per widget)
        if is_main_editor:
            OPLIDE._editor_state_for_widget(self, text_widget).syntax_error = None

        if is_data:
            OPLIDE._highlight_data(self, text_widget, code, fast_index, validate)
        else:
            OPLIDE._highlight_model(self, text_widget, code, fast_index)

    def _set_highlight_error(self, text_widget: tk.Text, prefix: str, exc: Exception) -> None:
        lineno = getattr(exc, "lineno", 1)
        if not isinstance(lineno, int) or lineno is None:
            lineno = 1
        error_message = str(exc).splitlines()[0] if str(exc) else "Unknown syntax error"
        text_widget.tag_add("ERROR", f"{lineno}.0", f"{lineno}.end")
        message = f"{prefix} on line {lineno}: {error_message}"
        if text_widget is getattr(self, "model_text", None) or text_widget is getattr(self, "data_text", None):
            OPLIDE._editor_state_for_widget(self, text_widget).syntax_error = message

    def _highlight_model(self, text_widget: tk.Text, code: str, fast_index: Callable[[int], str]) -> None:
        lexer = OPLLexer()
        parser = OPLParser()
        try:
            tokens = list(lexer.tokenize(code))
        except Exception as exc:
            self._set_highlight_error(text_widget, "Lexer Error", exc)
            return
        try:
            parser.parse(iter(tokens))
        except Exception as exc:
            if not self._is_transient_live_parse_error(exc):
                self._set_highlight_error(text_widget, "Parser Error", exc)
        OPLIDE._apply_tag_ranges(text_widget, _token_highlight_ranges(tokens, fast_index))

    def _highlight_data(
        self,
        text_widget: tk.Text,
        code: str,
        fast_index: Callable[[int], str],
        validate: bool,
    ) -> None:
        if validate:
            lexer = OPLDataLexer()
            parser = OPLDataParser()
            try:
                tokens = list(lexer.tokenize(code))
            except Exception as exc:
                self._set_highlight_error(text_widget, "Lexer Error", exc)
            else:
                try:
                    parser.parse(iter(tokens), lexer=lexer)
                except Exception as exc:
                    self._set_highlight_error(text_widget, "Parser Error", exc)
        OPLIDE._apply_tag_ranges(text_widget, _data_highlight_ranges(code, fast_index))

    @staticmethod
    def _apply_tag_ranges(text_widget: tk.Text, tag_ranges: dict[str, list[str]]) -> None:
        for tag, ranges in tag_ranges.items():
            for start in range(0, len(ranges), 2000):
                text_widget.tag_add(tag, *ranges[start : start + 2000])

    def _index_from_pos(self, text: str, pos: int) -> str:
        """
        Convert a character offset in a string to a Tk Text index (line.char).
        Kept for compatibility, though highlight() now uses an internal fast version.
        """
        if pos < 0:
            pos = 0
        if pos > len(text):
            pos = len(text)
        before = text[:pos]
        line = before.count("\n") + 1
        last_nl = before.rfind("\n")
        col = pos if last_nl == -1 else pos - last_nl - 1
        return f"{line}.{col}"

    # --- Font Size ---
    def _change_font_size(self, size: int) -> None:
        """
        Change font size of editors and output console.
        """
        self.current_font_size = size
        # Sync menu state
        try:
            self.font_size_var.set(size)
        except Exception:
            pass
        editor_font = (self.editor_font_family, size)
        output_font = (self.editor_font_family, size - 1 if size > 10 else size)

        self.model_text.config(font=editor_font)
        self.data_text.config(font=editor_font)
        self.model_gutter.schedule_redraw()
        self.data_gutter.schedule_redraw()
        self.output_text.config(font=output_font)
        if hasattr(self, "genai_prompt_text"):
            self.genai_prompt_text.config(font=editor_font)

        # Adjust comment tag to match new size
        self.model_text.tag_configure("COMMENT", font=(self.editor_font_family, size, "italic"))

        # Update caret position after size change
        self._update_caret_position(self.model_text)
        self._apply_theme_colors()
        self._sync_genai_mode_width()

        # Persist settings
        self._save_settings()

    # --- Status Bar ---
    def _update_caret_position(self, text_widget: tk.Text) -> None:
        """
        Update status bar with current caret position. If a syntax error is present,
        display its line alongside the caret position.
        """

        def _strip_hint(message: Optional[str]) -> Optional[str]:
            if not message:
                return message
            text = str(message).strip()
            for marker in (" Hint:", "\nHint:"):
                hint_index = text.find(marker)
                if hint_index != -1:
                    return text[:hint_index].rstrip()
            return text

        if text_widget.winfo_exists():
            try:
                index = text_widget.index(tk.INSERT)
                index_str = str(index)
                if "." in index_str:
                    caret_line, caret_col = map(int, index_str.split("."))
                else:
                    caret_line, caret_col = 1, 0

                caret_msg = f"Ln {caret_line}, Col {caret_col}"
                self.status_caret_var.set(caret_msg)
                self._refresh_status_context()

                if self._text_too_large_for_highlight(text_widget):
                    self.status_syntax_var.set("Syntax validation disabled for large text")
                    return

                error_lines = OPLIDE._error_lines(text_widget)

                last_error = OPLIDE._editor_state_for_widget(self, text_widget).syntax_error

                error_msg = OPLIDE._caret_error_message(error_lines, caret_line, last_error, _strip_hint)

                if error_msg:
                    self.status_syntax_var.set(error_msg)
                else:
                    self.status_syntax_var.set("Syntax OK")

            except tk.TclError:
                self.status_syntax_var.set("Syntax OK")
                self.status_caret_var.set("Ln 1, Col 0")
            except Exception as e:
                self.status_syntax_var.set("Status error")
                self.status_caret_var.set("Ln ?, Col ?")
                self.status_var.set(f"Error updating status: {e}")
        else:
            self.status_syntax_var.set("Syntax OK")
            self.status_caret_var.set("Ln 1, Col 0")

    @staticmethod
    def _error_lines(text_widget: tk.Text) -> list[int]:
        tag_ranges = list(text_widget.tag_ranges("ERROR"))
        error_lines: list[int] = []
        for tag_start, tag_end in zip(tag_ranges[0::2], tag_ranges[1::2]):
            start_line = int(str(tag_start).split(".")[0])
            end_line = int(str(tag_end).split(".")[0])
            error_lines.extend(range(start_line, end_line + 1))
        return error_lines

    @staticmethod
    def _caret_error_message(
        error_lines: list[int],
        caret_line: int,
        last_error: Optional[str],
        strip_hint: Callable[[Optional[str]], Optional[str]],
    ) -> Optional[str]:
        error_line = caret_line if caret_line in error_lines else (error_lines[0] if error_lines else None)
        if error_line is None:
            return strip_hint(last_error) if last_error else None
        if last_error and f"line {error_line}" in last_error:
            return strip_hint(last_error)
        return f"Syntax Error on line {error_line}"

    # --- Editor Shortcuts ---
    def _select_all_model(self, event: Optional[tk.Event] = None) -> str:
        """Select all text in the model editor."""
        self.model_text.tag_add("sel", "1.0", tk.END)
        self.model_text.mark_set(tk.INSERT, "1.0")
        self.model_text.see(tk.INSERT)
        return "break"

    def _select_all_data(self, event: Optional[tk.Event] = None) -> str:
        """Select all text in the data editor."""
        self.data_text.tag_add("sel", "1.0", tk.END)
        self.data_text.mark_set(tk.INSERT, "1.0")
        self.data_text.see(tk.INSERT)
        return "break"

    def _get_active_text_widget(self) -> tk.Text:
        """Return the active editor, falling back to the selected tab."""
        try:
            w = self.focus_get()
        except Exception:
            w = None
        if w is self.model_text or w is self.data_text:
            return w  # type: ignore[return-value]
        idx = self.editor_notebook.index(self.editor_notebook.select())
        return self.model_text if idx == 0 else self.data_text

    def _generate_edit_event(self, virtual_event: str) -> None:
        """Send a standard edit event to the focused widget."""
        try:
            widget = self.focus_get()
        except Exception:
            widget = None
        if widget is not None:
            widget.event_generate(virtual_event)

    def _undo(self) -> None:
        """Undo in the active editor."""
        tw = self._get_active_text_widget()
        try:
            tw.edit_undo()
        except tk.TclError:
            pass
        self._on_text_change(tw, is_data=(tw is self.data_text))

    def _redo(self) -> None:
        """Redo in the active editor."""
        tw = self._get_active_text_widget()
        try:
            tw.edit_redo()
        except tk.TclError:
            pass
        self._on_text_change(tw, is_data=(tw is self.data_text))

    @staticmethod
    def _commented_line_parts(line: str) -> Optional[tuple[str, str]]:
        """Return indentation and content after a leading hash comment."""
        match = re.match(r"([ \t]*)# ?(.*)", line)
        return (match.group(1), match.group(2)) if match else None

    def _selected_editor_line_numbers(self, text_widget: tk.Text) -> tuple[int, int]:
        """Return the first and last lines touched by the selection or caret."""
        try:
            first, last = text_widget.index("sel.first"), text_widget.index("sel.last")
        except tk.TclError:
            first = last = text_widget.index(tk.INSERT)
        first_line = int(first.split(".")[0])
        last_line, last_column = (int(part) for part in last.split("."))
        if last_line > first_line and last_column == 0:
            last_line -= 1
        return first_line, last_line

    def _transform_editor_lines(self, transform: Callable[[str], str]) -> None:
        text_widget = self._get_active_text_widget()
        try:
            text_widget.index("sel.first")
            has_selection = True
        except tk.TclError:
            has_selection = False
        first_line, last_line = self._selected_editor_line_numbers(text_widget)
        start = f"{first_line}.0"
        end = f"{last_line}.end"
        lines = text_widget.get(start, end).split("\n")
        replacement = "\n".join(transform(line) for line in lines)
        if replacement != "\n".join(lines):
            text_widget.replace(start, end, replacement)
        if has_selection:
            text_widget.tag_add("sel", start, end)
        self._on_text_change(text_widget, is_data=(text_widget is self.data_text))

    def _toggle_comment(self, event: Optional[tk.Event] = None) -> str:
        """Comment or uncomment the selected editor lines using hash comments."""
        text_widget = self._get_active_text_widget()
        first_line, last_line = self._selected_editor_line_numbers(text_widget)
        lines = [text_widget.get(f"{line_number}.0", f"{line_number}.end") for line_number in range(first_line, last_line + 1)]
        uncomment = bool(lines) and all(self._commented_line_parts(line) is not None for line in lines)

        def transform(line: str) -> str:
            if uncomment:
                parts = self._commented_line_parts(line)
                if parts is None:
                    return line
                indentation, content = parts
                return indentation + content
            return "# " + line

        self._transform_editor_lines(transform)
        return "break"

    def _toggle_paragraph(self, event: Optional[tk.Event] = None) -> str:
        """Add or remove a section marker on the selected editor lines."""

        def transform(line: str) -> str:
            parts = self._commented_line_parts(line)
            if parts is None:
                return "# § " + line
            indentation, content = parts
            marker_content = content.lstrip(" \t")
            if marker_content.startswith("§"):
                return indentation + "#" + marker_content[1:]
            return indentation + "# §" + (" " if content else "") + content

        self._transform_editor_lines(transform)
        return "break"

    def _indent_lines(self, event: Optional[tk.Event] = None) -> str:
        """Indent the selected editor lines by one level."""
        self._transform_editor_lines(lambda line: "    " + line)
        return "break"

    def _unindent_lines(self, event: Optional[tk.Event] = None) -> str:
        """Unindent the selected editor lines by one level."""

        def transform(line: str) -> str:
            if line.startswith("\t"):
                return line[1:]
            spaces = len(line) - len(line.lstrip(" "))
            return line[min(spaces, 4) :]

        self._transform_editor_lines(transform)
        return "break"

    def _start_run_timer(self, base_msg: str = "Solving model...") -> None:
        """Start updating the status bar with elapsed solve time (every second)."""
        self._stop_run_timer()
        self._run_status_base = base_msg
        self.status_runtime_var.set("Elapsed 00:00:00")
        try:
            self._run_started_at = self.tk.call("clock", "seconds")  # integer seconds
        except Exception:
            import time

            self._run_started_at = time.time()
        self._tick_run_timer()

    def _stop_run_timer(self) -> None:
        """Stop elapsed-time updates."""
        if self._run_timer_after_id:
            try:
                self.after_cancel(self._run_timer_after_id)
            except Exception:
                pass
        self._run_timer_after_id = None
        self._run_started_at = None
        if hasattr(self, "status_runtime_var"):
            self.status_runtime_var.set("")

    def _tick_run_timer(self) -> None:
        """Update status bar with elapsed time so far; reschedule if still running."""
        p = self._solver_ipc.process
        if not (p and p.is_alive()):
            self._stop_run_timer()
            return

        # Compute elapsed
        try:
            now = float(self.tk.call("clock", "seconds"))
        except Exception:
            import time

            now = time.time()

        started = self._run_started_at or now
        elapsed = max(0.0, now - started)

        # Format as HH:MM:SS
        total = int(elapsed)
        hh = total // 3600
        mm = (total % 3600) // 60
        ss = total % 60
        t = f"{hh:02d}:{mm:02d}:{ss:02d}"

        self.status_runtime_var.set(f"Elapsed {t}")

        # Reschedule
        self._run_timer_after_id = self.after(1000, self._tick_run_timer)

    def _solver_tracks_progress(self, solver_choice: Optional[str] = None) -> bool:
        solver_name = solver_choice or getattr(self, "_current_solver_choice", "gurobi")
        return str(solver_name).lower() in ("gurobi", "highs")

    def _display_solver_progress_enabled(self) -> bool:
        progress_var = getattr(self, "display_solver_progress_var", None)
        if progress_var is None:
            return True
        try:
            return bool(progress_var.get())
        except Exception:
            return True

    def _hide_solver_progress_window(self) -> None:
        if self._solver_progress_update_after_id:
            try:
                self.after_cancel(self._solver_progress_update_after_id)
            except Exception:
                pass
            self._solver_progress_update_after_id = None
        self._solver_progress_pending_sample = None
        if self._solver_progress_window is not None:
            try:
                if self._solver_progress_window.winfo_exists():
                    self._solver_progress_window.withdraw()
            except Exception:
                pass

    def _on_display_solver_progress_toggled(self) -> None:
        self._save_settings()
        if not self._display_solver_progress_enabled():
            self._hide_solver_progress_window()

    def _reset_solver_progress_window(self, solver_choice: str) -> None:
        """Create or reset the solve progress window."""
        if not self._display_solver_progress_enabled():
            self._hide_solver_progress_window()
            return
        OPLIDE._cancel_solver_progress_update(self)
        self._solver_progress_update_after_id = None
        self._solver_progress_samples = []
        self._solver_progress_pending_sample = None
        if self._solver_progress_window is None or not self._solver_progress_window.winfo_exists():
            OPLIDE._create_solver_progress_window(self)

        chart_visible = self._solver_tracks_progress(solver_choice)
        OPLIDE._configure_solver_progress_display(self, chart_visible)

        self._set_solver_progress_status(f"{solver_choice}: solving...")
        if chart_visible:
            self._redraw_solver_progress_chart()
        try:
            window = self._solver_progress_window
            if window is not None:
                window.deiconify()
                window.lift()
        except Exception:
            pass

    def _cancel_solver_progress_update(self) -> None:
        if self._solver_progress_update_after_id:
            try:
                self.after_cancel(self._solver_progress_update_after_id)
            except Exception:
                pass

    def _create_solver_progress_window(self) -> None:
        colors = self._theme_palette(self.theme_var.get())
        window = tk.Toplevel(self)
        window.configure(bg=colors["editor_bg"])
        window.title("Solve Progress")
        window.geometry("760x460")
        window.transient(self)
        window.rowconfigure(1, weight=1)
        window.columnconfigure(0, weight=1)
        window.protocol("WM_DELETE_WINDOW", window.withdraw)

        header = ttk.Frame(window, padding=(12, 10, 12, 4))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)
        status_var = tk.StringVar(value="Waiting for solver progress...")
        ttk.Label(header, text="Solve Progress", font=(self.interface_font_family, 13, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(header, textvariable=status_var).grid(row=1, column=0, sticky="w", pady=(2, 0))

        canvas = tk.Canvas(window, height=260, highlightthickness=0, bd=0, bg=colors["editor_bg"])
        canvas.grid(row=1, column=0, sticky="nsew", padx=12, pady=(4, 8))
        canvas.bind("<Configure>", lambda _event: self._redraw_solver_progress_chart())

        stats_frame = ttk.Frame(window, padding=(12, 0, 12, 12))
        stats_frame.grid(row=2, column=0, sticky="ew")
        for col in range(4):
            stats_frame.columnconfigure(col, weight=1)

        self._solver_progress_window = window
        self._solver_progress_canvas = canvas
        self._solver_progress_stats_frame = stats_frame
        self._solver_progress_status_var = status_var

    def _configure_solver_progress_display(self, chart_visible: bool) -> None:
        if self._solver_progress_window is not None:
            try:
                self._solver_progress_window.geometry("760x460" if chart_visible else "520x220")
                self._solver_progress_window.rowconfigure(1, weight=1 if chart_visible else 0)
            except Exception:
                pass
        if self._solver_progress_canvas is not None:
            try:
                if chart_visible:
                    self._solver_progress_canvas.grid(row=1, column=0, sticky="nsew", padx=12, pady=(4, 8))
                else:
                    self._solver_progress_canvas.grid_remove()
            except Exception:
                pass
        self._solver_progress_stat_vars = {}
        if self._solver_progress_stats_frame is not None:
            for child in self._solver_progress_stats_frame.winfo_children():
                child.destroy()

    def _set_solver_progress_status(self, text: str) -> None:
        if self._solver_progress_status_var is not None:
            self._solver_progress_status_var.set(text)

    def _format_progress_value(self, value: Any) -> str:
        try:
            number = float(value)
            if not math.isfinite(number):
                return "-"
            if abs(number) >= 1_000_000 or (0 < abs(number) < 0.001):
                return f"{number:.3g}"
            return f"{number:.6g}"
        except Exception:
            return "-" if value is None else str(value)

    def _record_solver_progress(self, event: dict[str, Any]) -> None:
        if not self._display_solver_progress_enabled():
            return
        if not self._solver_tracks_progress():
            return
        if not isinstance(event, dict):
            return
        sample = dict(event)
        lb = sample.get("lower_bound")
        ub = sample.get("upper_bound")
        try:
            if lb is None or ub is None:
                return
            lb_float = float(lb)
            ub_float = float(ub)
            if math.isfinite(lb_float) and math.isfinite(ub_float) and ub_float != 0:
                sample["gap"] = abs(ub_float - lb_float) / max(1.0, abs(ub_float))
        except Exception:
            pass
        self._solver_progress_pending_sample = sample
        if self._solver_progress_update_after_id is None:
            self._solver_progress_update_after_id = self.after(1000, self._flush_solver_progress_update)

    def _flush_solver_progress_update(self) -> None:
        self._solver_progress_update_after_id = None
        sample = self._solver_progress_pending_sample
        self._solver_progress_pending_sample = None
        if sample is None:
            return
        self._append_solver_progress_sample(sample)

    def _progress_sample_time(self, sample: dict[str, Any]) -> Optional[float]:
        for key in ("runtime", "time"):
            try:
                raw_value = sample.get(key)
                if raw_value is None:
                    continue
                value = float(raw_value)
            except Exception:
                continue
            if math.isfinite(value):
                return value
        return None

    def _trim_solver_progress_samples(self) -> None:
        latest = None
        for sample in reversed(self._solver_progress_samples):
            latest = self._progress_sample_time(sample)
            if latest is not None:
                break
        if latest is None:
            self._solver_progress_samples = self._solver_progress_samples[-120:]
            return

        cutoff = latest - self._solver_progress_rolling_seconds
        trimmed: list[dict[str, Any]] = []
        for sample in self._solver_progress_samples:
            sample_time = self._progress_sample_time(sample)
            if sample_time is None or sample_time >= cutoff:
                trimmed.append(sample)
        self._solver_progress_samples = trimmed[-180:]

    def _append_solver_progress_sample(self, sample: dict[str, Any]) -> None:
        self._solver_progress_samples.append(sample)
        self._trim_solver_progress_samples()
        self._update_solver_progress_stats(sample)
        self._redraw_solver_progress_chart()

    def _solver_progress_stats(self, sample: dict[str, Any]) -> list[tuple[str, Any]]:
        if self._solver_tracks_progress():
            return [
                ("LB", sample.get("lower_bound")),
                ("UB", sample.get("upper_bound")),
                ("Gap", sample.get("gap")),
                ("Nodes", sample.get("nodes")),
                ("Solutions", sample.get("solutions")),
                ("Runtime", sample.get("runtime")),
            ]

        stats = [
            ("Objective", sample.get("objective_value", sample.get("upper_bound"))),
            ("Dual Bound", sample.get("dual_bound")),
            ("Gap", sample.get("gap")),
            ("Nodes", sample.get("nodes")),
            ("Runtime", sample.get("runtime")),
            ("Iterations", sample.get("iterations")),
        ]
        return [(label, value) for label, value in stats if value is not None]

    def _update_solver_progress_stats(self, sample: dict[str, Any]) -> None:
        stats = self._solver_progress_stats(sample)
        if self._solver_progress_stats_frame is None:
            return
        for index, (label, value) in enumerate(stats):
            var = self._solver_progress_stat_vars.get(label)
            if var is None:
                var = tk.StringVar(value="-")
                self._solver_progress_stat_vars[label] = var
                frame = ttk.Frame(self._solver_progress_stats_frame)
                frame.grid(row=index // 4, column=index % 4, sticky="ew", padx=(0, 12), pady=(0, 8))
                ttk.Label(frame, text=label, font=(self.interface_font_family, 9, "bold")).grid(row=0, column=0, sticky="w")
                ttk.Label(frame, textvariable=var).grid(row=1, column=0, sticky="w")
            if label == "Gap" and value is not None:
                try:
                    var.set(f"{float(value) * 100:.4g}%")
                    continue
                except Exception:
                    pass
            elif label == "Runtime" and value is not None:
                try:
                    var.set(f"{float(value):.2f}s")
                    continue
                except Exception:
                    pass
            var.set(self._format_progress_value(value))

    def _finish_solver_progress(self, results: Optional[dict[str, Any]] = None, status: str = "complete") -> None:
        if not self._display_solver_progress_enabled():
            self._hide_solver_progress_window()
            return
        if not self._solver_tracks_progress():
            self._reset_solver_progress_window(getattr(self, "_current_solver_choice", "highs"))
        if isinstance(results, dict):
            latest = self._solver_progress_pending_sample or (
                self._solver_progress_samples[-1] if self._solver_progress_samples else {}
            )
            sample: dict[str, Any] = dict(latest) if results.get("status") == "INTERRUPTED" else {}
            objective = results.get("objective_value")
            if objective is not None:
                sample["objective_value"] = objective
                if results.get("status") == "OPTIMAL":
                    sample["upper_bound"] = objective
                    sample["lower_bound"] = objective
                    sample["gap"] = 0.0
            stats = results.get("stats")
            if isinstance(stats, dict):
                sample.update(
                    {
                        "dual_bound": stats.get("ObjBound", stats.get("mip_dual_bound")),
                        "gap": stats.get("MIPGap", stats.get("mip_gap", sample.get("gap"))),
                        "runtime": stats.get("Runtime", stats.get("time", sample.get("runtime"))),
                        "nodes": stats.get("NodeCount", stats.get("mip_node_count", sample.get("nodes"))),
                        "solutions": stats.get("SolCount", stats.get("solutions", sample.get("solutions"))),
                        "iterations": stats.get("IterCount", stats.get("nit")),
                    }
                )
            if sample:
                self._update_solver_progress_stats(sample)
                if sample.get("lower_bound") is not None and sample.get("upper_bound") is not None:
                    self._append_solver_progress_sample(sample)
        if self._solver_progress_update_after_id:
            try:
                self.after_cancel(self._solver_progress_update_after_id)
            except Exception:
                pass
            self._solver_progress_update_after_id = None
        self._solver_progress_pending_sample = None
        self._set_solver_progress_status(f"Solve {status}.")

    def _redraw_solver_progress_chart(self) -> None:
        if not self._display_solver_progress_enabled():
            return
        if not self._solver_tracks_progress():
            return
        canvas = self._solver_progress_canvas
        if canvas is None or not canvas.winfo_exists():
            return
        canvas.delete("all")
        width = max(200, canvas.winfo_width())
        height = max(160, canvas.winfo_height())
        pad_left, pad_right, pad_top, pad_bottom = 56, 20, 24, 38
        plot_w = max(1, width - pad_left - pad_right)
        plot_h = max(1, height - pad_top - pad_bottom)
        axis_color = OPLIDE._theme_palette(self.theme_var.get())["editor_fg"]
        canvas.create_line(pad_left, pad_top, pad_left, pad_top + plot_h, fill=axis_color)
        canvas.create_line(pad_left, pad_top + plot_h, pad_left + plot_w, pad_top + plot_h, fill=axis_color)
        canvas.create_text(pad_left, 10, text="LB / UB", anchor="w", fill="#374151")
        canvas.create_text(
            pad_left + plot_w,
            height - 12,
            text=f"last {int(self._solver_progress_rolling_seconds)}s",
            anchor="e",
            fill="#374151",
        )

        clean_samples = OPLIDE._clean_solver_progress_samples(self._solver_progress_samples)
        if not clean_samples:
            canvas.create_text(width / 2, height / 2, text="Waiting for LB/UB samples...", fill="#6b7280")
            return

        values = [value for sample in clean_samples for value in sample]
        min_y = min(values)
        max_y = max(values)
        if min_y == max_y:
            min_y -= 1.0
            max_y += 1.0
        span = max_y - min_y

        lb_points, ub_points = OPLIDE._solver_progress_points(clean_samples, pad_left, pad_top, plot_w, plot_h, min_y, span)
        if len(lb_points) >= 4:
            canvas.create_line(*lb_points, fill="#2563eb", width=2, smooth=True)
            canvas.create_line(*ub_points, fill="#dc2626", width=2, smooth=True)
        else:
            x, y = lb_points
            canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#2563eb", outline="")
            x, y = ub_points
            canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#dc2626", outline="")
        canvas.create_text(width - 88, 12, text="LB", fill="#2563eb", anchor="w")
        canvas.create_line(width - 115, 12, width - 94, 12, fill="#2563eb", width=2)
        canvas.create_text(width - 44, 12, text="UB", fill="#dc2626", anchor="w")
        canvas.create_line(width - 71, 12, width - 50, 12, fill="#dc2626", width=2)

    @staticmethod
    def _clean_solver_progress_samples(samples: list[dict[str, Any]]) -> list[tuple[float, float]]:
        clean_samples: list[tuple[float, float]] = []
        for sample in samples:
            try:
                lower_bound = sample.get("lower_bound")
                upper_bound = sample.get("upper_bound")
                if lower_bound is None or upper_bound is None:
                    continue
                lower_value = float(lower_bound)
                upper_value = float(upper_bound)
            except Exception:
                continue
            if math.isfinite(lower_value) and math.isfinite(upper_value):
                clean_samples.append((lower_value, upper_value))
        return clean_samples

    @staticmethod
    def _solver_progress_points(
        samples: list[tuple[float, float]],
        pad_left: int,
        pad_top: int,
        plot_width: int,
        plot_height: int,
        min_value: float,
        value_span: float,
    ) -> tuple[list[float], list[float]]:
        lb_points: list[float] = []
        ub_points: list[float] = []
        for index, (lower_bound, upper_bound) in enumerate(samples):
            x = pad_left + (plot_width * index / max(1, len(samples) - 1))
            lower_y = pad_top + plot_height - ((lower_bound - min_value) / value_span * plot_height)
            upper_y = pad_top + plot_height - ((upper_bound - min_value) / value_span * plot_height)
            lb_points.extend((x, lower_y))
            ub_points.extend((x, upper_y))
        return lb_points, ub_points

    # --- Model Execution ---
    def run_model(
        self,
        explain_after_solve: bool = False,
        model_file_override: Optional[str] = None,
        data_file_override: Optional[str] = None,
    ) -> None:
        """Run the model using current editor contents, checking data file presence and validity."""
        if self._solver_ipc.process and self._solver_ipc.process.is_alive():
            messagebox.showinfo("Solve Model", "Model is already running.")
            return

        model_code = self.model_text.get(1.0, tk.END).rstrip("\n")
        data_code: Optional[str] = None
        data_path = self._data_editor_state.path
        if data_path and not os.path.isfile(data_path):
            self.status_var.set(f"Data file not found: {data_path}")
            return
        if data_path and os.path.getsize(data_path) > 1_000_000:
            if self._data_editor_state.marked_tab_text is not None:
                self.status_var.set("Save the modified large data file before solving.")
                return
            stat = os.stat(data_path)
            if self._data_editor_state.saved_stat != (stat.st_size, stat.st_mtime_ns):
                self.status_var.set("Large data file changed on disk; reopen it before solving.")
                return
        else:
            data_code = self.data_text.get(1.0, tk.END).rstrip("\n")

        solver_choice = self.solver.get() if hasattr(self, "solver") else "gurobi"
        operation = self._start_foreground_operation(
            kind="solve",
            label="Solve Model",
            header="Solve: Solving model...",
            status="Solving model...",
            solver_choice=solver_choice,
            model_file=model_file_override,
            data_file=data_file_override,
            explain_after_solve=explain_after_solve,
        )
        if operation is None:
            return

        file_paths = OPLIDE._prepare_solver_run(
            self, model_code, data_code, operation, model_file_override, data_file_override
        )
        if file_paths is None:
            return
        model_file, data_file = file_paths

        self._current_solver_choice = solver_choice
        operation.model_file = model_file
        operation.data_file = data_file
        if not OPLIDE._start_solver_process(self, model_file, data_file, solver_choice, operation):
            return

        OPLIDE._begin_solver_ui(self, solver_choice, operation)

    def _prepare_solver_run(
        self,
        model_code: str,
        data_code: Optional[str],
        operation: _ForegroundOperation,
        model_file_override: Optional[str],
        data_file_override: Optional[str],
    ) -> Optional[tuple[str, str]]:
        if not OPLIDE._validate_run_model_data(self, model_code, data_code, operation):
            return None
        tmp_dir = os.path.join(os.getcwd(), "tmp")
        os.makedirs(tmp_dir, exist_ok=True)
        return OPLIDE._save_run_model_files(
            self, model_code, data_code, tmp_dir, model_file_override, data_file_override, operation
        )

    def _begin_solver_ui(self, solver_choice: str, operation: _ForegroundOperation) -> None:
        self._set_run_menu_running(True)
        self._show_solver_log_textbox()

        if self._display_solver_progress_enabled() and self._solver_tracks_progress(solver_choice):
            self._reset_solver_progress_window(solver_choice)

        # Start elapsed-time status updates (every second)
        self._start_run_timer("Solving model...")

        self.after(100, self._poll_solver, operation)

    def _validate_run_model_data(
        self,
        model_code: str,
        data_code: Optional[str],
        operation: _ForegroundOperation,
    ) -> bool:
        data_vars = {
            match.group(1)
            for pattern in (
                r"\b(?:int|float|boolean|set)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\.\.\.",
                r"\b(?:int|float|boolean|set)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[.*?\]\s*=\s*\.\.\.",
            )
            for match in re.finditer(pattern, model_code)
        }
        if data_code is not None and self._data_editor_state.path and os.path.exists(self._data_editor_state.path):
            try:
                from .pyopl_core import OPLDataLexer, OPLDataParser

                lexer = OPLDataLexer()
                parser = OPLDataParser()
                tokens = list(lexer.tokenize(data_code))
                parser.parse(iter(tokens), lexer=lexer)
            except Exception as exc:
                self.status_var.set(f"Error: Data file failed to parse: {exc}")
                self._append_output(f"\nError: Data file failed to parse: {exc}\n", operation.session_id)
                self._finish_foreground_operation(operation)
                return False

        missing_vars = [
            variable
            for variable in data_vars
            if data_code is not None and not re.search(r"\b" + re.escape(variable) + r"\s*(=|\[)", data_code)
        ]
        if missing_vars:
            missing = ", ".join(missing_vars)
            self.status_var.set(f"Error: Data missing for: {missing}")
            self._append_output(f"\nError: Data missing for: {missing}\n", operation.session_id)
            self._finish_foreground_operation(operation)
            return False
        return True

    def _save_run_model_files(
        self,
        model_code: str,
        data_code: Optional[str],
        tmp_dir: str,
        model_file_override: Optional[str],
        data_file_override: Optional[str],
        operation: _ForegroundOperation,
    ) -> Optional[tuple[str, str]]:
        temp_model_file, temp_data_file = OPLIDE._temporary_model_data_paths(tmp_dir)
        model_file = model_file_override or self._model_editor_state.path or temp_model_file
        data_file = data_file_override or self._data_editor_state.path or temp_data_file
        try:
            with open(model_file, "w", encoding="utf-8") as file_obj:
                file_obj.write(model_code)
            if data_code is not None:
                with open(data_file, "w", encoding="utf-8") as file_obj:
                    file_obj.write(data_code)
        except Exception as exc:
            self.status_var.set(f"Error saving temp files: {exc}")
            self._append_output(f"\nError saving temp files: {exc}\n", operation.session_id)
            self._finish_foreground_operation(operation)
            return None
        return model_file, data_file

    @staticmethod
    def _temporary_model_data_paths(tmp_dir: str, timestamp: Optional[datetime] = None) -> tuple[str, str]:
        safe_timestamp = (timestamp or datetime.now()).strftime("%Y-%m-%d_%H-%M-%S")
        base_path = os.path.join(tmp_dir, f"tmp_{safe_timestamp}")
        return base_path + ".mod", base_path + ".dat"

    def _start_solver_process(
        self,
        model_file: str,
        data_file: str,
        solver_choice: str,
        operation: _ForegroundOperation,
    ) -> bool:
        try:
            settings_name = "gurobi.json" if solver_choice == "gurobi" else "highs.json"
            settings_path = os.path.join(os.getcwd(), settings_name)
            solver_settings = None
            if os.path.isfile(settings_path):
                with open(settings_path, "r", encoding="utf-8") as settings_file:
                    solver_settings = json.load(settings_file)
                if not isinstance(solver_settings, dict):
                    raise ValueError(f"{settings_name} must contain a JSON object.")
                self._append_output(f"\nSolver settings: loaded {settings_path}.\n", operation.session_id)
            self._solver_ipc.start(model_file, data_file, solver_choice, solver_settings, operation.session_id)
        except Exception as exc:
            self.status_var.set(f"Error starting solve: {exc}")
            self._append_output(f"\nError starting solve: {exc}\n", operation.session_id)
            self._finish_foreground_operation(operation)
            return False
        return True

    def stop_model(self) -> None:
        p = self._solver_ipc.process
        active = getattr(self, "_active_operation", None)

        if not (p and p.is_alive()):
            if p is not None:
                OPLIDE._poll_solver(self, active)
                return
            self._cleanup_solver_ipc(cancel_queue_thread=True)
            self._stop_run_timer()
            self._restore_output_textbox()
            self._set_run_menu_running(False)
            if active is not None and active.kind == "solve":
                self._finish_foreground_operation(active)
            return

        if not getattr(self, "_solver_stop_requested", False):
            self._solver_stop_requested = True
            self._solver_ipc.request_stop()
            self.status_var.set("Stopping solver; waiting for incumbent. Stop again to force termination.")
            self.after(0, self._poll_solver, active)
            return

        result = OPLIDE._collect_stopped_solver_result(self, active.session_id if active else None)
        self._cleanup_solver_ipc(cancel_queue_thread=True)
        self._stop_run_timer()
        self._restore_output_textbox()
        if result is not None:
            self._display_solve_results(
                result, active.session_id if active else None, active.solver_choice if active else None
            )
        else:
            self._append_output(
                "\nExecution stopped by user. No final solver result available.\n", active.session_id if active else None
            )
        completed = result is not None and result.get("status") != "INTERRUPTED"
        self.status_var.set("Solve complete." if completed else "Execution stopped.")
        self._finish_solver_progress(result, status="complete" if completed else "stopped")
        self._set_run_menu_running(False)
        self._finish_foreground_operation(active)

    def _collect_stopped_solver_result(self, session_id: Optional[str]) -> Optional[dict[str, Any]]:
        result: Optional[dict[str, Any]] = None
        try:
            kind, payload = self._solver_ipc.read_result_nowait()
        except queue.Empty:
            pass
        except (EOFError, ValueError) as exc:
            logging.getLogger(__name__).error("Invalid solver result during force stop: %s", exc)
        else:
            if kind == "success":
                result = payload
            elif kind == "error":
                self._append_output(f"\nError during stop: {payload}\n", session_id)
        self._solver_ipc.join(timeout=0.1)
        if self._solver_ipc.process and self._solver_ipc.process.is_alive():
            self._solver_ipc.stop()

        if result is not None:
            return result
        latest = self._solver_progress_pending_sample or (
            self._solver_progress_samples[-1] if self._solver_progress_samples else None
        )
        if latest:
            return {
                "status": "INTERRUPTED",
                "stats": {
                    key: latest[key]
                    for key in ("lower_bound", "upper_bound", "gap", "nodes", "solutions", "runtime")
                    if key in latest
                },
                "message": "Solver did not return a final result; statistics are from the last progress update.",
            }
        return None

    def _cleanup_solver_ipc(self, *, cancel_queue_thread: bool) -> None:
        """Release solver process/queue resources to avoid multiprocessing tracker leaks."""
        self._solver_stop_requested = False
        self._solver_ipc.cleanup(cancel_queue_thread=cancel_queue_thread)

    def _poll_solver(self, operation: Optional[_ForegroundOperation] = None) -> None:
        # _poll_solver is scheduled via `after()`, so it can run after `stop_model()`
        # has already nulled these out.
        if operation is not None and self._solver_ipc.session_id not in (None, operation.session_id):
            return
        handles = self._solver_ipc.handles()
        if handles is None:
            return
        p = handles[0]

        terminal_message = OPLIDE._drain_solver_queue(self, p, operation)
        if terminal_message is None:
            return
        kind, payload = terminal_message

        OPLIDE._finalize_solver_poll(self, kind, payload, operation)

    @staticmethod
    def _finalize_solver_poll(
        ide: Any,
        kind: str,
        payload: Any,
        operation: Optional[_ForegroundOperation],
    ) -> None:
        ide._solver_ipc.join(timeout=0.1)
        if ide._solver_ipc.process is not None and ide._solver_ipc.process.is_alive():
            ide._solver_ipc.stop()

        OPLIDE._cleanup_solver_ipc(ide, cancel_queue_thread=False)
        ide._set_run_menu_running(False)
        ide._stop_run_timer()

        failed_result = kind == "success" and isinstance(payload, dict) and payload.get("status") == "FAILED"
        solver_log = OPLIDE._get_solver_log_text(ide) if kind != "success" or failed_result else ""
        ide._restore_output_textbox()

        if kind == "success" and not failed_result:
            OPLIDE._handle_successful_solver_poll(ide, payload, operation)
            return

        OPLIDE._handle_failed_solver_poll(ide, payload, failed_result, solver_log, operation)

    @staticmethod
    def _handle_successful_solver_poll(ide: Any, payload: Any, operation: Optional[_ForegroundOperation]) -> None:
        model_error = isinstance(payload, dict) and payload.get("status") == "MODEL_ERROR"
        ide._finish_solver_progress(
            payload if isinstance(payload, dict) else None,
            status=(
                "failed"
                if model_error
                else "stopped" if isinstance(payload, dict) and payload.get("status") == "INTERRUPTED" else "complete"
            ),
        )
        ide._display_solve_results(
            payload,
            session_id=operation.session_id if operation is not None else None,
            solver_choice=operation.solver_choice if operation is not None else None,
        )

        if not model_error and OPLIDE._handle_solver_explanation(ide, payload, operation):
            return
        ide._finish_foreground_operation(operation)

    @staticmethod
    def _handle_failed_solver_poll(
        ide: Any,
        payload: Any,
        failed_result: bool,
        solver_log: str,
        operation: Optional[_ForegroundOperation],
    ) -> None:
        ide._finish_solver_progress(status="failed")
        session_id = operation.session_id if operation is not None else None
        if solver_log:
            ide._append_output(solver_log + "\n", session_id)
        failure_message = payload.get("message", payload) if failed_result else payload
        ide._append_output(f"\nError:\n{failure_message}\n", session_id)
        ide.status_var.set("Error running model")
        ide._finish_foreground_operation(operation)

    def _handle_solver_explanation(self, payload: Any, operation: Optional[_ForegroundOperation]) -> bool:
        if operation is None or not operation.explain_after_solve:
            return False
        success = isinstance(payload, dict) and (
            bool(payload.get("solution"))
            or str(payload.get("status", "")).lower()
            in ("optimal", "feasible", "optimal solution", "feasible solution", "success")
        )
        if not success:
            self._append_output(
                "\n[GenAI] Skipping explanation because solve did not produce a successful solution.\n",
                operation.session_id,
            )
            self._finish_foreground_operation(operation)
            return False

        def run_feedback() -> None:
            try:
                if operation.cancel_requested:
                    return
                try:
                    solution_text = json.dumps(payload, indent=2, sort_keys=True, default=str)
                except Exception:
                    solution_text = str(payload)
                prompt = (
                    "Translate the following optimization solution into clear, non-technical language targeting a lay user. "
                    "Include key findings and suggested next steps.\n\nSolution:\n" + solution_text
                )
                model_name = self.genai_model
                if model_name is None:
                    self.after(0, self._append_output, "\n[GenAI] No model selected for explanation.\n", operation.session_id)
                    return
                self.after(0, self._append_output, "\n[GenAI] Requesting explanation...\n", operation.session_id)
                try:
                    feedback = generative_feedback(
                        prompt,
                        operation.model_file,
                        operation.data_file,
                        llm_provider=self.genai_provider or None,
                        model_name=model_name,
                        progress=None,
                    )
                except Exception:
                    self.after(0, self._append_output, "\n[GenAI] Error requesting explanation:\n", operation.session_id)
                    self.after(0, self._finish_foreground_operation, operation)
                    return
                if operation.cancel_requested:
                    return
                if isinstance(feedback, dict):
                    output = feedback.get("feedback") or json.dumps(feedback, indent=2, sort_keys=True, default=str)
                else:
                    output = str(feedback)
                self.after(0, self._append_output, "\n[GenAI] Explanation:\n" + output + "\n", operation.session_id)
                self.after(0, lambda: self.status_var.set("GenAI: explanation complete"))
            except Exception:
                self.after(0, self._append_output, "\n[GenAI] Explanation failed.\n", operation.session_id)
            finally:
                self.after(0, self._finish_foreground_operation, operation)

        threading.Thread(target=run_feedback, daemon=True).start()
        return True

    def _drain_solver_queue(
        self, process: multiprocessing.Process, operation: Optional[_ForegroundOperation]
    ) -> Optional[_SolverMessage]:
        for _ in range(200):
            try:
                return self._solver_ipc.read_result_nowait()
            except queue.Empty:
                pass
            except (EOFError, ValueError) as exc:
                return "error", f"Invalid solver worker result: {exc}"
            try:
                kind, payload = self._solver_ipc.read_nowait()
            except queue.Empty:
                if process.is_alive():
                    self.after(100, self._poll_solver, operation)
                    return None
                OPLIDE._handle_solver_process_exit(self, operation)
                return None
            except ValueError as exc:
                return "error", f"Invalid solver worker message: {exc}"
            if OPLIDE._present_solver_stream_event(self, kind, payload):
                continue
            return kind, payload
        self.after(10, self._poll_solver, operation)
        return None

    def _handle_solver_process_exit(self, operation: Optional[_ForegroundOperation]) -> None:
        self._set_run_menu_running(False)
        self._restore_output_textbox()
        self._append_output(
            "\nError: Solver process terminated unexpectedly.\n", operation.session_id if operation is not None else None
        )
        self._stop_run_timer()
        self.status_var.set("Error: Solver process terminated.")
        self._finish_solver_progress(status="ended unexpectedly")
        self._cleanup_solver_ipc(cancel_queue_thread=True)
        self._finish_foreground_operation(operation)

    def _present_solver_stream_event(self, kind: str, payload: Any) -> bool:
        if kind == "progress":
            if isinstance(payload, dict):
                self._record_solver_progress(payload)
            else:
                logging.getLogger(__name__).warning("Ignoring solver progress event with non-dictionary payload")
            return True
        if kind == "log":
            self._append_solver_log_text(str(payload))
            return True
        return False

    def _display_solve_results(
        self,
        results: dict,
        session_id: Optional[str] = None,
        solver_choice: Optional[str] = None,
    ) -> None:
        """Format and display solver results in the output pane."""
        selected_solver = solver_choice or str(getattr(self, "_current_solver_choice", "gurobi"))
        output = _format_solve_results(results, selected_solver)
        self._append_output(output, session_id)
        msg = results.get("message") or results.get("status", "Done")
        self.status_var.set(msg)

    def import_model(self, source: Optional[str] = None) -> None:
        """Import an LP/MPS file into timestamped model and data editors."""
        if not self._ensure_no_active_operation("Import model"):
            return
        if source is None:
            source = filedialog.askopenfilename(
                filetypes=[("Optimization models", ("*.mps", "*.lp")), ("MPS files", "*.mps"), ("LP files", "*.lp")]
            )
        if not source:
            return
        if not self._resolve_editor_replacement("Import model", model=True, data=True):
            return
        tmp_dir = Path.cwd() / "tmp"
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        model_path, data_path = OPLIDE._unique_timestamped_model_data_paths(tmp_dir, Path(source).stem, timestamp)
        dialog = tk.Toplevel(self)
        dialog.title("Import model")
        dialog.transient(self)
        dialog.configure(bg=self._theme_palette(self.theme_var.get())["root_bg"])
        dialog.resizable(False, False)
        content = ttk.Frame(dialog, padding=20)
        content.grid(row=0, column=0, sticky="nsew")
        content.columnconfigure(0, weight=1)
        label = ttk.Label(content, text="Reading model...")
        label.grid(row=0, column=0, sticky="w", pady=(0, 12))
        bar = ttk.Progressbar(content, mode="indeterminate", length=280)
        bar.grid(row=1, column=0, sticky="ew")
        bar.start(10)
        cancelled = False

        def stop() -> None:
            nonlocal cancelled
            cancelled = True
            label.config(text="Stopping import...")
            stop_button.config(state="disabled")
            stopped.set()
            if process.is_alive():
                process.terminate()

        stop_button = ttk.Button(content, text="Stop", command=stop)
        stop_button.grid(row=2, column=0, sticky="e", pady=(16, 0))
        dialog.protocol("WM_DELETE_WINDOW", stop)

        def show_error(detail: str) -> None:
            self.status_var.set(f"Import failed: {detail}")
            messagebox.showerror("Import model", f"Import failed:\n{detail}")

        def open_imported_data() -> None:
            stop_button.config(state="disabled")
            dialog.protocol("WM_DELETE_WINDOW", lambda: None)
            label.config(text="Opening imported data...")
            bar.config(mode="determinate", maximum=100)

            def complete() -> None:
                self.status_var.set(f"Imported model from {source}")
                dialog.destroy()

            def fail(exc: Exception) -> None:
                dialog.destroy()
                show_error(f"{type(exc).__name__}: {exc}")

            self._load_large_data_path(str(data_path), dialog, bar, on_complete=complete, on_error=fail)

        def poll() -> None:
            if cancelled:
                if process.is_alive():
                    dialog.after(50, poll)
                    return
                process.join(timeout=0)
                messages.close()
                dialog.destroy()
                model_path.unlink(missing_ok=True)
                data_path.unlink(missing_ok=True)
                self.status_var.set("Model import stopped")
                return
            try:
                for _ in range(32):
                    kind, payload = messages.get_nowait()
                    if kind == "progress":
                        stage, percent = payload
                        if percent and str(bar.cget("mode")) == "indeterminate":
                            bar.stop()
                            bar.config(mode="determinate", maximum=100)
                        label.config(text=stage)
                        if percent:
                            bar["value"] = percent
                        continue
                    process.join(timeout=0)
                    messages.close()
                    if kind == "error":
                        dialog.destroy()
                        error_type, error_message, details = payload
                        logging.getLogger(__name__).error("Import model failed: %s", details)
                        show_error(f"{error_type}: {error_message}")
                    else:
                        try:
                            self._open_model_path(str(model_path), confirm_changes=False)
                            if data_path.stat().st_size > 1_000_000:
                                open_imported_data()
                            else:
                                self._open_data_path(str(data_path), confirm_changes=False)
                                self.status_var.set(f"Imported model from {source}")
                                dialog.destroy()
                        except Exception as exc:
                            logging.getLogger(__name__).exception("Failed to open imported model")
                            dialog.destroy()
                            show_error(f"{type(exc).__name__}: {exc}")
                    return
            except queue.Empty:
                pass
            else:
                dialog.after(1, poll)
                return
            if not process.is_alive():
                process.join(timeout=0)
                messages.close()
                dialog.destroy()
                model_path.unlink(missing_ok=True)
                data_path.unlink(missing_ok=True)
                show_error(f"Import worker exited unexpectedly (code {process.exitcode})")
                return
            dialog.after(50, poll)

        try:
            process, messages, stopped = start_import(source, model_path, data_path)
        except Exception as exc:
            dialog.destroy()
            logging.getLogger(__name__).exception("Failed to start import")
            show_error(f"{type(exc).__name__}: {exc}")
            return
        dialog.wait_visibility()
        dialog.grab_set()
        poll()

    def export_model(self) -> None:
        """Export the current model as Python, LP, or MPS using the selected solver/lowering."""
        if not self._ensure_no_active_operation("Export model"):
            return
        try:
            model_code = (
                None
                if OPLIDE._editor_text_length(self.model_text) > 1_000_000
                else self.model_text.get(1.0, tk.END).rstrip("\n")
            )
            data_code = (
                None
                if OPLIDE._editor_text_length(self.data_text) > 1_000_000
                else self.data_text.get(1.0, tk.END).rstrip("\n")
            )

            if model_code is not None and not model_code.strip():
                messagebox.showwarning("Export model", "Model editor is empty.")
                return

            solver_choice = self.solver.get() if hasattr(self, "solver") else "gurobi"

            base = os.path.splitext(os.path.basename(self._model_editor_state.path or "model"))[0]
            default_name = f"{base}_{'gurobi' if solver_choice == 'gurobi' else 'highs'}.py"

            dest_path = filedialog.asksaveasfilename(
                defaultextension=".py",
                initialfile=default_name,
                filetypes=[
                    ("Python files", "*.py"),
                    ("LP files", "*.lp"),
                    ("MPS files", "*.mps"),
                    ("All files", "*.*"),
                ],
            )
            if not dest_path:
                return

            export_ext = Path(dest_path).suffix.lower()
            if export_ext not in {".py", ".lp", ".mps"}:
                messagebox.showwarning(
                    "Export model",
                    "Choose a supported export extension: .py, .lp, or .mps.",
                )
                return

            if model_code is None or data_code is None:
                self._export_large_model(dest_path, solver_choice, model_code, data_code)
                return
            OPLIDE._export_small_model(self, model_code, data_code, solver_choice, dest_path, export_ext)
        except Exception as e:
            detail = f"{type(e).__name__}: {e}"
            logging.getLogger(__name__).exception("Unexpected export error")
            self.status_var.set(f"Unexpected error during export: {detail}")
            messagebox.showerror("Export model", f"Unexpected error:\n{detail}")
            self.status_var.set(f"Export failed: {detail}")

    def _export_small_model(self, model_code: str, data_code: str, solver: str, path: str, extension: str) -> None:
        try:
            export_opl_model(model_code, data_code, solver, path)
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            logging.getLogger(__name__).exception("Export failed")
            self.status_var.set(f"Error: Export failed: {detail}")
            messagebox.showerror("Export model", f"Export failed:\n{detail}")
            return
        self.status_var.set(f"Exported model to {path}")
        print(f"Model exported to {extension.lstrip('.').upper()}")

    def _export_large_model(self, destination: str, solver: str, model_code: Optional[str], data_code: Optional[str]) -> None:
        dialog, label, bar, stop_button = self._file_progress_dialog("Export model", "Preparing model...")
        try:
            temporary = tempfile.TemporaryDirectory(prefix=".pyopl-export-", dir=Path(destination).parent)
        except OSError as exc:
            dialog.destroy()
            messagebox.showerror("Export model", f"Could not prepare export:\n{exc}", parent=self)
            return
        root = Path(temporary.name)
        model_path, data_path = root / "model.mod", root / "data.dat"
        output_path = root / f"result{Path(destination).suffix.lower()}"
        process: Optional[BaseProcess] = None
        messages: Optional[multiprocessing.Queue] = None
        pending: Optional[Callable[[], None]] = None
        finished = False

        def cleanup() -> None:
            nonlocal finished
            if finished:
                return
            finished = True
            if pending is not None:
                pending()
            if process is not None and process.pid is not None:
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=0.2)
                    if process.is_alive():
                        process.kill()
                process.join(timeout=0.2)
            if messages is not None:
                messages.close()
            temporary.cleanup()
            dialog.destroy()

        def stop() -> None:
            cleanup()
            self.status_var.set("Model export stopped")

        def fail(exc: Exception) -> None:
            logging.getLogger(__name__).error("Export failed", exc_info=(type(exc), exc, exc.__traceback__))
            cleanup()
            self.status_var.set(f"Export failed: {exc}")
            messagebox.showerror("Export model", f"Export failed:\n{type(exc).__name__}: {exc}", parent=self)

        def poll() -> None:
            if finished or messages is None or process is None:
                return
            try:
                kind, payload = messages.get_nowait()
            except queue.Empty:
                if process.is_alive():
                    dialog.after(50, poll)
                else:
                    fail(RuntimeError(f"Export worker exited unexpectedly (code {process.exitcode})"))
                return
            if kind == "error":
                error_type, detail, trace = payload
                logging.getLogger(__name__).error("Export worker failed: %s", trace)
                fail(RuntimeError(f"{error_type}: {detail}"))
                return
            if kind != "done":
                fail(ValueError(f"Invalid export worker message: {kind}"))
                return
            try:
                os.replace(output_path, destination)
            except Exception as exc:
                fail(exc)
                return
            cleanup()
            self.status_var.set(f"Exported model to {destination}")

        def launch(_content: Optional[str] = None) -> None:
            nonlocal process, messages, pending
            pending = None
            label.config(text="Exporting model...")
            bar.config(mode="indeterminate")
            bar.start(10)
            try:
                context = multiprocessing.get_context("spawn")
                messages = context.Queue()
                worker = context.Process(
                    target=_export_file_worker,
                    args=(str(model_path), str(data_path), solver, str(output_path), messages),
                    daemon=True,
                )
                worker.start()
                process = worker
            except Exception as exc:
                fail(exc)
                return
            dialog.after(50, poll)

        def prepare_data(_content: Optional[str] = None) -> None:
            nonlocal pending
            try:
                if data_code is None:
                    label.config(text="Preparing data...")
                    bar["value"] = 0
                    pending = self._write_editor_chunks(self.data_text, data_path, dialog, bar, launch, fail)
                else:
                    data_path.write_text(data_code, encoding="utf-8")
                    launch()
            except Exception as exc:
                fail(exc)

        stop_button.config(command=stop)
        dialog.protocol("WM_DELETE_WINDOW", stop)
        try:
            if model_code is None:
                pending = self._write_editor_chunks(self.model_text, model_path, dialog, bar, prepare_data, fail)
            else:
                model_path.write_text(model_code, encoding="utf-8")
                prepare_data()
        except Exception as exc:
            fail(exc)
            return
        if not finished:
            dialog.wait_visibility()
            dialog.grab_set()

    @staticmethod
    def _resolve_exemplar_destination(models_root: Path, name: str) -> tuple[Path, str]:
        """Resolve a safe exemplar name beneath models_root."""
        entered_name = name.strip()
        if not entered_name:
            raise ValueError("Enter an exemplar name.")
        if "/" in entered_name or "\\" in entered_name:
            raise ValueError("The exemplar name cannot contain folder separators.")
        if entered_name in {".", ".."}:
            raise ValueError("The exemplar name cannot be '.' or '..'.")

        invalid_characters = re.compile(r'[<>:"|?*\x00-\x1f]')
        if invalid_characters.search(entered_name):
            raise ValueError('The exemplar name cannot contain < > : " | ? * or control characters.')

        root = models_root.resolve()
        destination = (root / entered_name).resolve()
        if destination == root or root not in destination.parents:
            raise ValueError("The exemplar must be saved beneath the opl_models folder.")
        return destination, entered_name

    @staticmethod
    def _write_exemplar(destination: Path, file_stem: str, model: str, data: str, description: str) -> None:
        """Write an exemplar triplet and expose it only after all files succeed."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{file_stem}-", dir=destination.parent))
        try:
            (temporary / f"{file_stem}.mod").write_text(model, encoding="utf-8")
            (temporary / f"{file_stem}.dat").write_text(data, encoding="utf-8")
            (temporary / f"{file_stem}.md").write_text(description, encoding="utf-8")
            temporary.rename(destination)
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

    @staticmethod
    def _validate_exemplar_draft(draft: ExemplarDraft, models_root: Path) -> tuple[Path, str]:
        destination, file_stem = OPLIDE._resolve_exemplar_destination(models_root, draft.name)
        if destination.exists():
            raise ValueError(f"The exemplar folder already exists:\n{destination}\n\nChoose another name.")
        if not draft.description.strip():
            raise ValueError("The description cannot be empty.")
        if not draft.model.strip():
            raise ValueError("The model cannot be empty.")
        try:
            draft.description.encode("utf-8")
            draft.model.encode("utf-8")
            draft.data.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("The description, model, and data must be valid UTF-8 text.") from exc
        return destination, file_stem

    @staticmethod
    def _with_reviewed_exemplar_description(draft: ExemplarDraft, description: str) -> ExemplarDraft:
        return draft.with_reviewed_content(description=description, model=draft.model, data=draft.data)

    def _review_exemplar_draft(self, draft: ExemplarDraft, models_root: Path) -> Optional[ExemplarDraft]:
        dialog = tk.Toplevel(self)
        dialog.title(f"Review Exemplar: {draft.name}")
        OPLIDE._theme_dialog(self, dialog)
        dialog.geometry("920x680")
        dialog.minsize(640, 440)
        dialog.transient(self)
        dialog.grab_set()
        dialog.rowconfigure(0, weight=1)
        dialog.columnconfigure(0, weight=1)

        colors = self._theme_palette(self.theme_var.get())
        notebook = ttk.Notebook(dialog)
        notebook.grid(row=0, column=0, sticky="nsew", padx=12, pady=(12, 8))
        editors: dict[str, tk.Text] = {}
        for label, value in (
            ("Description", draft.description),
            ("Model", draft.model),
            ("Data", draft.data),
        ):
            frame = ttk.Frame(notebook)
            frame.rowconfigure(0, weight=1)
            frame.columnconfigure(0, weight=1)
            editor = scrolledtext.ScrolledText(frame, wrap="word" if label == "Description" else "none", undo=True)
            editor.configure(
                bg=colors["editor_bg"],
                fg=colors["editor_fg"],
                insertbackground=colors["caret_fg"],
                selectbackground=colors["list_select_bg"],
                selectforeground=colors["editor_fg"],
            )
            self._replace_scrolled_text_vbar(editor)
            editor.grid(row=0, column=0, sticky="nsew")
            self._overlay_scrollbar(editor, editor.vbar)
            editor.insert("1.0", value)
            if label != "Description":
                for token, color in TOKEN_COLORS.items():
                    editor.tag_configure(token, foreground=color)
                editor.tag_configure("ERROR", background="#e06c75", foreground="black")
                editor.tag_configure(
                    "COMMENT",
                    font=(self.editor_font_family, self.current_font_size, "italic"),
                )
                self.highlight(editor, is_data=label == "Data", validate=True)
                editor.configure(state="disabled")
            notebook.add(frame, text=label)
            editors[label] = editor

        actions = ttk.Frame(dialog)
        actions.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 12))
        actions.columnconfigure(0, weight=1)
        validation_var = tk.StringVar(value="")
        ttk.Label(actions, textvariable=validation_var).grid(row=0, column=0, sticky="w")
        result: dict[str, Optional[ExemplarDraft]] = {"draft": None}

        def reviewed_draft() -> ExemplarDraft:
            return self._with_reviewed_exemplar_description(
                draft,
                editors["Description"].get("1.0", "end-1c"),
            )

        def refresh_accept_state(_event: Any = None) -> None:
            try:
                self._validate_exemplar_draft(reviewed_draft(), models_root)
            except ValueError as exc:
                validation_var.set(str(exc).splitlines()[0])
                accept_button.state(["disabled"])
            else:
                validation_var.set("")
                accept_button.state(["!disabled"])

        def accept(_event: Any = None) -> None:
            candidate = reviewed_draft()
            try:
                self._validate_exemplar_draft(candidate, models_root)
            except ValueError as exc:
                validation_var.set(str(exc).splitlines()[0])
                return
            result["draft"] = candidate
            dialog.destroy()

        def cancel(_event: Any = None) -> None:
            result["draft"] = None
            dialog.destroy()

        accept_button = ttk.Button(actions, text="Accept & Save", command=accept)
        accept_button.grid(row=0, column=1, padx=(8, 0))
        ttk.Button(actions, text="Cancel", command=cancel).grid(row=0, column=2, padx=(8, 0))
        editors["Description"].bind("<<Modified>>", refresh_accept_state, add="+")
        editors["Description"].bind("<KeyRelease>", refresh_accept_state, add="+")
        dialog.bind("<Escape>", cancel)
        dialog.protocol("WM_DELETE_WINDOW", cancel)
        refresh_accept_state()
        editors["Description"].focus_set()
        dialog.wait_window()
        return result["draft"]

    def save_exemplar(self) -> None:
        """Distill and review the current session before saving a local RAG exemplar."""
        if self._exemplar_save_state.pending:
            messagebox.showinfo(
                "Save Exemplar",
                "The previous exemplar request is still running in the background.",
                parent=self,
            )
            return

        models_root = Path.cwd() / "opl_models"
        while True:
            name = self._ask_short_text("Save Exemplar", "Exemplar name", placeholder=True)
            if name is None:
                return
            try:
                destination, file_stem = self._resolve_exemplar_destination(models_root, name)
            except ValueError as exc:
                messagebox.showerror("Save Exemplar", str(exc), parent=self)
                continue
            if destination.exists():
                messagebox.showerror(
                    "Save Exemplar",
                    f"The exemplar folder already exists:\n{destination}\n\nChoose another name.",
                    parent=self,
                )
                continue
            break

        provider = getattr(self, "genai_provider", None)
        model_name = getattr(self, "genai_model", None)
        if not provider or not model_name:
            messagebox.showerror(
                "Save Exemplar",
                "Select a GenAI provider and model before saving an exemplar.",
                parent=self,
            )
            return

        try:
            self._save_session()
            session_path = Path(self._session_file_path())
            source_session = session_path.read_text(encoding="utf-8")
            model = self.model_text.get("1.0", "end-1c")
            data = self.data_text.get("1.0", "end-1c")
            self.status_var.set("Generating exemplar description...")
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            logging.getLogger(__name__).exception("Failed to save exemplar")
            self.status_var.set(f"Failed to save exemplar: {detail}")
            messagebox.showerror("Save Exemplar", f"Failed to save exemplar:\n{detail}", parent=self)
            return

        request = _ExemplarPreparation(file_stem, model, data, source_session, provider, model_name)

        def prepare_draft() -> None:
            if self._exemplar_save_state.closed:
                self._exemplar_save_state.finish()
                return
            if self._exemplar_save_state.cancel_requested:
                self.after(0, OPLIDE._finish_exemplar_preparation_cancelled, self)
                return
            try:
                draft = request.prepare()
            except Exception as exc:
                if not self._exemplar_save_state.closed:
                    self.after(0, OPLIDE._finish_exemplar_preparation_error, self, exc)
                else:
                    self._exemplar_save_state.finish()
                return
            if not self._exemplar_save_state.closed:
                self.after(0, OPLIDE._finish_exemplar_preparation, self, draft, models_root)
            else:
                self._exemplar_save_state.finish()

        try:
            self._exemplar_save_state.start(prepare_draft)
            self._refresh_genai_panel_state()
        except Exception as exc:
            OPLIDE._finish_exemplar_preparation_error(self, exc)

    def _interrupt_exemplar_preparation(self) -> None:
        if not self._exemplar_save_state.pending or self._exemplar_save_state.cancel_requested:
            return
        self._exemplar_save_state.cancel_requested = True
        self.status_var.set("Exemplar description generation interrupted.")
        self._refresh_genai_panel_state()

    def _finish_exemplar_preparation_cancelled(self) -> None:
        self._exemplar_save_state.finish()
        if not self._exemplar_save_state.closed:
            self._refresh_genai_panel_state()

    def _finish_exemplar_preparation_error(self, exc: Exception) -> None:
        cancelled = self._exemplar_save_state.cancel_requested
        self._exemplar_save_state.finish()
        if self._exemplar_save_state.closed:
            return
        self._refresh_genai_panel_state()
        if cancelled:
            return
        detail = f"{type(exc).__name__}: {exc}"
        logging.getLogger(__name__).error("Failed to prepare exemplar: %s", detail)
        self.status_var.set(f"Failed to save exemplar: {detail}")
        messagebox.showerror("Save Exemplar", f"Failed to save exemplar:\n{_concise_genai_error(exc)}", parent=self)

    def _finish_exemplar_preparation(self, draft: ExemplarDraft, models_root: Path) -> None:
        cancelled = self._exemplar_save_state.cancel_requested
        self._exemplar_save_state.finish()
        if self._exemplar_save_state.closed:
            return
        self._refresh_genai_panel_state()
        if cancelled:
            return
        try:
            reviewed = self._review_exemplar_draft(draft, models_root)
            if reviewed is None:
                self.status_var.set("Exemplar save cancelled")
                return
            destination, file_stem = self._validate_exemplar_draft(reviewed, models_root)
            self._write_exemplar(
                destination,
                file_stem,
                reviewed.model,
                reviewed.data,
                reviewed.description,
            )
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            logging.getLogger(__name__).exception("Failed to save exemplar")
            self.status_var.set(f"Failed to save exemplar: {detail}")
            messagebox.showerror("Save Exemplar", f"Failed to save exemplar:\n{detail}", parent=self)
            return
        self.status_var.set(f"Saved exemplar to {destination}")

    # --- GenAI actions ---
    def _clear_output(self, header: str = "") -> str:
        """Start a new output request session and display its header."""
        return self._begin_new_output_session(header)

    def _append_output(self, text: str, session_id: Optional[str] = None) -> None:
        """Append text to the current output session and update the Output panel if visible."""
        sid = self._session_state.append(text, session_id)
        if (
            sid
            and self._session_state.viewing_id == sid
            and self.output_text.winfo_exists()
            and not getattr(self, "_solver_log_text", None)
        ):
            self.output_text.config(state="normal")
            self.output_text.insert(tk.END, text)
            self.output_text.see(tk.END)
            self.output_text.config(state="disabled")
        # Persist session after any output change
        try:
            self._save_session()
        except Exception:
            pass

    def _format_prompt_for_output(self, label: str, prompt_input: _PromptInput) -> str:
        """Format a GenAI prompt so the request is captured in the output history."""
        if isinstance(prompt_input, dict):
            text = str(prompt_input.get("text", "")).strip()
            images = prompt_input.get("images") or []
            lines = [f"\n{label}:\n"]
            if text:
                lines.append(text + "\n")
            if images:
                lines.append("Attachments:\n")
                for image in images:
                    path = str(image.get("path", "")).strip() if isinstance(image, dict) else str(image).strip()
                    if path:
                        lines.append(f"- {self._genai_attachments.label(path)}\n")
            lines.append("\n")
            return "".join(lines)

        text = str(prompt_input).strip()
        return f"\n{label}:\n{text}\n\n"

    def _begin_new_output_session(self, header: str = "") -> str:
        """Create a new request session, add it to the list, and show it."""
        session_id, display = self._session_state.begin(header, datetime.now())
        OPLIDE._snapshot_output_session_artifacts(self, session_id)

        # Update UI list (most recent at top)
        if hasattr(self, "request_listbox"):
            try:
                self.request_listbox.insert(0, display)
                self.request_listbox.selection_clear(0, tk.END)
                self.request_listbox.selection_set(0)
                self.request_listbox.activate(0)
            except Exception:
                pass

        self._session_state.select(session_id, make_current=True)
        self._show_output_session(session_id)
        # Persist new session immediately
        try:
            self._save_session()
        except Exception:
            pass
        return session_id

    def _show_output_session(self, session_id: str) -> None:
        """Display a session's content in the Output panel."""
        content = self._session_state.sessions.get(session_id, "")
        if hasattr(self, "output_text") and self.output_text.winfo_exists():
            self.output_text.config(state="normal")
            self.output_text.delete("1.0", tk.END)
            self.output_text.insert(tk.END, content)
            self.output_text.see(tk.END)
            self.output_text.config(state="disabled")
        # Remember viewing session and persist
        try:
            self._session_state.select(session_id)
            self._save_session()
        except Exception:
            pass

    # --- Session Persistence (JSON) ---
    def _session_file_path(self) -> str:
        """Return the session file path in the current working directory."""
        try:
            return os.path.join(os.getcwd(), ".pyopl_session")
        except Exception:
            return ".pyopl_session"

    @staticmethod
    def _fold_state_key(path: str) -> str:
        return _fold_state_key(path)

    def _store_fold_state(self, path: Optional[str], gutter: Any, *, touch: bool) -> None:
        if not path or gutter is None:
            return
        _OutputSessionState.store_fold_state(self._session_state.fold_view_states, path, gutter.folded_lines, touch=touch)

    def _restore_fold_state(self, path: Optional[str], gutter: Any) -> None:
        if not path or gutter is None:
            return
        state = self._session_state.fold_view_states.get(OPLIDE._fold_state_key(path), {})
        folded_lines = state.get("folded_lines", [])
        gutter.folded_lines = {int(line) for line in folded_lines if int(line) in gutter.fold_regions}
        gutter._apply_folds()
        gutter.schedule_redraw()

    def _on_fold_state_changed(self, gutter: Any) -> None:
        if gutter is getattr(self, "model_gutter", None):
            path = self._model_editor_state.path
        elif gutter is getattr(self, "data_gutter", None):
            path = self._data_editor_state.path
        else:
            return
        self._store_fold_state(path, gutter, touch=True)
        self._save_session()

    def _save_session(self) -> None:
        """Save the current IDE session (output history, editors, file paths) to JSON.

        This is intentionally tolerant: best-effort persistence without blocking UI.
        """
        try:
            self._store_fold_state(self._model_editor_state.path, getattr(self, "model_gutter", None), touch=False)
            self._store_fold_state(self._data_editor_state.path, getattr(self, "data_gutter", None), touch=False)
            OPLIDE._prune_session_snapshots(self)
            path = self._session_file_path()
            tmp_path = path + ".tmp"
            payload = self._session_state.to_payload(
                self._model_editor_state.path, self._data_editor_state.path, datetime.now(timezone.utc).isoformat()
            )
            # Write atomically
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            try:
                os.replace(tmp_path, path)
            except Exception:
                # Fallback: try remove and rename
                try:
                    if os.path.exists(path):
                        os.remove(path)
                    os.replace(tmp_path, path)
                except Exception:
                    pass
        except Exception:
            logging.getLogger(__name__).exception("Failed to save .pyopl_session")

    def _load_session(self) -> None:
        """Load session JSON from cwd if present, restoring output history and editors."""
        try:
            path = self._session_file_path()
            if not os.path.exists(path):
                return
            with open(path, "r", encoding="utf-8") as f:
                session = json.load(f)
        except Exception:
            logging.getLogger(__name__).exception("Failed to read .pyopl_session")
            return

        try:
            OPLIDE._restore_session_history(self, session)
            OPLIDE._restore_fold_view_states(self, session)
            OPLIDE._restore_session_files(self, session)
        except Exception:
            logging.getLogger(__name__).exception("Failed to restore session state from .pyopl_session")

    @staticmethod
    def _normalize_session_snapshots(raw_snapshots: Any) -> dict[str, str]:
        return _normalize_session_snapshots(raw_snapshots)

    @staticmethod
    def _normalize_session_artifacts(raw_artifacts: Any) -> dict[str, dict[str, str]]:
        return _normalize_session_artifacts(raw_artifacts)

    def _restore_session_history(self, session: dict[str, Any]) -> None:
        history = _OutputSessionState.from_payload(session, self._session_state.current_id, self._session_state.viewing_id)
        self._session_state.sessions = history.sessions
        self._session_state.ids = history.ids
        self._session_state.display = history.display
        self._session_state.labels = history.labels
        self._session_state.timestamps = history.timestamps
        self._session_state.model_snapshots = history.model_snapshots
        self._session_state.data_snapshots = history.data_snapshots
        self._session_state.artifacts = history.artifacts
        OPLIDE._prune_session_snapshots(self)
        self._session_state.current_id = history.current_id
        self._session_state.viewing_id = history.viewing_id

        for sid in self._session_state.ids:
            display = self._session_state.display.get(sid, sid)
            timestamp = self._session_state.timestamps.setdefault(sid, OPLIDE._session_timestamp(display))
            self._session_state.labels.setdefault(sid, OPLIDE._session_label(display, timestamp))

        OPLIDE._restore_session_history_widgets(self)

    def _restore_fold_view_states(self, session: dict[str, Any]) -> None:
        self._session_state.fold_view_states = _OutputSessionState.normalize_fold_view_states(session.get("fold_view_states"))

    @staticmethod
    def _session_timestamp(display: Any) -> str:
        display_text = str(display)
        return display_text.split(" • ", 1)[0] if " • " in display_text else display_text

    @staticmethod
    def _session_label(display: Any, timestamp: str) -> str:
        display_text = str(display)
        prefix = f"{timestamp} • "
        if timestamp and display_text.startswith(prefix):
            return display_text[len(prefix) :]
        if " • " in display_text:
            return display_text.split(" • ", 1)[-1]
        return display_text

    def _restore_session_history_widgets(self) -> None:
        if hasattr(self, "request_listbox"):
            try:
                self.request_listbox.delete(0, tk.END)
                for sid in self._session_state.ids:
                    self.request_listbox.insert(tk.END, self._session_state.display.get(sid, sid))
                selected_id = self._session_state.viewing_id
                if selected_id and selected_id in self._session_state.ids:
                    index = self._session_state.ids.index(selected_id)
                elif self._session_state.ids:
                    index = 0
                else:
                    index = None
                if index is not None:
                    self.request_listbox.selection_clear(0, tk.END)
                    self.request_listbox.selection_set(index)
                    self.request_listbox.activate(index)
            except Exception:
                pass

        if hasattr(self, "output_text") and self.output_text.winfo_exists():
            try:
                session_id: Optional[str] = self._session_state.viewing_id or (
                    self._session_state.ids[0] if self._session_state.ids else None
                )
                if session_id:
                    self._session_state.select(session_id)
                    self.output_text.config(state="normal")
                    self.output_text.delete("1.0", tk.END)
                    self.output_text.insert(tk.END, self._session_state.sessions.get(session_id, ""))
                    self.output_text.see(tk.END)
                    self.output_text.config(state="disabled")
            except Exception:
                pass

    def _restore_session_files(self, session: dict[str, Any]) -> None:
        try:
            OPLIDE._restore_session_file(self, session.get("model_file"), self._model_editor_state, self.model_text)
            data_file = session.get("data_file")
            if data_file and Path(data_file).is_file() and Path(data_file).stat().st_size > 1_000_000:
                self.after_idle(lambda: self._open_data_path(data_file, confirm_changes=False))
            else:
                OPLIDE._restore_session_file(self, data_file, self._data_editor_state, self.data_text)
            for path, gutter in (
                (self._model_editor_state.path, getattr(self, "model_gutter", None)),
                (self._data_editor_state.path, getattr(self, "data_gutter", None)),
            ):
                if gutter is not None:
                    gutter.refresh()
                OPLIDE._restore_fold_state(self, path, gutter)
            if hasattr(self, "editor_notebook"):
                try:
                    model_label = (
                        f"Model: {os.path.basename(self._model_editor_state.path)}"
                        if self._model_editor_state.path
                        else "Model"
                    )
                    self.editor_notebook.tab(self.model_frame, text=model_label)
                except Exception:
                    pass
                try:
                    data_label = (
                        f"Data: {os.path.basename(self._data_editor_state.path)}" if self._data_editor_state.path else "Data"
                    )
                    self.editor_notebook.tab(self.data_frame, text=data_label)
                except Exception:
                    pass
        except Exception:
            pass

    def _restore_session_file(self, path: Optional[str], editor: _EditorBufferState, text_widget: Any) -> None:
        if not path:
            return
        editor.path = path
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            text_widget.delete("1.0", tk.END)
            text_widget.insert(tk.END, content)
        except Exception:
            editor.path = None

    def _ensure_model_data_saved(
        self, model_target: Optional[str] = None, data_target: Optional[str] = None
    ) -> tuple[Optional[str], Optional[str]]:
        """Ensure current editor buffers are saved to disk.

        Returns (model_path, data_path) or (None, None) on error.
        Does not change `self._model_editor_state.path`/`self._data_editor_state.path` — caller may choose to.
        """
        try:
            tmp_dir = os.path.join(os.getcwd(), "tmp")
            os.makedirs(tmp_dir, exist_ok=True)
            model_path = model_target or self._model_editor_state.path or os.path.join(tmp_dir, "temp_model.mod")
            data_path = data_target or self._data_editor_state.path or os.path.join(tmp_dir, "temp_data.dat")
            with open(model_path, "w", encoding="utf-8") as f:
                f.write(self.model_text.get("1.0", "end-1c"))
            with open(data_path, "w", encoding="utf-8") as f:
                f.write(self.data_text.get("1.0", "end-1c"))
            return model_path, data_path
        except Exception as e:
            messagebox.showerror("Save Error", f"Failed to write temp files: {e}")
            return None, None

    def _on_request_select(self, event: Optional[tk.Event]) -> None:
        """Handle selection in the Requests list."""
        try:
            sel = self.request_listbox.curselection()
            if not sel:
                return
            index = int(sel[0])
            if index < 0 or index >= len(self._session_state.ids):
                return
            sid = self._session_state.ids[index]
            self._session_state.select(sid)
            self._show_output_session(sid)
        except Exception:
            pass

    def _ask_multiline(self, title: str, prompt: str, initial_text: str = "") -> Optional[str]:
        """Show a resizable multi-line prompt dialog and return the text or None if cancelled."""
        dlg = tk.Toplevel(self)
        dlg.title(title)
        dlg.transient(self)
        dlg.grab_set()
        dlg.resizable(True, True)

        # Center near parent
        try:
            self.update_idletasks()
            x = self.winfo_rootx() + 40
            y = self.winfo_rooty() + 40
            dlg.geometry(f"+{x}+{y}")
        except Exception:
            pass

        frm = ttk.Frame(dlg, padding=8)
        frm.grid(sticky="nsew")
        dlg.columnconfigure(0, weight=1)
        dlg.rowconfigure(0, weight=1)
        frm.columnconfigure(0, weight=1)
        frm.rowconfigure(1, weight=1)

        ttk.Label(frm, text=prompt, anchor="w", style="TLabel").grid(row=0, column=0, sticky="ew", pady=(0, 6))
        txt = scrolledtext.ScrolledText(
            frm,
            wrap=tk.WORD,
            width=100,
            height=20,
            font=(self.editor_font_family, self.current_font_size),
        )
        self._replace_scrolled_text_vbar(txt)
        txt.grid(row=1, column=0, sticky="nsew")
        self._overlay_scrollbar(txt, txt.vbar)
        if initial_text:
            txt.insert("1.0", initial_text)
        txt.focus_set()

        btns = ttk.Frame(frm)
        btns.grid(row=2, column=0, sticky="e", pady=(8, 0))
        result = {"text": None}

        def on_ok(event=None):
            result["text"] = txt.get("1.0", tk.END).rstrip()
            dlg.destroy()

        def on_cancel(event=None):
            result["text"] = None
            dlg.destroy()

        ok_btn = ttk.Button(btns, text="OK", command=on_ok)
        cancel_btn = ttk.Button(btns, text="Cancel", command=on_cancel)
        cancel_btn.grid(row=0, column=1, padx=(6, 0))
        ok_btn.grid(row=0, column=0)

        dlg.bind("<Escape>", on_cancel)
        dlg.bind("<Control-Return>", on_ok)
        dlg.bind("<Command-Return>", on_ok)  # macOS

        dlg.wait_window()
        return result["text"]

    def _ask_prompt_with_images(self, title: str, prompt: str, initial_text: str = "") -> Optional[_PromptInput]:
        """
        Show a resizable prompt dialog that supports attaching one or more images.

        Returns:
          - None if cancelled
          - str if OK and no images attached
          - dict {"text": str, "images": [{"path": str}, ...]} if images attached
        """
        dlg = tk.Toplevel(self)
        dlg.title(title)
        dlg.transient(self)
        dlg.grab_set()
        dlg.resizable(True, True)

        # Center near parent
        try:
            self.update_idletasks()
            x = self.winfo_rootx() + 40
            y = self.winfo_rooty() + 40
            dlg.geometry(f"+{x}+{y}")
        except Exception:
            pass

        frm = ttk.Frame(dlg, padding=8)
        frm.grid(sticky="nsew")
        dlg.columnconfigure(0, weight=1)
        dlg.rowconfigure(0, weight=1)
        frm.columnconfigure(0, weight=1)
        frm.rowconfigure(1, weight=1)

        ttk.Label(frm, text=prompt, anchor="w", style="TLabel").grid(row=0, column=0, sticky="ew", pady=(0, 6))

        # Text input
        txt = scrolledtext.ScrolledText(
            frm,
            wrap=tk.WORD,
            width=100,
            height=16,
            font=(self.editor_font_family, self.current_font_size),
        )
        self._replace_scrolled_text_vbar(txt)
        txt.grid(row=1, column=0, sticky="nsew")
        self._overlay_scrollbar(txt, txt.vbar)
        if initial_text:
            txt.insert("1.0", initial_text)
        txt.focus_set()

        # Attachments UI (Label + Listbox, mirroring the prompt label style)
        ttk.Label(frm, text="Attached images:", anchor="w", style="TLabel").grid(row=2, column=0, sticky="ew", pady=(8, 4))

        attachments = ttk.Frame(frm)
        attachments.grid(row=3, column=0, sticky="ew")
        attachments.columnconfigure(0, weight=1)

        file_list = tk.Listbox(attachments, height=4, exportselection=False)
        file_list.grid(row=0, column=0, sticky="ew")
        yscroll = ttk.Scrollbar(attachments, orient=tk.VERTICAL, command=file_list.yview)
        file_list.configure(yscrollcommand=yscroll.set)
        self._overlay_scrollbar(file_list, yscroll)

        selected_paths: list[str] = []
        _last_popup_index: Optional[int] = None

        def _refresh_list() -> None:
            try:
                file_list.delete(0, tk.END)
                for p in selected_paths:
                    file_list.insert(tk.END, p)
            except Exception:
                pass

        def _add_images() -> None:
            try:
                paths = filedialog.askopenfilenames(
                    title="Attach images",
                    filetypes=[
                        ("Image files", "*.png *.jpg *.jpeg *.webp *.bmp *.gif *.tif *.tiff"),
                        ("All files", "*.*"),
                    ],
                )
            except Exception:
                paths = ()
            if not paths:
                return
            for p in paths:
                ps = str(p)
                if ps and ps not in selected_paths:
                    selected_paths.append(ps)
            _refresh_list()

        def _remove_selected() -> None:
            nonlocal _last_popup_index
            try:
                sel = file_list.curselection()
                idx = int(sel[0]) if sel else (_last_popup_index if _last_popup_index is not None else None)
                if idx is None:
                    return
                if 0 <= idx < len(selected_paths):
                    selected_paths.pop(idx)
                _last_popup_index = None
                _refresh_list()
            except Exception:
                pass

        def _clear_all() -> None:
            nonlocal _last_popup_index
            selected_paths.clear()
            _last_popup_index = None
            _refresh_list()

        # Right-click context menu for managing images
        ctx = tk.Menu(dlg, tearoff=0)
        ctx.add_command(label="Attach Images...", command=_add_images)
        ctx.add_command(label="Remove Selected", command=_remove_selected)
        ctx.add_separator()
        ctx.add_command(label="Clear All", command=_clear_all)

        def _popup_ctx(event: Optional[tk.Event]) -> None:
            nonlocal _last_popup_index
            if event is None:
                return
            try:
                size = file_list.size()
                _last_popup_index = None
                file_list.selection_clear(0, tk.END)
                if size > 0:
                    idx = int(file_list.nearest(event.y))
                    if 0 <= idx < size:
                        file_list.selection_set(idx)
                        file_list.activate(idx)
                        _last_popup_index = idx

                has_any = len(selected_paths) > 0
                has_sel = _last_popup_index is not None
                try:
                    ctx.entryconfigure("Remove Selected", state=("normal" if has_sel else "disabled"))
                    ctx.entryconfigure("Clear All", state=("normal" if has_any else "disabled"))
                except Exception:
                    pass

                ctx.tk_popup(event.x_root, event.y_root)
            finally:
                try:
                    ctx.grab_release()
                except Exception:
                    pass

        # Bind right-click (and macOS Ctrl+Click) on the list (and container for empty-space clicks)
        file_list.bind("<Button-3>", _popup_ctx)
        attachments.bind("<Button-3>", _popup_ctx)
        if sys.platform == "darwin":
            file_list.bind("<Button-2>", _popup_ctx)
            file_list.bind("<Control-Button-1>", _popup_ctx)
            attachments.bind("<Button-2>", _popup_ctx)
            attachments.bind("<Control-Button-1>", _popup_ctx)

        # OK / Cancel
        btns = ttk.Frame(frm)
        btns.grid(row=4, column=0, sticky="e", pady=(10, 0))
        result: dict[str, Any] = {"value": None}

        def on_ok(event=None) -> None:
            text_val = txt.get("1.0", tk.END).rstrip()
            if selected_paths:
                result["value"] = {"text": text_val, "images": [{"path": p} for p in selected_paths]}
            else:
                result["value"] = text_val
            dlg.destroy()

        def on_cancel(event=None) -> None:
            result["value"] = None
            dlg.destroy()

        ok_btn = ttk.Button(btns, text="OK", command=on_ok)
        cancel_btn = ttk.Button(btns, text="Cancel", command=on_cancel)
        cancel_btn.grid(row=0, column=1, padx=(6, 0))
        ok_btn.grid(row=0, column=0)

        dlg.bind("<Escape>", on_cancel)
        dlg.bind("<Control-Return>", on_ok)
        dlg.bind("<Command-Return>", on_ok)  # macOS

        dlg.wait_window()
        return result["value"]

    def genai_generate(self) -> None:
        """Open the docked GenAI composer in generation mode."""
        self._open_genai_panel("generate")

    def _prepare_genai_generation(self) -> bool:
        """Preserve or discard editor edits before Generate replaces the buffers."""
        return OPLIDE._resolve_editor_replacement(self, "Generate", model=True, data=True)

    def _save_editor_changes(
        self, action: str, *, model: bool, data: bool, cancelled: Optional[Callable[[], bool]] = None
    ) -> bool:
        saves = []
        for editor, widget, frame, extension, label in (
            (self._model_editor_state, self.model_text, self.model_frame, ".mod", "Model"),
            (self._data_editor_state, self.data_text, self.data_frame, ".dat", "Data"),
        ):
            if not (model if widget is self.model_text else data):
                continue
            content = self._get_editor_text(widget)
            if content == editor.saved_text:
                continue
            path = editor.path or filedialog.asksaveasfilename(
                parent=self,
                defaultextension=extension,
                filetypes=[(f"{label} files", f"*{extension}"), ("All files", "*.*")],
            )
            if not path:
                return False
            saves.append((editor, frame, path, content, label))

        for editor, frame, path, content, label in saves:
            if cancelled is not None and cancelled():
                return False
            try:
                with open(path, "w", encoding="utf-8") as saved_file:
                    saved_file.write(content)
            except (OSError, UnicodeError) as exc:
                logging.getLogger(__name__).exception("Failed to save editor changes before %s", action)
                messagebox.showerror(action, f"Could not save {label.lower()} changes:\n{exc}", parent=self)
                return False
            editor.path = path
            editor.saved_text = content
            self.editor_notebook.tab(frame, text=f"{label}: {os.path.basename(path)}")
            self._save_session()
        return True

    def _run_genai_generate(self, prompt_input: _PromptInput) -> None:
        """Generate model and data from the docked GenAI composer input."""
        provider, model_name = self.genai_provider, self.genai_model
        if not provider or not model_name:
            messagebox.showwarning("GenAI", "No GenAI model selected.")
            return

        try:
            gen_module = self._import_selected_genai_module()
        except Exception as exc:
            logging.getLogger(__name__).exception("Failed to load GenAI method")
            self.status_var.set("GenAI: error")
            messagebox.showerror("GenAI Error", _concise_genai_error(exc))
            return

        if not self._prepare_genai_generation():
            return

        operation = self._start_foreground_operation(
            kind="genai-generate",
            label="Generate Model & Data",
            header="GenAI: Generating model and data...",
            status=(
                f"GenAI: generating with {provider} • {model_name} • "
                f"method={self._label_for_method(self.genai_method_var.get())} ..."
            ),
        )
        if operation is None:
            return
        runner = _GenAIRequestRunner(
            operation, provider, model_name, gen_module, bool(self.verbose_llm_var.get()), self.after, self._append_output
        )
        self._append_output(
            self._format_prompt_for_output("Prompt", prompt_input),
            operation.session_id,
        )
        self._clear_pending_genai_revisions()

        # Use the visible request timestamp for filenames
        display_ts = self._session_state.timestamps.get(operation.session_id, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        safe_ts = display_ts.replace(":", "-").replace(" ", "_")

        def run():
            try:
                tmp_dir = os.path.join(os.getcwd(), "tmp")
                os.makedirs(tmp_dir, exist_ok=True)
                # Unique filenames per request
                model_target, data_target = OPLIDE._unique_timestamped_model_data_paths(Path(tmp_dir), "gen_pyopl", safe_ts)
                model_path = str(model_target)
                data_path = str(data_target)

                assessment = runner.generate(prompt_input, model_path, data_path)

                with open(model_path, "r", encoding="utf-8") as f:
                    model_code = f.read()
                with open(data_path, "r", encoding="utf-8") as f:
                    data_code = f.read()

                if operation.cancel_requested:
                    return

                def apply_results():
                    if operation.cancel_requested:
                        return
                    self._finish_foreground_operation(operation)
                    # Load into editors
                    self.model_text.delete("1.0", tk.END)
                    self.model_text.insert(tk.END, model_code)
                    self.data_text.delete("1.0", tk.END)
                    self.data_text.insert(tk.END, data_code)
                    # Update file paths and tabs
                    self._model_editor_state.path = model_path
                    self._data_editor_state.path = data_path
                    self._record_output_session_artifacts(operation.session_id, model_text=model_code, data_text=data_code)
                    self.editor_notebook.tab(self.model_frame, text=f"Model: {os.path.basename(model_path)}")
                    self.editor_notebook.tab(self.data_frame, text=f"Data: {os.path.basename(data_path)}")
                    # Highlight
                    self.highlight(self.model_text, is_data=False)
                    self.highlight(self.data_text, is_data=True)
                    self._mark_editor_baselines_saved()
                    # Output and status
                    self._append_output("\nGenAI: Generation complete.\n", operation.session_id)
                    if assessment:
                        self._append_output(f"\nAssessment:\n{assessment}\n", operation.session_id)
                    self.status_var.set("GenAI: generation complete")
                    self._clear_genai_composer()
                    try:
                        self._save_session()
                    except Exception:
                        pass

                self.after(0, apply_results)

            except Exception as e:

                def on_error(e):
                    if operation.cancel_requested:
                        return
                    self._finish_foreground_operation(operation)
                    messagebox.showerror("GenAI Error", _concise_genai_error(e))
                    self._append_output(f"\nGenAI Error: {e}\n", operation.session_id)
                    self.status_var.set("GenAI: error")

                self.after(0, on_error, e)

        runner.start(run)

    def genai_feedback(self) -> None:
        """Open the docked GenAI composer in Ask mode."""
        self._open_genai_panel("ask")

    def _prompt_unsaved_editor_changes(self, action: str) -> Optional[bool]:
        return messagebox.askyesnocancel(
            "Unsaved Changes",
            "The editors have unsaved changes.\n\n"
            f"Yes: Save changes and {action}.\n"
            f"No: Discard changes and {action}.\n"
            "Cancel: Leave the editors unchanged.",
            parent=self,
        )

    def _resolve_editor_replacement(
        self,
        action: str,
        *,
        model: bool,
        data: bool,
        cancelled: Optional[Callable[[], bool]] = None,
    ) -> bool:
        if cancelled is not None and cancelled():
            return False
        model_dirty = model and self._get_editor_text(self.model_text) != self._model_editor_state.saved_text
        data_dirty = data and self._get_editor_text(self.data_text) != self._data_editor_state.saved_text
        if not model_dirty and not data_dirty:
            return True
        keep = OPLIDE._prompt_unsaved_editor_changes(self, action)
        if keep is None or (cancelled is not None and cancelled()):
            return False
        if keep:
            return OPLIDE._save_editor_changes(self, action, model=model_dirty, data=data_dirty, cancelled=cancelled)
        return OPLIDE._discard_unsaved_editor_changes(self, action, model=model_dirty, data=data_dirty, cancelled=cancelled)

    def _discard_unsaved_editor_changes(
        self,
        action: str,
        *,
        model: bool = True,
        data: bool = True,
        cancelled: Optional[Callable[[], bool]] = None,
    ) -> bool:
        replacements = []
        try:
            for editor, widget in (
                (self._model_editor_state, self.model_text),
                (self._data_editor_state, self.data_text),
            ):
                if not (model if widget is self.model_text else data):
                    continue
                if self._get_editor_text(widget) == editor.saved_text:
                    continue
                if editor.path:
                    with open(editor.path, "r", encoding="utf-8") as saved_file:
                        content = saved_file.read()
                else:
                    content = editor.saved_text
                replacements.append((editor, widget, content))
        except (OSError, UnicodeError) as exc:
            logging.getLogger(__name__).exception("Failed to discard editor changes before %s", action)
            messagebox.showerror(action, f"Could not restore the saved files:\n{exc}", parent=self)
            return False
        if cancelled is not None and cancelled():
            return False
        for editor, widget, content in replacements:
            self._replace_editor_buffer(widget, content, is_data=widget is self.data_text)
            editor.saved_text = self._get_editor_text(widget)
        return True

    def _prepare_genai_feedback_files(self) -> tuple[Optional[str], Optional[str]]:
        """Resolve unsaved edits before writing the files used by Ask."""
        if self._has_unsaved_editor_changes():
            keep = OPLIDE._prompt_unsaved_editor_changes(self, "Ask")
            if keep is None:
                return None, None
            if not keep and not OPLIDE._discard_unsaved_editor_changes(self, "Ask"):
                return None, None

        model_path, data_path = self._ensure_model_data_saved()
        if model_path:
            for editor, widget in (
                (self._model_editor_state, self.model_text),
                (self._data_editor_state, self.data_text),
            ):
                if editor.path:
                    editor.saved_text = self._get_editor_text(widget)
                    self._update_editor_tab(widget)
        return model_path, data_path

    def _run_genai_feedback(self, prompt_input: _PromptInput) -> None:
        """Request GenAI feedback from the docked composer input."""
        provider, model_name = self.genai_provider, self.genai_model
        if not provider or not model_name:
            messagebox.showwarning("GenAI", "No GenAI model selected.")
            return

        # Track if a data file actually existed before this request
        had_data_file = bool(self._data_editor_state.path and os.path.exists(self._data_editor_state.path))

        model_path, data_path = self._prepare_genai_feedback_files()
        if not model_path:
            return

        try:
            gen_module = self._import_selected_genai_module()
        except Exception as exc:
            logging.getLogger(__name__).exception("Failed to load GenAI method")
            self.status_var.set("GenAI: error")
            messagebox.showerror("GenAI Error", _concise_genai_error(exc))
            return

        operation = self._start_foreground_operation(
            kind="genai-feedback",
            label="Ask",
            header="GenAI: Requesting feedback...",
            status="GenAI: requesting feedback...",
            model_file=model_path,
            data_file=data_path,
        )
        if operation is None:
            return
        runner = _GenAIRequestRunner(
            operation, provider, model_name, gen_module, bool(self.verbose_llm_var.get()), self.after, self._append_output
        )
        self._append_output(
            self._format_prompt_for_output("Question", prompt_input),
            operation.session_id,
        )
        self._clear_pending_genai_revisions()

        # Use visible request timestamp for filenames
        display_ts = self._session_state.timestamps.get(operation.session_id, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        safe_ts = display_ts.replace(":", "-").replace(" ", "_")

        # Ensure a temp directory exists for any timestamped revised files
        tmp_dir = os.path.join(os.getcwd(), "tmp")
        os.makedirs(tmp_dir, exist_ok=True)

        def run():
            try:
                result = runner.feedback(prompt_input, model_path, data_path)

                feedback = result.get("feedback", "No feedback returned.")
                revised_model = str(result.get("revised_model") or "")
                revised_data = str(result.get("revised_data") or "")

                if operation.cancel_requested:
                    return

                def after_feedback():
                    if operation.cancel_requested:
                        return
                    self._finish_foreground_operation(operation)
                    self._append_output(f"\nFeedback:\n{feedback}\n", operation.session_id)
                    if revised_model or revised_data:
                        self._set_pending_genai_revisions(
                            _PendingGenAIRevision(
                                revised_model=revised_model,
                                revised_data=revised_data,
                                current_model=self.model_text.get("1.0", tk.END),
                                current_data=self.data_text.get("1.0", tk.END),
                                model_path=model_path,
                                data_path=data_path or "",
                                safe_ts=safe_ts,
                                had_data_file=had_data_file,
                                session_id=operation.session_id,
                            )
                        )
                    self._clear_genai_composer()

                    self.status_var.set("GenAI: feedback complete")
                    try:
                        self._save_session()
                    except Exception:
                        pass

                self.after(0, after_feedback)
            except Exception as e:

                def on_error(e):
                    if operation.cancel_requested:
                        return
                    self._finish_foreground_operation(operation)
                    messagebox.showerror("GenAI Error", _concise_genai_error(e))
                    self._append_output(f"\nGenAI Error: {e}\n", operation.session_id)
                    self.status_var.set("GenAI: error")

                self.after(0, on_error, e)

        runner.start(run)

    def _genai_solve_and_explain(self) -> None:
        """Solve the current model/data and ask GenAI to explain the solution in lay terms."""
        # Ensure model/data are saved to files and get paths
        model_path, data_path = self._ensure_model_data_saved()
        if not model_path:
            return

        # Ensure run_model uses these exact files and update tabs/highlighting
        try:
            self._model_editor_state.path = model_path
            self._data_editor_state.path = data_path
            try:
                self.editor_notebook.tab(
                    self.model_frame, text=f"Model: {os.path.basename(self._model_editor_state.path or '')}"
                )
                self.editor_notebook.tab(self.data_frame, text=f"Data: {os.path.basename(self._data_editor_state.path or '')}")
                self._update_editor_tab(self.model_text)
                self._update_editor_tab(self.data_text)
            except Exception:
                pass
            try:
                self.highlight(self.model_text, is_data=False)
                self.highlight(self.data_text, is_data=True)
            except Exception:
                pass
        except Exception:
            pass

        # Start solve using existing run_model flow (re-uses multiprocessing and UI updates)
        self.run_model(explain_after_solve=True, model_file_override=model_path, data_file_override=data_path)

    # --- Theme ---
    def set_theme(self, theme_name: str) -> None:
        """Switch ttkbootstrap theme and reapply widget colors."""
        if theme_name not in (_LIGHT_THEME, _DARK_THEME):
            return
        self.theme_var.set(theme_name)
        try:
            self.style.theme_use(theme_name)
        except Exception:
            self.style = tb.Style(theme=theme_name)
        self._apply_theme_colors()
        try:
            self.update_idletasks()
        except Exception:
            pass
        # Re-highlight for contrast
        self.highlight(self.model_text, is_data=False)
        self.highlight(self.data_text, is_data=True)
        # Persist settings
        self._save_settings()

    def _strip_focus_from_ttk_layout(self, layout: Any) -> Any:
        """Remove ttk focus elements so buttons do not render the dotted focus motif."""
        stripped_layout: list[tuple[str, Any]] = []
        for element_name, element_options in layout:
            normalized_name = element_name.lower()
            if normalized_name == "focus" or normalized_name.endswith(".focus"):
                children = element_options.get("children", []) if element_options else []
                stripped_layout.extend(self._strip_focus_from_ttk_layout(children))
                continue

            updated_options = dict(element_options) if element_options else {}
            if "children" in updated_options:
                updated_options["children"] = self._strip_focus_from_ttk_layout(updated_options["children"])
            stripped_layout.append((element_name, updated_options))
        return stripped_layout

    def _configure_tk_scrollbar(
        self,
        scrollbar: Any,
        *,
        thumb_bg: str,
        active_bg: str,
        trough_bg: str,
        border_color: str,
    ) -> None:
        """Apply explicit colors to classic Tk scrollbars that do not follow ttk themes."""
        try:
            if scrollbar is None or not scrollbar.winfo_exists():
                return
            scrollbar.config(
                bg=thumb_bg,
                activebackground=active_bg,
                troughcolor=trough_bg,
                relief=tk.FLAT,
                bd=0,
                highlightthickness=0,
                highlightbackground=border_color,
                highlightcolor=border_color,
                elementborderwidth=0,
                activerelief=tk.FLAT,
            )
        except Exception:
            pass

    def _replace_scrolled_text_vbar(self, text_widget: Any) -> None:
        """Swap ScrolledText's native vertical scrollbar for a ttk one so themes apply on macOS."""
        try:
            if text_widget is None or not text_widget.winfo_exists():
                return
            current_vbar = getattr(text_widget, "vbar", None)
            if current_vbar is None or not current_vbar.winfo_exists():
                return
            if isinstance(current_vbar, ttk.Scrollbar):
                return
            parent = getattr(text_widget, "frame", text_widget.master)
            current_vbar.destroy()
            replacement_vbar = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=text_widget.yview)
            text_widget.configure(yscrollcommand=replacement_vbar.set)
            text_widget.vbar = replacement_vbar
        except Exception:
            pass

    def _overlay_scrollbar(
        self,
        widget: tk.Text | tk.Listbox | ttk.Treeview,
        scrollbar: tk.Scrollbar | ttk.Scrollbar,
        *,
        orient: str = tk.VERTICAL,
        on_scroll: Optional[Callable[[], None]] = None,
    ) -> None:
        """Float a transient scrollbar above its scrollable widget."""
        view = widget.xview if orient == tk.HORIZONTAL else widget.yview
        border = 0 if isinstance(widget, ttk.Treeview) else int(widget.cget("highlightthickness"))
        hide_job: Optional[str] = None
        show_job: Optional[str] = None
        previous_first: Optional[float] = None
        scrollbar_visible = False

        def hide() -> None:
            nonlocal hide_job, scrollbar_visible
            hide_job = None
            scrollbar.place_forget()
            scrollbar_visible = False

        def show() -> None:
            nonlocal hide_job, show_job, scrollbar_visible
            show_job = None
            if hide_job is not None:
                self.after_cancel(hide_job)
            if not scrollbar_visible:
                if orient == tk.HORIZONTAL:
                    scrollbar.place(
                        in_=widget,
                        relx=0,
                        rely=1,
                        relwidth=1,
                        width=-2 * border,
                        anchor="sw",
                        x=border,
                        y=-border,
                    )
                else:
                    scrollbar.place(
                        in_=widget,
                        relx=1,
                        rely=0,
                        relheight=1,
                        height=-2 * border,
                        anchor="ne",
                        x=-border,
                        y=border,
                    )
                scrollbar.lift()
                scrollbar_visible = True
            hide_job = self.after(1200, hide)

        def update(first: float, last: float) -> None:
            nonlocal previous_first, hide_job, show_job, scrollbar_visible
            scrollbar.set(first, last)
            position = float(first)
            if previous_first is not None and position != previous_first and (position > 0 or float(last) < 1):
                if scrollbar_visible:
                    show()
                elif show_job is None:
                    show_job = self.after_idle(show)
            elif position <= 0 and float(last) >= 1:
                if hide_job is not None:
                    self.after_cancel(hide_job)
                    hide_job = None
                if show_job is not None:
                    self.after_cancel(show_job)
                    show_job = None
                scrollbar.place_forget()
                scrollbar_visible = False
            previous_first = position
            if on_scroll is not None:
                on_scroll()

        def destroy(event: tk.Event) -> None:
            if event.widget == widget and hide_job is not None:
                self.after_cancel(hide_job)
            if event.widget == widget and show_job is not None:
                self.after_cancel(show_job)

        if orient == tk.HORIZONTAL:
            widget.configure(xscrollcommand=update)
        else:
            widget.configure(yscrollcommand=update)
        widget.bind("<Destroy>", destroy, add="+")
        self.after_idle(lambda: update(*view()))

    def _apply_theme_colors(self) -> None:
        """Apply text widget colors based on theme."""
        theme = self.theme_var.get()
        self._apply_macos_theme_appearance(theme)
        colors = OPLIDE._theme_palette(theme)
        OPLIDE._apply_theme_base_widgets(self, colors)
        OPLIDE._apply_theme_styles(self, colors)
        OPLIDE._apply_theme_optional_widgets(self, colors)
        window = self._genai_diff_preview_window
        if window is not None and window.winfo_exists():
            OPLIDE._theme_dialog(self, window)
            for text_widget in self._genai_diff_preview_texts.values():
                self._configure_diff_preview_tags(text_widget)

    def _theme_dialog(self, dialog: tk.Toplevel) -> None:
        dialog.configure(bg=OPLIDE._theme_palette(self.theme_var.get())["root_bg"])

    @staticmethod
    def _theme_palette(theme: str) -> dict[str, str]:
        if theme == _DARK_THEME:
            dark = "#121212"
            return {
                "root_bg": dark,
                "editor_bg": dark,
                "editor_fg": "#c4c4c4",
                "caret_fg": "#d4d4d4",
                "active_line_bg": "#1f1f1f",
                "sidebar_bg": dark,
                "output_bg": "#151515",
                "output_fg": "#d4d4d4",
                "error_fg": "white",
                "paned_bg": dark,
                "sidebar_fg": "#d4d4d4",
                "sidebar_muted": "#9d9d9d",
                "list_select_bg": "#264f78",
                "inset_border": "#303030",
                "status_bg": dark,
                "status_fg": "#d4d4d4",
                "status_meta_fg": "#9d9d9d",
                "scrollbar_thumb_bg": "#424242",
                "scrollbar_active_bg": "#555555",
                "scrollbar_trough_bg": dark,
                "ttk_scrollbar_trough_bg": dark,
            }
        return {
            "root_bg": "#f8f9fa",
            "editor_bg": "#ffffff",
            "editor_fg": "#212529",
            "caret_fg": "#212529",
            "active_line_bg": "#f2f3f5",
            "sidebar_bg": "#ffffff",
            "output_bg": "#f8f9fa",
            "output_fg": "#212529",
            "error_fg": "black",
            "paned_bg": "#f8f9fa",
            "sidebar_fg": "#212529",
            "sidebar_muted": "#6b7785",
            "list_select_bg": "#cfe0ff",
            "inset_border": "#ced4da",
            "status_bg": "#f8f9fa",
            "status_fg": "#364152",
            "status_meta_fg": "#7b8794",
            "scrollbar_thumb_bg": "#c1c9d0",
            "scrollbar_active_bg": "#adb5bd",
            "scrollbar_trough_bg": "#f1f3f5",
            "ttk_scrollbar_trough_bg": "#ffffff",
        }

        pass

    @staticmethod
    def _apply_theme_base_widgets(self: Any, colors: dict[str, str]) -> None:
        self.configure(bg=colors["root_bg"])
        for pane_name in ("editor_output_paned", "top_row_paned", "bottom_row_paned"):
            pane = getattr(self, pane_name, None)
            if pane is not None and pane.winfo_exists():
                pane.config(bg=colors["paned_bg"], bd=0, relief=tk.FLAT, sashrelief=tk.FLAT)
        output_frame = getattr(self, "output_frame", None)
        if output_frame is not None:
            output_frame.config(
                bg=colors["root_bg"],
                highlightbackground=colors["inset_border"],
                highlightcolor=colors["inset_border"],
            )
        editor_config = {
            "bg": colors["editor_bg"],
            "fg": colors["editor_fg"],
            "insertbackground": colors["caret_fg"],
            "selectbackground": colors["list_select_bg"],
            "selectforeground": colors["editor_fg"],
            "relief": tk.FLAT,
            "bd": 0,
            "highlightthickness": 1,
            "highlightbackground": colors["inset_border"],
            "highlightcolor": colors["inset_border"],
        }
        for widget_name in ("model_text", "data_text"):
            widget = getattr(self, widget_name, None)
            if widget is not None:
                widget.config(**editor_config)
                widget.tag_configure("CURRENT_LINE", background=colors["active_line_bg"])
                OPLIDE._update_active_line_highlight(self, widget)
        for gutter_name in ("model_gutter", "data_gutter"):
            gutter = getattr(self, gutter_name, None)
            if gutter is not None:
                gutter.configure_colors(colors["editor_bg"], colors["status_meta_fg"], colors["editor_fg"])
        for widget_name in ("output_text", "_solver_log_text"):
            output = getattr(self, widget_name, None)
            if output is not None:
                output.config(
                    bg=colors["output_bg"],
                    fg=colors["output_fg"],
                    selectbackground=colors["list_select_bg"],
                    selectforeground=colors["output_fg"],
                    relief=tk.FLAT,
                    bd=0,
                    highlightthickness=0,
                    padx=self.style.scaling.logical(5),
                    pady=self.style.scaling.logical(5),
                    highlightbackground=colors["inset_border"],
                    highlightcolor=colors["inset_border"],
                )

    @staticmethod
    def _apply_theme_styles(self: Any, colors: dict[str, str]) -> None:
        try:
            style = self.style
            style.configure("Editor.TFrame", background=colors["editor_bg"])
            style.configure(
                "Sidebar.TCheckbutton",
                background=colors["sidebar_bg"],
                foreground=colors["sidebar_fg"],
                indicatormargin=(0, 0, 4, 0),
            )
            style.configure("TEntry", borderwidth=1, bordercolor=colors["inset_border"])
            style.map("TEntry", bordercolor=[("focus", colors["inset_border"])])
            if self.theme_var.get() == _DARK_THEME:
                tab_strip_bg = "#242424"
                style.configure("TFrame", background=colors["root_bg"])
                style.configure("TLabel", background=colors["root_bg"], foreground=colors["sidebar_fg"])
                style.configure("TLabelframe", background=colors["root_bg"], bordercolor=colors["inset_border"])
                style.configure("TLabelframe.Label", background=colors["root_bg"], foreground=colors["sidebar_fg"])
                style.configure(
                    "TEntry",
                    borderwidth=1,
                    bordercolor=colors["inset_border"],
                    fieldbackground=colors["editor_bg"],
                    foreground=colors["editor_fg"],
                )
                style.configure(
                    "TNotebook",
                    background=tab_strip_bg,
                    lightcolor=tab_strip_bg,
                    darkcolor=tab_strip_bg,
                    bordercolor=tab_strip_bg,
                    tabmargins=(6, 2, 2, 0),
                )
                style.configure(
                    "TNotebook.Tab",
                    padding=(12, 6),
                    background=tab_strip_bg,
                    foreground=colors["sidebar_muted"],
                    bordercolor=tab_strip_bg,
                )
                style.map(
                    "TNotebook.Tab",
                    background=[("selected", colors["editor_bg"])],
                    lightcolor=[("selected", colors["editor_bg"]), ("!selected", tab_strip_bg)],
                    bordercolor=[("selected", colors["editor_bg"])],
                    foreground=[("selected", colors["sidebar_fg"])],
                )
                style.configure("TButton", background=colors["inset_border"], foreground=colors["sidebar_fg"])
                style.map("TButton", background=[("active", "#383838"), ("pressed", "#383838")])
            else:
                style.configure("TNotebook.Tab", padding=(12, 6))
            style.configure("Review.TFrame", background=colors["root_bg"])
            style.configure(
                "Review.TNotebook",
                background=colors["root_bg"],
                lightcolor=colors["root_bg"],
                darkcolor=colors["root_bg"],
                bordercolor=colors["inset_border"],
            )
            style.configure("Review.TNotebook.Tab", background=colors["root_bg"])
            style.map(
                "Review.TNotebook.Tab",
                background=[("selected", colors["root_bg"]), ("!selected", colors["root_bg"])],
                lightcolor=[("selected", colors["root_bg"]), ("!selected", colors["root_bg"])],
                bordercolor=[("selected", colors["inset_border"])],
            )
            style.configure("Sidebar.TFrame", background=colors["sidebar_bg"])
            style.configure(
                "SidebarHeader.TLabel",
                background=colors["sidebar_bg"],
                foreground=colors["sidebar_fg"],
                font=(self.interface_font_family, 13, "bold"),
            )
            style.configure(
                "SidebarSection.TLabel",
                background=colors["sidebar_bg"],
                foreground=colors["sidebar_fg"],
                font=(self.interface_font_family, 10, "bold"),
            )
            style.configure(
                "SidebarSubtle.TLabel",
                background=colors["sidebar_bg"],
                foreground=colors["sidebar_muted"],
                font=(self.interface_font_family, 9),
            )
            for style_name, background, foreground, active_background in (
                ("GenaiMode.TButton", colors["paned_bg"], colors["sidebar_muted"], colors["inset_border"]),
                ("GenaiModeActive.TButton", colors["inset_border"], colors["sidebar_fg"], colors["inset_border"]),
                (
                    "GenaiPanelModeActive.TButton",
                    colors["list_select_bg"],
                    colors["sidebar_fg"],
                    colors["list_select_bg"],
                ),
            ):
                style.configure(
                    style_name,
                    background=background,
                    foreground=foreground,
                    borderwidth=0,
                    focusthickness=0,
                    padding=(10, 5),
                    font=self.interface_button_font,
                )
                style.map(style_name, background=[("active", active_background), ("pressed", active_background)])
            button_layout = OPLIDE._strip_focus_from_ttk_layout(self, style.layout("TButton"))
            for style_name in ("TButton", "GenaiMode.TButton", "GenaiModeActive.TButton", "GenaiPanelModeActive.TButton"):
                style.layout(style_name, button_layout)
            style.configure("StatusBar.TFrame", background=colors["status_bg"])
            style.configure(
                "StatusBar.TLabel",
                background=colors["status_bg"],
                foreground=colors["status_fg"],
                font=self.interface_button_font,
            )
            style.configure(
                "StatusBarMeta.TLabel",
                background=colors["status_bg"],
                foreground=colors["status_meta_fg"],
                font=self.interface_button_font,
            )
            for orientation in ("Vertical", "Horizontal"):
                scrollbar_style = f"{orientation}.TScrollbar"
                style.configure(
                    scrollbar_style,
                    background=colors["ttk_scrollbar_trough_bg"],
                    troughcolor=colors["ttk_scrollbar_trough_bg"],
                    bordercolor=colors["ttk_scrollbar_trough_bg"],
                    darkcolor=colors["ttk_scrollbar_trough_bg"],
                    lightcolor=colors["ttk_scrollbar_trough_bg"],
                    relief=tk.FLAT,
                    borderwidth=0,
                    arrowsize=0,
                )
        except Exception:
            pass

    @staticmethod
    def _apply_theme_optional_widgets(self: Any, colors: dict[str, str]) -> None:
        OPLIDE._apply_optional_widget_styles(self, colors)
        OPLIDE._apply_theme_lists_and_surface(self, colors)
        OPLIDE._apply_theme_scrollbars(self, colors)
        OPLIDE._apply_theme_error_tags(self, colors)

    @staticmethod
    def _apply_optional_widget_styles(self: Any, colors: dict[str, str]) -> None:
        for widget_name, style_name in (("status_bar", "StatusBar.TFrame"), ("editor_notebook", "TNotebook")):
            widget = getattr(self, widget_name, None)
            if widget is not None:
                try:
                    widget.configure(style=style_name, **({"padding": 0} if widget_name == "editor_notebook" else {}))
                except Exception:
                    pass
        for index, label in enumerate(getattr(self, "status_bar_labels", [])):
            try:
                label.configure(style="StatusBar.TLabel" if index == 0 else "StatusBarMeta.TLabel")
            except Exception:
                pass
        editor_config = {
            "bg": colors["editor_bg"],
            "fg": colors["editor_fg"],
            "insertbackground": colors["caret_fg"],
            "selectbackground": colors["list_select_bg"],
            "selectforeground": colors["editor_fg"],
            "relief": tk.FLAT,
            "bd": 0,
            "highlightthickness": 1,
            "highlightbackground": colors["inset_border"],
            "highlightcolor": colors["inset_border"],
        }
        prompt = getattr(self, "genai_prompt_text", None)
        if prompt is not None:
            prompt.config(**editor_config)
            prompt.tag_configure("genai_placeholder", foreground=colors["sidebar_muted"])

    @staticmethod
    def _apply_theme_lists_and_surface(self: Any, colors: dict[str, str]) -> None:
        empty_icon = getattr(self, "genai_attachment_empty_icon", None)
        if empty_icon is not None:
            empty_icon.config(bg=colors["editor_bg"])
        for widget_name in ("genai_attachment_listbox", "request_listbox"):
            widget = getattr(self, widget_name, None)
            if widget is not None:
                widget.config(
                    bg=colors["editor_bg"],
                    fg=colors["editor_fg"],
                    selectbackground=colors["list_select_bg"],
                    selectforeground=colors["editor_fg"],
                    relief=tk.FLAT,
                    highlightthickness=0,
                )
        surface = getattr(self, "sessions_surface", None)
        if surface is not None:
            surface.config(
                bg=colors["sidebar_bg"],
                highlightthickness=1,
                highlightbackground=colors["inset_border"],
                highlightcolor=colors["inset_border"],
            )
        request_list = getattr(self, "request_listbox", None)
        if request_list is not None:
            request_list.config(borderwidth=self.style.scaling.logical(5), highlightthickness=0)

    @staticmethod
    def _apply_theme_scrollbars(self: Any, colors: dict[str, str]) -> None:
        prompt = getattr(self, "genai_prompt_text", None)
        for widget in (
            getattr(self, "model_text", None),
            getattr(self, "data_text", None),
            getattr(self, "output_text", None),
            prompt,
        ):
            if widget is not None:
                self._configure_tk_scrollbar(
                    getattr(widget, "vbar", None),
                    thumb_bg=colors["scrollbar_thumb_bg"],
                    active_bg=colors["scrollbar_active_bg"],
                    trough_bg=colors["scrollbar_trough_bg"],
                    border_color=colors["inset_border"],
                )

    @staticmethod
    def _apply_theme_error_tags(self: Any, colors: dict[str, str]) -> None:
        for widget_name in ("model_text", "data_text"):
            widget = getattr(self, widget_name, None)
            if widget is not None:
                widget.tag_configure("ERROR", background="#e06c75", foreground=colors["error_fg"])

    # --- Settings ---
    def _init_settings_storage(self) -> None:
        """Initialize settings storage path."""
        try:
            config_dir = Path(user_config_dir(APP_NAME))
            config_dir.mkdir(parents=True, exist_ok=True)
            self._config_path = config_dir / CONFIG_FILENAME
        except Exception:
            # Fallback to current working directory
            self._config_path = Path(os.getcwd()) / CONFIG_FILENAME

    def _load_settings(self) -> dict[str, Any]:
        """Load settings from disk."""
        try:
            if hasattr(self, "_config_path") and self._config_path.exists():
                return _read_ide_settings(self._config_path)
        except Exception as e:
            print(f"Warning: failed to load settings: {e}")
        return {}

    def _save_settings(self) -> None:
        """Save current settings to disk."""
        try:
            payload = {
                "theme": self.theme_var.get() if hasattr(self, "theme_var") else _LIGHT_THEME,
                "font-size": int(getattr(self, "current_font_size", 12)),
                "solver": (
                    self.solver.get() if hasattr(self, "solver") and self.solver.get() in ("gurobi", "highs") else "gurobi"
                ),
                "verbose-llm-logs": bool(self.verbose_llm_var.get()) if hasattr(self, "verbose_llm_var") else False,
                "display-solver-progress": (
                    bool(self.display_solver_progress_var.get()) if hasattr(self, "display_solver_progress_var") else True
                ),
                "genai-selection": (
                    f"{self.genai_provider}|{self.genai_model}"
                    if getattr(self, "genai_provider", None) and getattr(self, "genai_model", None)
                    else ""
                ),
                "genai-method": self.genai_method_var.get() if hasattr(self, "genai_method_var") else "pyopl_generative",
            }
            _write_ide_settings(self._config_path, payload)
        except Exception as e:
            print(f"Warning: failed to save settings: {e}")

    def _get_editor_text(self, text_widget: tk.Text) -> str:
        """Return editor content without Tk's implicit trailing newline."""
        return text_widget.get("1.0", "end-1c")

    def _mark_editor_baselines_saved(self) -> None:
        """Record the current model/data editor contents as the clean close baseline."""
        try:
            self._model_editor_state.saved_text = self._get_editor_text(self.model_text)
        except Exception:
            self._model_editor_state.saved_text = ""
        try:
            self._data_editor_state.saved_text = self._get_editor_text(self.data_text)
        except Exception:
            self._data_editor_state.saved_text = ""

    def _has_unsaved_editor_changes(self) -> bool:
        """Return True when either model or data editor differs from its saved baseline."""
        try:
            if self._get_editor_text(self.model_text) != self._model_editor_state.saved_text:
                return True
        except Exception:
            pass
        try:
            if self._get_editor_text(self.data_text) != self._data_editor_state.saved_text:
                return True
        except Exception:
            pass
        return False

    def _confirm_quit_with_unsaved_changes(self) -> bool:
        """Ask whether to quit with unsaved model/data editor changes."""
        return bool(
            messagebox.askyesno(
                "Unsaved Changes",
                "Are you sure you want to quit? There are unsaved changes",
                parent=self,
            )
        )

    def _on_close(self) -> None:
        """Persist settings and close the app."""
        if self._has_unsaved_editor_changes() and not self._confirm_quit_with_unsaved_changes():
            return
        setattr(self, "_shutting_down", True)
        self._exemplar_save_state.closed = True
        OPLIDE._cancel_editor_highlights(self)
        exemplar_search_cleanup = getattr(self, "_exemplar_search_cleanup", None)
        if callable(exemplar_search_cleanup):
            exemplar_search_cleanup()
        try:
            self._ide_bridge.stop()
        except Exception:
            pass
        try:
            self.stop_model()
        except Exception:
            pass
        try:
            self._solver_ipc.stop()
            self._cleanup_solver_ipc(cancel_queue_thread=True)
        except Exception:
            pass
        self._save_settings()
        try:
            self._save_session()
        except Exception:
            pass
        self._genai_attachments.cleanup()
        try:
            self.destroy()
        finally:
            try:
                self.quit()
            except Exception:
                pass

    # --- Shortcuts ---
    def _bind_shortcuts(self) -> None:
        """Bind keyboard shortcuts."""
        self.bind_all("<Control-s>", self.save_current_buffer)
        self.bind_all("<Control-n>", self._new_model_shortcut)
        self.bind_all("<Control-o>", self._open_file_shortcut)
        self.bind_all("<Control-r>", self._run_model_shortcut)
        self.bind_all("<Control-g>", self._genai_generate_shortcut)
        self.bind_all("<Control-i>", self._genai_feedback_shortcut)
        self.bind_all("<Control-e>", self._genai_solve_and_explain_shortcut)
        self.bind_all("<Control-f>", self._find_shortcut)
        self.bind_all("<Control-slash>", self._toggle_comment)
        self.bind_all("<Control-period>", self._toggle_paragraph)
        self.bind_all("<Control-bracketright>", self._indent_lines)
        self.bind_all("<Control-bracketleft>", self._unindent_lines)
        self.bind_all("<Control-q>", self._close_shortcut)

        if sys.platform == "darwin":
            self.bind_all("<Command-s>", self.save_current_buffer)
            self.bind_all("<Command-n>", self._new_model_shortcut)
            self.bind_all("<Command-o>", self._open_file_shortcut)
            self.bind_all("<Command-r>", self._run_model_shortcut)
            self.bind_all("<Command-g>", self._genai_generate_shortcut)
            self.bind_all("<Command-i>", self._genai_feedback_shortcut)
            self.bind_all("<Command-e>", self._genai_solve_and_explain_shortcut)
            self.bind_all("<Command-f>", self._find_shortcut)
            self.bind_all("<Command-slash>", self._toggle_comment)
            self.bind_all("<Command-period>", self._toggle_paragraph)
            self.bind_all("<Command-bracketright>", self._indent_lines)
            self.bind_all("<Command-bracketleft>", self._unindent_lines)

    def _close_shortcut(self, event: Optional[tk.Event] = None) -> str:
        """Keyboard shortcut handler for closing the IDE."""
        self._on_close()
        return "break"

    def _new_model_shortcut(self, event: Optional[tk.Event] = None) -> str:
        """Keyboard shortcut handler for creating a new model."""
        self.new_model()
        return "break"

    def _open_file_shortcut(self, event: Optional[tk.Event] = None) -> str:
        """Keyboard shortcut handler for opening a model or data file."""
        self.open_file()
        return "break"

    def _open_model_shortcut(self, event: Optional[tk.Event] = None) -> str:
        """Compatibility handler for opening a model directly."""
        self.open_model()
        return "break"

    def _open_data_shortcut(self, event: Optional[tk.Event] = None) -> str:
        """Compatibility handler for opening data directly."""
        self.open_data()
        return "break"

    def _find_shortcut(self, event: Optional[tk.Event] = None) -> str:
        self._open_find_replace_dialog(False)
        return "break"

    def _replace_shortcut(self, event: Optional[tk.Event] = None) -> str:
        self._open_find_replace_dialog(True)
        return "break"

    def _run_model_shortcut(self, event: Optional[tk.Event] = None) -> str:
        # While running, do not repurpose this shortcut for Stop (Stop has no shortcut).
        if self._solver_ipc.process and self._solver_ipc.process.is_alive():
            return "break"
        self.run_model()
        return "break"

    def _genai_generate_shortcut(self, event: Optional[tk.Event] = None) -> str:
        self.genai_generate()
        return "break"

    def _genai_feedback_shortcut(self, event: Optional[tk.Event] = None) -> str:
        self.genai_feedback()
        return "break"

    def _genai_solve_and_explain_shortcut(self, event: Optional[tk.Event] = None) -> str:
        self._genai_solve_and_explain()
        return "break"

    def _undo_shortcut(self, event: Optional[tk.Event] = None) -> str:
        self._undo()
        return "break"

    def _redo_shortcut(self, event: Optional[tk.Event] = None) -> str:
        self._redo()
        return "break"

    def save_current_buffer(self, event: Optional[tk.Event] = None) -> str:
        """Save the current tab (model or data)."""
        try:
            idx = self.editor_notebook.index(self.editor_notebook.select())
            if idx == 0:
                self.save_model()
            else:
                self.save_data()
        except Exception:
            # Fallback: try saving both if tab cannot be detected
            self.save_model()
            self.save_data()
        return "break"

    def save_current_buffer_as(self, event: Optional[tk.Event] = None) -> str:
        """Save-as for the current tab (model or data)."""
        try:
            idx = self.editor_notebook.index(self.editor_notebook.select())
            if idx == 0:
                self.save_model_as()
            else:
                self.save_data_as()
        except Exception:
            pass
        return "break"

    def show_about(self) -> None:
        """About dialog."""
        try:
            # Import version/year from package init if available
            from . import __version__, __year__
        except Exception:
            __version__ = "unknown"
            __year__ = ""

        messagebox.showinfo(
            "About Rhetor",
            f"Rhetor {__version__}\n\n© {__year__} University of Edinburgh",
        )

    # --- GenAI model discovery ---
    def _build_genai_model_menus_async(self) -> None:
        """Discover models in a background thread and populate the GenAI menu on completion."""
        if self._genai_loading:
            return
        self._genai_loading = True
        discovery_queue: queue.Queue[dict[str, list[str]]] = queue.Queue(maxsize=1)

        # Placeholder UI
        try:
            self.genai_menu.delete(0, tk.END)
        except Exception:
            pass
        self.genai_menu.add_command(label="Loading models...", state="disabled")
        try:
            self.menubar.entryconfig("GenAI", state="normal")
        except Exception:
            pass

        def discover() -> None:
            provider_models: dict[str, list[str]] = {"openai": [], "elm": [], "google": [], "ollama": []}
            try:
                provider_models["openai"] = list_openai_models()
            except Exception:
                provider_models["openai"] = []
            try:
                provider_models["elm"] = list_elm_models()
            except Exception:
                provider_models["elm"] = []
            try:
                provider_models["google"] = list_gemini_models()
            except Exception:
                provider_models["google"] = []
            try:
                provider_models["ollama"] = list_ollama_models()
            except Exception:
                provider_models["ollama"] = []
            discovery_queue.put(provider_models)

        self.after(50, self._poll_genai_model_discovery, discovery_queue)
        threading.Thread(target=discover, daemon=True).start()

    def _poll_genai_model_discovery(self, discovery_queue: queue.Queue[dict[str, list[str]]]) -> None:
        if getattr(self, "_shutting_down", False):
            return
        try:
            provider_models = discovery_queue.get_nowait()
        except queue.Empty:
            self.after(50, self._poll_genai_model_discovery, discovery_queue)
            return
        self._genai_loading = False
        self._populate_genai_model_menus(provider_models)

    def _populate_genai_model_menus(self, provider_models: dict[str, list[str]]) -> None:
        """Populate the GenAI menu with provider submenus and radio items per model."""
        if getattr(self, "_shutting_down", False):
            return
        if not hasattr(self, "genai_menu"):
            self.genai_menu = tk.Menu(self.menubar, tearoff=0)
            self.menubar.add_cascade(label="GenAI", menu=self.genai_menu)

        # Clear existing GenAI menu
        try:
            self.genai_menu.delete(0, tk.END)
        except Exception:
            pass

        self._genai_provider_models = provider_models
        any_models = any(len(v) > 0 for v in provider_models.values())
        active = getattr(self, "_active_operation", None)
        self._genai_provider_submenus: dict[str, tk.Menu] = {}

        if any_models:
            OPLIDE._add_genai_provider_menus(self, provider_models)
            OPLIDE._add_genai_menu_actions(self, active)
            OPLIDE._restore_genai_menu_selection(self, provider_models)
        else:
            OPLIDE._set_empty_genai_menu(self, active)

    def _add_genai_provider_menus(self, provider_models: dict[str, list[str]]) -> None:
        provider_labels = {"openai": "OpenAI", "elm": "ELM", "google": "Gemini", "ollama": "Ollama"}
        for provider_key, models in provider_models.items():
            if not models:
                continue
            submenu = tk.Menu(self.genai_menu, tearoff=0)
            self._genai_provider_submenus[provider_key] = submenu
            for model_name in sorted(models):
                submenu.add_radiobutton(
                    label=model_name,
                    variable=self.genai_selection_var,
                    value=f"{provider_key}|{model_name}",
                    command=self._make_select_model_cmd(provider_key, model_name),
                )
            self.genai_menu.add_cascade(label=provider_labels[provider_key], menu=submenu)

    def _add_genai_menu_actions(self, active: Optional[_ForegroundOperation]) -> None:
        method_menu = tk.Menu(self.genai_menu, tearoff=0)
        for label, key in self._genai_methods:
            method_menu.add_radiobutton(
                label=label,
                variable=self.genai_method_var,
                value=key,
                command=self._make_select_genai_method_cmd(key),
            )
        self.genai_menu.add_separator()
        self.genai_menu.add_cascade(label="Method", menu=method_menu)
        self.genai_menu.add_checkbutton(
            label="Show GenAI Panel",
            onvalue=True,
            offvalue=False,
            variable=self.show_genai_panel_var,
            command=self._toggle_genai_panel_visibility,
        )
        self.genai_menu.add_separator()
        if active is not None:
            self.genai_menu.add_command(label=f"Interrupt {active.label}", command=self.interrupt_active_operation)
        else:
            self.genai_menu.add_command(
                label="Solve & Explain", command=self._genai_solve_and_explain, accelerator=self._accel("E")
            )
        if getattr(self, "debug", False):
            self.genai_menu.add_separator()
            self.genai_menu.add_checkbutton(
                label="Verbose LLM progress logs",
                onvalue=True,
                offvalue=False,
                variable=self.verbose_llm_var,
                command=self._save_settings,
            )
        try:
            self.menubar.entryconfig("GenAI", state="normal")
        except Exception:
            pass

    def _restore_genai_menu_selection(self, provider_models: dict[str, list[str]]) -> None:
        choices = (
            (self.genai_provider, self.genai_model, False),
            (self._desired_genai_provider, self._desired_genai_model, True),
        )
        for provider, model, apply_selection in choices:
            if provider and model and model in (provider_models.get(provider) or []):
                self.genai_selection_var.set(f"{provider}|{model}")
                if apply_selection:
                    self._on_select_genai_model(provider, model)
                return
        if self.genai_provider and self.genai_model:
            return
        for provider in ("openai", "elm", "google", "ollama"):
            models = provider_models.get(provider) or []
            if models:
                self.genai_selection_var.set(f"{provider}|{models[0]}")
                self._on_select_genai_model(provider, models[0])
                return

    def _set_empty_genai_menu(self, active: Optional[_ForegroundOperation]) -> None:
        if active is not None:
            self.genai_menu.add_command(label=f"Interrupt {active.label}", command=self.interrupt_active_operation)
        else:
            self.genai_menu.add_command(label="No models available", state="disabled")
        try:
            self.menubar.entryconfig("GenAI", state=("normal" if active is not None else "disabled"))
        except Exception:
            pass

    def _make_select_genai_method_cmd(self, key: str) -> Callable[[], None]:
        """Factory for selecting generation method."""

        def _cmd() -> None:
            self._on_select_genai_method(key)

        return _cmd

    def _on_select_genai_method(self, method_key: str) -> None:
        """Update method selection and persist."""
        if getattr(self, "_shutting_down", False):
            return
        try:
            self.genai_method_var.set(method_key)
        except Exception:
            pass
        self._refresh_genai_panel_state()
        self._save_settings()

    def _import_selected_genai_module(self):
        """Import the selected generator module, falling back to generative."""
        import importlib

        key = self.genai_method_var.get() or "pyopl_generative"
        if key not in (method_key for _, method_key in GENAI_METHODS):
            key = "pyopl_generative"
            self.genai_method_var.set(key)
        module_name = f"pyopl.genai.{key}"
        try:
            return importlib.import_module(module_name)
        except ModuleNotFoundError as e:
            if e.name != module_name or key == "pyopl_generative":
                raise
            logging.getLogger(__name__).warning(f"Falling back to pyopl_generative due to import error: {e}")
            self.genai_method_var.set("pyopl_generative")
            return importlib.import_module("pyopl.genai.pyopl_generative")

    def _label_for_method(self, key: str) -> str:
        """Return UI label for a method key."""
        for label, k in self._genai_methods:
            if k == key:
                return label
        return "SyntAGM"

    def _make_select_model_cmd(self, provider_key: str, model_name: str) -> Callable[[], None]:
        """Factory for selecting a GenAI model."""

        def _cmd() -> None:
            self._on_select_genai_model(provider_key, model_name)

        return _cmd

    def _make_change_font_cmd(self, size: int) -> Callable[[], None]:
        """Factory for changing font size."""

        def _cmd() -> None:
            self._change_font_size(size)

        return _cmd

    def _make_theme_cmd(self, theme: str) -> Callable[[], None]:
        """Factory for changing theme."""

        def _cmd() -> None:
            self.after_idle(lambda: self.set_theme(theme))

        return _cmd

    def _open_url(self, url: str) -> None:
        """Open a URL in the default browser."""
        try:
            webbrowser.open_new_tab(url)
        except Exception as e:
            messagebox.showerror("Open URL", f"Failed to open URL:\n{url}\n\n{type(e).__name__}")

    def _on_select_genai_model(self, provider_key: str, model_name: str) -> None:
        """Update GenAI model selection and persist."""
        if getattr(self, "_shutting_down", False):
            return
        self.genai_provider = provider_key
        self.genai_model = model_name
        self._desired_genai_provider = provider_key
        self._desired_genai_model = model_name
        try:
            self.genai_selection_var.set(f"{provider_key}|{model_name}")
        except Exception:
            pass
        self._refresh_genai_panel_state()
        self._save_settings()


def _find_previous_match(
    text: str, pattern: str, boundary_off: int, use_regex: bool, case_sensitive: bool
) -> Optional[tuple[int, int]]:
    matches: list[tuple[int, int]] = []
    if use_regex:
        flags = 0 if case_sensitive else re.IGNORECASE
        matches = [(match.start(), match.end()) for match in re.finditer(pattern, text, flags)]
    elif case_sensitive:
        start_pos = 0
        while True:
            index = text.find(pattern, start_pos)
            if index == -1:
                break
            matches.append((index, index + len(pattern)))
            start_pos = index + max(1, len(pattern))
    else:
        escaped_pattern = re.escape(pattern)
        matches = [(match.start(), match.end()) for match in re.finditer(escaped_pattern, text, re.IGNORECASE)]

    previous_match: Optional[tuple[int, int]] = None
    for start, end in matches:
        if start < boundary_off:
            previous_match = (start, end)
        else:
            break
    return previous_match or (matches[-1] if matches else None)


class _FindReplaceDialog:
    def __init__(self, host: OPLIDE) -> None:
        self.parent = host
        self.data_text = host.data_text
        self._undo = host._undo
        self._redo = host._redo
        self._get_active_editor = host._get_active_editor
        self._on_text_change = host._on_text_change
        self.dialog: Optional[tk.Toplevel] = None

    def close(self) -> None:
        if self.dialog is not None and self.dialog.winfo_exists():
            self.dialog.destroy()

    def open(self) -> None:
        dlg = tk.Toplevel(self.parent)
        self.dialog = dlg
        dlg.title("Find and Replace")
        dlg.transient(self.parent)
        dlg.resizable(False, False)
        dlg.grab_set()

        # Allow undo/redo while the dialog is active by binding the
        # common shortcuts to the IDE handlers on the dialog. These
        # bindings run when focus is inside entry widgets.
        def _dlg_undo(ev: Optional[tk.Event] = None) -> str:
            self._undo()
            return "break"

        def _dlg_redo(ev: Optional[tk.Event] = None) -> str:
            self._redo()
            return "break"

        dlg.bind("<Control-z>", _dlg_undo)
        dlg.bind("<Control-Z>", _dlg_undo)
        dlg.bind("<Control-Shift-Z>", _dlg_redo)
        dlg.bind("<Control-y>", _dlg_redo)
        # macOS Command variants
        if sys.platform == "darwin":
            dlg.bind("<Command-z>", _dlg_undo)
            dlg.bind("<Command-Z>", _dlg_undo)
            dlg.bind("<Command-Shift-Z>", _dlg_redo)
            dlg.bind("<Command-y>", _dlg_redo)

        fg_var = tk.StringVar()
        rp_var = tk.StringVar()
        regex_var = tk.BooleanVar(value=False)
        case_var = tk.BooleanVar(value=False)

        ttk.Label(dlg, text="Find:").grid(row=0, column=0, sticky="w", padx=6, pady=(8, 2))
        find_entry = ttk.Entry(dlg, textvariable=fg_var, width=40)
        find_entry.grid(row=0, column=1, columnspan=3, padx=6, pady=(8, 2))

        ttk.Label(dlg, text="Replace:").grid(row=1, column=0, sticky="w", padx=6, pady=2)
        replace_entry = ttk.Entry(dlg, textvariable=rp_var, width=40)
        replace_entry.grid(row=1, column=1, columnspan=3, padx=6, pady=2)

        regex_cb = ttk.Checkbutton(dlg, text="Regex", variable=regex_var)
        regex_cb.grid(row=2, column=1, sticky="w", padx=6)
        case_cb = ttk.Checkbutton(dlg, text="Case sensitive", variable=case_var)
        case_cb.grid(row=2, column=2, sticky="w", padx=6)

        # Buttons
        def _highlight_match(start_idx: str, end_idx: str) -> None:
            w = self._get_active_editor()
            # Clear previous highlights and selection, then mark this match
            w.tag_remove("find_match", "1.0", tk.END)
            w.tag_remove("sel", "1.0", tk.END)
            w.tag_add("find_match", start_idx, end_idx)
            w.tag_add("sel", start_idx, end_idx)
            w.tag_configure("find_match", background="#ffe58f")
            w.mark_set("insert", end_idx)
            w.see(start_idx)

        def _find_next(ev: Optional[tk.Event] = None) -> str:
            pattern = find_entry.get()
            if not pattern:
                return "break"
            w = self._get_active_editor()
            text = w.get("1.0", "end-1c")
            # Choose a sensible start index: after current highlighted match,
            # or the widget's insert if it has focus, otherwise start of buffer.
            if w.tag_ranges("find_match"):
                start = w.index(w.tag_ranges("find_match")[1])
            elif w.focus_get() is w:
                start = w.index("insert")
            else:
                start = "1.0"
            # Convert start to integer offset (chars from 1.0)
            if regex_var.get():
                flags = 0 if case_var.get() else re.IGNORECASE
                try:
                    for m in re.finditer(pattern, text, flags):
                        s_off = m.start()
                        cnt = w.count("1.0", start, "chars")
                        if s_off >= (cnt[0] if cnt else 0):
                            # compute indices
                            s = w.index(f"1.0 + {m.start()} chars")
                            e = w.index(f"1.0 + {m.end()} chars")
                            _highlight_match(s, e)
                            return "break"
                except re.error:
                    messagebox.showerror("Regex error", "Invalid regular expression")
                    return "break"
            else:
                # use Tk text search
                if case_var.get():
                    res = w.search(pattern, start, tk.END)
                    if not res:
                        res = w.search(pattern, "1.0", start)
                else:
                    res = w.search(pattern, start, tk.END, nocase=True)
                    if not res:
                        res = w.search(pattern, "1.0", start, nocase=True)
                if res:
                    end = f"{res}+{len(pattern)}c"
                    _highlight_match(res, end)
            return "break"

        def _find_prev(ev: Optional[tk.Event] = None) -> str:
            pattern = find_entry.get()
            if not pattern:
                return "break"
            w = self._get_active_editor()
            text = w.get("1.0", "end-1c")
            ranges = w.tag_ranges("find_match")
            if ranges:
                start_idx = str(ranges[0])
            else:
                if w.tag_ranges("sel"):
                    start_idx = str(w.index("sel.first"))
                elif w.focus_get() is w:
                    start_idx = str(w.index("insert"))
                else:
                    start_idx = "1.0"
            sc = w.count("1.0", start_idx, "chars")
            boundary_off = sc[0] if sc else 0
            try:
                prev_match = _find_previous_match(text, pattern, boundary_off, regex_var.get(), case_var.get())
            except re.error:
                messagebox.showerror("Regex error", "Invalid regular expression")
                return "break"

            if prev_match:
                s_idx = w.index(f"1.0 + {prev_match[0]} chars")
                e_idx = w.index(f"1.0 + {prev_match[1]} chars")
                _highlight_match(s_idx, e_idx)
            return "break"

        def _replace_one() -> None:
            w = self._get_active_editor()
            try:
                sel_start = w.index("sel.first")
                sel_end = w.index("sel.last")
            except Exception:
                # if nothing selected, find next and then replace
                _find_next()
                try:
                    sel_start = w.index("sel.first")
                    sel_end = w.index("sel.last")
                except Exception:
                    # Fallback: use the currently highlighted match if present
                    ranges = w.tag_ranges("find_match")
                    if ranges:
                        sel_start = str(ranges[0])
                        sel_end = str(ranges[1])
                    else:
                        return
            replacement = replace_entry.get()
            if regex_var.get():
                # compute absolute offsets
                # Replace only the selected region using Text.replace so undo groups correctly
                segment = w.get(sel_start, sel_end)
                try:
                    new_segment = re.sub(find_entry.get(), replacement, segment, count=1)
                except re.error:
                    messagebox.showerror("Regex error", "Invalid regular expression")
                    return
                w.replace(sel_start, sel_end, new_segment)
            else:
                # Use Text.replace to make this a single undoable action
                w.replace(sel_start, sel_end, replacement)
            w.tag_remove("find_match", "1.0", tk.END)
            w.tag_remove("sel", "1.0", tk.END)
            # Notify change so UI state (dirty flag) updates
            try:
                self._on_text_change(w, is_data=(w is self.data_text))
            except Exception:
                pass
            w.tag_remove("sel", "1.0", tk.END)

        def _replace_all() -> None:
            w = self._get_active_editor()
            full = w.get("1.0", "end-1c")
            if regex_var.get():
                try:
                    flags = 0 if case_var.get() else re.IGNORECASE
                    new = re.sub(find_entry.get(), replace_entry.get(), full, flags=flags)
                except re.error:
                    messagebox.showerror("Regex error", "Invalid regular expression")
                    return
            else:
                if case_var.get():
                    new = full.replace(find_entry.get(), replace_entry.get())
                else:
                    # case-insensitive replace: do manual loop
                    pat = find_entry.get()
                    if not pat:
                        return
                    new = re.sub(re.escape(pat), lambda m: replace_entry.get(), full, flags=re.IGNORECASE)
            # Replace entire buffer in one operation so undo/redo works as expected
            w.replace("1.0", "end-1c", new)
            w.tag_remove("find_match", "1.0", tk.END)
            w.tag_remove("sel", "1.0", tk.END)
            try:
                self._on_text_change(w, is_data=(w is self.data_text))
            except Exception:
                pass
            w.tag_remove("sel", "1.0", tk.END)

        btn_frame = ttk.Frame(dlg)
        btn_frame.grid(row=3, column=0, columnspan=4, pady=8)
        ttk.Button(btn_frame, text="Prev", command=_find_prev).grid(row=0, column=0, padx=4)
        ttk.Button(btn_frame, text="Next", command=_find_next).grid(row=0, column=1, padx=4)
        ttk.Button(btn_frame, text="Replace", command=_replace_one).grid(row=0, column=2, padx=4)
        ttk.Button(btn_frame, text="Replace All", command=_replace_all).grid(row=0, column=3, padx=4)
        ttk.Button(btn_frame, text="Close", command=self.close).grid(row=0, column=4, padx=4)

        # Keyboard bindings inside dialog
        dlg.bind("<Return>", _find_next)
        dlg.bind("<Shift-Return>", _find_prev)
        dlg.protocol("WM_DELETE_WINDOW", self.close)
        find_entry.focus_set()


class _ComparisonDialog:
    def __init__(self, host: OPLIDE) -> None:
        self.parent = host
        self.model_file = host._model_editor_state.path
        self.data_file = host._data_editor_state.path
        self._selected_genai_model = lambda: (host.genai_provider, host.genai_model)
        self._active_operation = lambda: host._active_operation
        self._start_operation = host._start_foreground_operation
        self._finish_operation = host._finish_foreground_operation
        self._interrupt_operation = host.interrupt_active_operation
        self._append_output = host._append_output
        self._set_status = host.status_var.set
        self._after = host.after
        self.process_state = _ComparisonProcessState()
        self.dialog: Optional[tk.Toplevel] = None
        self._poll_after_id: Optional[str] = None
        self._active_request: Optional[_ComparisonRequest] = None

    def _cancel_poll(self) -> None:
        after_id = self._poll_after_id
        self._poll_after_id = None
        if after_id is not None and self.dialog is not None:
            try:
                self.dialog.after_cancel(after_id)
            except tk.TclError:
                pass

    def close(self) -> None:
        self._cancel_poll()
        self.process_state.interrupt()
        self._active_request = None
        active = self._active_operation()
        if active is not None and active.kind == "genai-observable-mapping":
            self._interrupt_operation()
        if self.dialog is not None and self.dialog.winfo_exists():
            self.dialog.destroy()

    def open(self) -> None:
        dialog = tk.Toplevel(self.parent)
        self.dialog = dialog
        dialog.title("Compare models")
        OPLIDE._theme_dialog(self.parent, dialog)
        dialog.transient(self.parent)
        dialog.geometry("760x600")
        dialog.minsize(680, 500)

        root = ttk.Frame(dialog, style="CompareDialog.TFrame", padding=12)
        root.pack(fill=tk.BOTH, expand=True)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(2, weight=1)
        colors = self.parent._theme_palette(self.parent.theme_var.get())
        self.parent.style.configure("CompareDialog.TFrame", background=colors["root_bg"])
        self.parent.style.configure("CompareDialog.TLabel", background=colors["root_bg"], foreground=colors["sidebar_fg"])
        self.parent.style.configure(
            "CompareDialog.TEntry",
            background=colors["root_bg"],
            fieldbackground=colors["root_bg"],
            foreground=colors["sidebar_fg"],
            borderwidth=1,
            bordercolor=colors["inset_border"],
        )
        self.parent.style.map("CompareDialog.TEntry", bordercolor=[("focus", colors["inset_border"])])

        strategy_frame = ttk.Frame(root, style="CompareDialog.TFrame")
        strategy_frame.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(strategy_frame, text="Comparison strategy", style="CompareDialog.TLabel").grid(row=0, column=0, padx=(0, 8))
        strategy_frame.columnconfigure(1, uniform="comparison-strategy")
        strategy_frame.columnconfigure(2, minsize=4)
        strategy_frame.columnconfigure(3, uniform="comparison-strategy")
        strategy_var = tk.StringVar(value="abstract")

        def set_strategy(strategy: str) -> None:
            strategy_var.set(strategy)
            abstract_button.configure(
                style=("GenaiPanelModeActive.TButton" if strategy == "abstract" else "GenaiMode.TButton")
            )
            concrete_button.configure(
                style=("GenaiPanelModeActive.TButton" if strategy == "concrete" else "GenaiMode.TButton")
            )

        strategy_button_width = max(len("Abstract"), len("Concrete"))
        abstract_button = ttk.Button(
            strategy_frame,
            text="Abstract",
            style="GenaiPanelModeActive.TButton",
            width=strategy_button_width,
            command=lambda: set_strategy("abstract"),
        )
        abstract_button.grid(row=0, column=1, sticky="ew")
        concrete_button = ttk.Button(
            strategy_frame,
            text="Concrete",
            style="GenaiMode.TButton",
            width=strategy_button_width,
            command=lambda: set_strategy("concrete"),
        )
        concrete_button.grid(row=0, column=3, sticky="ew")

        path_frame = tk.Frame(
            root,
            bg=colors["root_bg"],
            bd=0,
            highlightthickness=1,
            highlightbackground=colors["inset_border"],
            highlightcolor=colors["inset_border"],
            padx=10,
            pady=10,
        )
        path_frame.grid(row=1, column=0, sticky="ew")
        path_frame.columnconfigure(1, weight=1)
        path_frame.columnconfigure(3, minsize=90)

        left_model_var = tk.StringVar(value=self.model_file or "")
        left_data_var = tk.StringVar(value=self.data_file or "")
        right_model_var = tk.StringVar()
        right_data_var = tk.StringVar()
        observable_mapping_var = tk.StringVar()

        def comparison_request() -> _ComparisonRequest:
            return _ComparisonRequest(
                left_model_var.get().strip(),
                left_data_var.get().strip(),
                right_model_var.get().strip(),
                right_data_var.get().strip(),
                strategy_var.get(),
                observable_mapping_var.get().strip(),
            )

        def validate_request(request: _ComparisonRequest, *, include_mapping: bool = False) -> bool:
            try:
                request.validate_paths(include_mapping=include_mapping)
            except _ComparisonInputError as exc:
                show_error = messagebox.showwarning if exc.warning else messagebox.showerror
                show_error("Compare models", str(exc), parent=dialog)
                return False
            return True

        def browse_model(target: tk.StringVar) -> None:
            fname = filedialog.askopenfilename(
                parent=dialog,
                title="Select model file",
                filetypes=[("Model files", "*.mod"), ("All files", "*.*")],
            )
            if fname:
                target.set(fname)

        def browse_data(target: tk.StringVar) -> None:
            fname = filedialog.askopenfilename(
                parent=dialog,
                title="Select data file",
                filetypes=[("Data files", "*.dat"), ("All files", "*.*")],
            )
            if fname:
                target.set(fname)

        def browse_observable_mapping() -> None:
            fname = filedialog.askopenfilename(
                parent=dialog,
                title="Select observable mapping JSON",
                filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            )
            if fname:
                observable_mapping_var.set(fname)

        browse_buttons: list[ttk.Button] = []

        def add_path_row(
            row: int,
            label: str,
            var: tk.StringVar,
            browse_command: Callable[[], None],
        ) -> None:
            ttk.Label(path_frame, text=label, style="CompareDialog.TLabel").grid(
                row=row, column=0, sticky="w", padx=(0, 8), pady=4
            )
            entry = ttk.Entry(path_frame, textvariable=var, style="CompareDialog.TEntry")
            entry.grid(row=row, column=1, sticky="ew", pady=4)
            browse_button = ttk.Button(path_frame, text="Browse...", command=browse_command)
            browse_button.grid(row=row, column=2, sticky="ew", padx=(8, 0), pady=4)
            browse_buttons.append(browse_button)

        add_path_row(0, "Left model", left_model_var, lambda: browse_model(left_model_var))
        add_path_row(1, "Left data", left_data_var, lambda: browse_data(left_data_var))
        add_path_row(2, "Right model", right_model_var, lambda: browse_model(right_model_var))
        add_path_row(3, "Right data", right_data_var, lambda: browse_data(right_data_var))
        add_path_row(4, "Observable mapping", observable_mapping_var, browse_observable_mapping)
        mapping_generate_button = ttk.Button(path_frame, text="Generate")
        mapping_generate_button.grid(row=4, column=3, sticky="ew", padx=(8, 0), pady=4)

        result_frame = tk.Frame(
            root,
            bg=colors["root_bg"],
            bd=0,
            highlightthickness=1,
            highlightbackground=colors["inset_border"],
            highlightcolor=colors["inset_border"],
            padx=10,
            pady=10,
        )
        result_frame.grid(row=2, column=0, sticky="nsew", pady=(12, 0))
        result_frame.rowconfigure(0, weight=1)
        result_frame.columnconfigure(0, weight=1)

        result_text = scrolledtext.ScrolledText(
            result_frame,
            wrap=tk.WORD,
            height=14,
            bg=colors["root_bg"],
            fg=colors["output_fg"],
            relief=tk.FLAT,
            bd=0,
            highlightthickness=0,
        )
        self.parent._replace_scrolled_text_vbar(result_text)
        result_text.grid(row=0, column=0, sticky="nsew")
        self.parent._overlay_scrollbar(result_text, result_text.vbar)
        result_text.insert(tk.END, "Select a left and right model, then click Compare.\n")
        result_text.config(state="disabled")

        button_frame = ttk.Frame(root, style="CompareDialog.TFrame")
        button_frame.grid(row=3, column=0, sticky="ew", pady=(12, 0))
        button_frame.columnconfigure(0, weight=1)
        compare_button = ttk.Button(button_frame, text="Compare")
        compare_button.grid(row=0, column=1, padx=(0, 8))
        close_button = ttk.Button(button_frame, text="Close", command=self.close)
        close_button.grid(row=0, column=2)

        def set_compare_running(running: bool) -> None:
            state = "disabled" if running else "normal"
            for control in browse_buttons:
                control.config(state=state)
            mapping_generate_button.config(state=state)
            abstract_button.config(state=state)
            concrete_button.config(state=state)
            close_button.config(state=state)
            compare_button.config(
                text=("Interrupt" if running else "Compare"),
                command=(interrupt_compare if running else do_compare),
                state="normal",
            )

        def set_mapping_running(running: bool) -> None:
            state = "disabled" if running else "normal"
            for control in browse_buttons:
                control.config(state=state)
            abstract_button.config(state=state)
            concrete_button.config(state=state)
            compare_button.config(state=state)
            close_button.config(state=state)
            mapping_generate_button.config(
                text=("Interrupt" if running else "Generate"),
                command=(interrupt_mapping if running else generate_observable_mapping),
                state="normal",
            )

        def set_result(text: str) -> None:
            result_text.config(state="normal")
            result_text.delete("1.0", tk.END)
            result_text.insert(tk.END, text)
            result_text.config(state="disabled")

        def interrupt_mapping() -> None:
            active = self._active_operation()
            if active is None or active.kind != "genai-observable-mapping":
                return
            self._interrupt_operation()
            set_mapping_running(False)
            set_result("Observable mapping generation interrupted.\n")

        def generate_observable_mapping() -> None:
            request = comparison_request()
            if not validate_request(request):
                return
            left_model, right_model = request.left_model, request.right_model
            left_data, right_data = request.left_data, request.right_data
            selected_genai_provider, selected_genai_model = self._selected_genai_model()
            if not selected_genai_provider or not selected_genai_model:
                messagebox.showwarning(
                    "Compare models", "Select a GenAI provider and model before generating a mapping.", parent=dialog
                )
                return

            operation = self._start_operation(
                kind="genai-observable-mapping",
                label="Generate Observable Mapping",
                header="GenAI: Generating observable mapping...",
                status=f"GenAI: generating observable mapping with {selected_genai_provider} - {selected_genai_model} ...",
                model_file=left_model,
                data_file=left_data,
            )
            if operation is None:
                return
            set_mapping_running(True)
            self._append_output(
                f"Generating an observable mapping for:\n{left_model}\n{right_model}\n",
                operation.session_id,
            )

            def progress(message: str) -> None:
                if not operation.cancel_requested:
                    self._after(
                        0,
                        self._append_output,
                        (message if message.endswith("\n") else message + "\n"),
                        operation.session_id,
                    )

            def finish_cancelled() -> None:
                if dialog.winfo_exists():
                    set_mapping_running(False)
                self._finish_operation(operation)

            def run() -> None:
                try:
                    mapping_text = _generate_dialog_mapping_text(
                        left_model,
                        right_model,
                        left_data,
                        right_data,
                        request.strategy,
                        selected_genai_model,
                        selected_genai_provider,
                        progress,
                    )
                    if operation.cancel_requested:
                        self._after(0, finish_cancelled)
                        return

                    tmp_dir = Path.cwd() / "tmp"
                    tmp_dir.mkdir(parents=True, exist_ok=True)
                    descriptor, mapping_path = tempfile.mkstemp(
                        prefix="observable_mapping_",
                        suffix=".json",
                        dir=str(tmp_dir),
                        text=True,
                    )
                    with os.fdopen(descriptor, "w", encoding="utf-8") as file_obj:
                        file_obj.write(mapping_text)

                    def apply_mapping() -> None:
                        if operation.cancel_requested or not dialog.winfo_exists():
                            try:
                                os.unlink(mapping_path)
                            except OSError:
                                pass
                            finish_cancelled()
                            return
                        observable_mapping_var.set(mapping_path)
                        set_mapping_running(False)
                        self._finish_operation(operation)
                        set_result(f"Generated observable mapping:\n{mapping_path}\n\n{mapping_text}")
                        self._set_status("GenAI: observable mapping generated")

                    self._after(0, apply_mapping)
                except Exception as exc:

                    def on_error(error: Exception) -> None:
                        self._finish_operation(operation)
                        if operation.cancel_requested or not dialog.winfo_exists():
                            return
                        set_mapping_running(False)
                        detail = _concise_genai_error(error)
                        set_result(f"Observable mapping generation failed.\n\n{detail}\n")
                        messagebox.showerror("GenAI Error", detail, parent=dialog)
                        self._set_status("GenAI: observable mapping error")

                    self._after(0, on_error, exc)

            threading.Thread(target=run, daemon=True).start()

        def interrupt_compare() -> None:
            self._cancel_poll()
            self.process_state.interrupt()
            self._active_request = None
            set_compare_running(False)
            set_result("Comparison interrupted by user.\n")
            self._set_status("Compare models interrupted.")

        def poll_compare(request: _ComparisonRequest) -> None:
            if request is not self._active_request:
                return
            self._poll_after_id = None
            p = self.process_state.process
            if p is None or self.process_state.result_queue is None:
                return

            try:
                kind, payload = self.process_state.read_nowait()
            except queue.Empty:
                if p.is_alive():
                    self._poll_after_id = dialog.after(100, poll_compare, request)
                    return
                self.process_state.cleanup(cancel_queue_thread=True)
                self._active_request = None
                set_compare_running(False)
                set_result("Comparison failed.\n\nComparison process terminated unexpectedly.\n")
                self._set_status("Compare models failed: process terminated unexpectedly.")
                messagebox.showerror(
                    "Compare models",
                    "Comparison process terminated unexpectedly.",
                    parent=dialog,
                )
                return
            except ValueError as exc:
                kind, payload = "error", str(exc)

            self.process_state.finish()
            self._active_request = None
            set_compare_running(False)

            if kind == "success" and hasattr(payload, "status") and hasattr(payload, "proof_steps"):
                set_result(
                    _format_equivalence_result(
                        payload,
                        request.left_model,
                        request.right_model,
                        request.left_data,
                        request.right_data,
                        request.strategy,
                    )
                )
                self._set_status(f"Compare models: {payload.status}")
                return

            if kind == "validation_error":
                detail = str(payload)
                set_result(_format_comparison_validation_error(detail))
                self._set_status("Compare models: model validation issue")
                return

            detail = str(payload)
            logging.getLogger(__name__).error("Compare models failed: %s", detail)
            set_result(f"Comparison failed.\n\n{detail}\n")
            messagebox.showerror("Compare models", f"Comparison failed:\n{detail}", parent=dialog)

        def do_compare() -> None:
            request = comparison_request()
            if not validate_request(request, include_mapping=True):
                return

            try:
                self.process_state.start(request)
                self._active_request = request
                set_compare_running(True)
                set_result(f"Comparing models with the {request.strategy} strategy...\n")
                self._set_status("Compare models running...")
                self._poll_after_id = dialog.after(100, poll_compare, request)
            except Exception as exc:
                logging.getLogger(__name__).exception("Compare models failed")
                self._cancel_poll()
                self.process_state.interrupt()
                self._active_request = None
                set_compare_running(False)
                detail = f"{type(exc).__name__}: {exc}"
                set_result(f"Comparison failed.\n\n{detail}\n")
                messagebox.showerror("Compare models", f"Comparison failed:\n{detail}", parent=dialog)

        compare_button.config(command=do_compare)
        mapping_generate_button.config(command=generate_observable_mapping)

        def mapping_is_running() -> bool:
            active = self._active_operation()
            return active is not None and active.kind == "genai-observable-mapping"

        dialog.bind(
            "<Return>",
            lambda _event: (
                interrupt_compare()
                if self.process_state.process is not None
                else interrupt_mapping() if mapping_is_running() else do_compare()
            ),
        )
        dialog.bind(
            "<Escape>",
            lambda _event: (
                interrupt_compare()
                if self.process_state.process is not None
                else interrupt_mapping() if mapping_is_running() else self.close()
            ),
        )
        dialog.protocol(
            "WM_DELETE_WINDOW",
            lambda: (
                interrupt_compare()
                if self.process_state.process is not None
                else interrupt_mapping() if mapping_is_running() else self.close()
            ),
        )
        dialog.grab_set()
        dialog.focus_set()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    try:
        multiprocessing.set_start_method("spawn")
    except RuntimeError:
        pass

    ide = OPLIDE()
    ide.mainloop()
