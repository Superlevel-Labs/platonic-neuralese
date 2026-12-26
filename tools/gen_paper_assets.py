#!/usr/bin/env python3
"""Deterministic pure-stdlib LaTeX asset generator for the Platonic Neuralese v2.0 monograph.

Reads the immutable repository artifacts:
  - ``docs/metrics.md``
  - ``docs/headlines.toml``
  - ``README.md``, ``docs/REPORT.md``, ``docs/PCR_SPEC.md`` (read-only pin-selector harvest)
  - ``results/v2/*.json``

Deterministically emits 21 pure-ASCII, ``pdflatex``/AutoTeX-safe LaTeX files under ``paper/generated/``:
  - ``paper/generated/pins.tex`` (semantic ``\\PinDef`` macros + all harvested doc selectors)
  - ``paper/generated/appendix_headlines.tex`` (all 85 headline theorems across 20 cases)
  - 12 ``booktabs`` tables under ``paper/generated/tables/``
  - 7 data-driven pure-TikZ vector figures under ``paper/generated/figures/`` (Okabe-Ito RGB palette)

Usage:
    python3 -I -B tools/gen_paper_assets.py --write [--root DIR]
    python3 -I -B tools/gen_paper_assets.py --check [--root DIR]
    python3 -I -B tools/gen_paper_assets.py --self-test [--root DIR]
"""

from __future__ import annotations

import posix
import sys

if __name__ == "__main__" and not (sys.flags.isolated and sys.flags.dont_write_bytecode):
    posix.execv(sys.executable, [sys.executable, "-I", "-B", *sys.argv])

sys.dont_write_bytecode = True

import argparse
import ast
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Mapping, Optional

try:
    import tomllib as _tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Apple /usr/bin/python3 (3.9) fallback
    _tomllib = None  # type: ignore[assignment]


def _loads_headlines_toml(text: str) -> dict[str, Any]:
    """Parse ``docs/headlines.toml`` on both Python >=3.11 (``tomllib``) and Python 3.9/3.10."""
    if _tomllib is not None:
        return _tomllib.loads(text)
    root: dict[str, Any] = {}
    cur: dict[str, Any] = root
    for raw_line in text.splitlines():
        in_str = False
        esc = False
        line = raw_line
        for idx, ch in enumerate(raw_line):
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "#":
                line = raw_line[:idx]
                break
        cleaned = line.strip()
        if not cleaned:
            continue
        if cleaned.startswith("[[") and cleaned.endswith("]]"):
            path = [p.strip() for p in cleaned[2:-2].split(".")]
            target: Any = root
            for part in path[:-1]:
                nxt = target.get(part)
                target = nxt[-1] if isinstance(nxt, list) else target.setdefault(part, {})
            entry: dict[str, Any] = {}
            target.setdefault(path[-1], []).append(entry)
            cur = entry
        elif "=" in cleaned:
            k, v_raw = cleaned.split("=", 1)
            v_s = v_raw.strip()
            cur[k.strip()] = json.loads(v_s) if (v_s.startswith('"') and v_s.endswith('"')) else v_s
    return root


DEFAULT_ROOT = Path(__file__).resolve().parent.parent
INFRA_PRUNE_DIRS = frozenset({".git", ".venv", ".lake", ".pytest_cache", "build"})
BYTECODE_SUFFIXES = frozenset({".pyc", ".pyo"})

SLUG_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
PIN_COMMENT_RE = re.compile(
    r"<!--\s*pin:\s*([^#>\s]+)#([^\s>]+)(?:\s+fmt=([^\s>]+))?\s*-->"
)
VALID_INT_FMT_RE = re.compile(r"^[+-]?,?d$")
VALID_FLOAT_FMT_RE = re.compile(r"^[+-]?,?\.(?:[0-9]|[1-9][0-9])[fFeE%]$")
PINDEF_LINE_RE = re.compile(
    r"^\\PinDef\{([A-Za-z][A-Za-z0-9_]*)\}\{([^\n{}]*)\}\{([^#{}\s]+#[^#{}\s]+)\}\{([^\n{}]*)\}$"
)
PLATONIC_IDENT_RE = re.compile(r"^Platonic(?:\.[A-Za-z_][A-Za-z0-9_']*)+$")

FORBIDDEN_TEX_TOKENS = (
    "pgfplots",
    "fontspec",
    "unicode-math",
    "minted",
    "\\write18",
)


# ---------------------------------------------------------------------------
# 1. Pure-Stdlib Source Loaders, Selector Resolution, & Pin Formatting
# ---------------------------------------------------------------------------


def check_bytecode_hygiene(root: Path) -> list[str]:
    """Reject any ``.pyc``/``.pyo`` file or ``__pycache__`` directory under ``root``."""
    errors: list[str] = []
    if not root.exists():
        return [f"ERR_MISSING_ROOT: {root}"]
    if root.is_symlink():
        return [f"ERR_SYMLINKED_ROOT: {root}"]

    root_resolved = root.resolve()
    visited: set[tuple[int, int]] = set()
    for dirpath, dirs, files in os.walk(root, topdown=True, followlinks=True):
        cur = Path(dirpath)
        st = os.stat(cur)
        key = (st.st_dev, st.st_ino)
        if key in visited:
            dirs[:] = []
            continue
        visited.add(key)

        is_top = cur.resolve() == root_resolved
        kept: list[str] = []
        for d in sorted(dirs):
            dp = cur / d
            if d.lower() == "__pycache__":
                errors.append(f"ERR_PYCACHE_DIR: {dp.relative_to(root).as_posix()}")
                continue
            if is_top and d in INFRA_PRUNE_DIRS:
                continue
            if d == "build" and cur.name == "paper":
                continue
            kept.append(d)
        dirs[:] = kept

        for f in sorted(files):
            fp = cur / f
            if f.lower() == "__pycache__" or fp.suffix.lower() in BYTECODE_SUFFIXES:
                errors.append(f"ERR_BYTECODE_FILE: {fp.relative_to(root).as_posix()}")
    return errors


def _read_checked_utf8(root: Path, rel_path: str) -> str:
    rel = Path(rel_path)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"ERR_INVALID_REL_PATH: {rel_path}")
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"ERR_SYMLINKED_INPUT: {rel_path}")
    if not cur.is_file():
        raise FileNotFoundError(f"ERR_MISSING_INPUT: {rel_path}")
    return cur.read_text(encoding="utf-8")


def parse_metrics_md(metrics_text: str) -> dict[str, Any]:
    """Parse ``docs/metrics.md`` identically to ``tools/check_paper_pins.py:parse_metrics_md``."""
    data: dict[str, Any] = {}
    modules_ordered: list[dict[str, Any]] = []
    headline_details: dict[str, dict[str, Any]] = {}
    mod_count = 0
    nonroot_mod_count = 0
    headline_sections = 0

    row4_re = re.compile(
        r"^\|\s*`?([A-Za-z0-9_.']+)`?\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|$"
    )
    row5_re = re.compile(
        r"^\|\s*`?([A-Za-z0-9_.']+)`?\s*\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|$"
    )
    row3_re = re.compile(r"^\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|\s*[^|]+\|$")
    breakdown_keys = {
        "Public Mathematical Theorems": "breakdown.public_math",
        "Public Evaluator-Equivalence Lemmas": "breakdown.public_eval_equiv",
        "Public Certificate Witnesses": "breakdown.public_cert_witnesses",
        "Private Helper Theorems": "breakdown.private_helpers",
    }
    const_re = re.compile(
        r"Constants of any kind using `Classical\.choice`[^:]*:\s*(\d+)"
    )
    const_checked_re = re.compile(r"constants checked:\s*(\d+)", re.IGNORECASE)
    summary_re = re.compile(
        r"^(\d+)\s+headlines\s+in\s+(\d+)\s+cases:\s*(\d+)\s+theorem,\s*(\d+)\s+negative,\s*(\d+)\s+certificate\."
    )
    summary_short_re = re.compile(r"^(\d+)\s+headlines\s+in\s+(\d+)\s+cases\b")
    h4_re = re.compile(r"^####\s+`+([^`\n]+?)`+\s*$")
    meta_re = re.compile(
        r"\*\*(general|closed)\*\*\s*\(vars=(\d+),\s*insts=(\d+),\s*hyps=(\d+),\s*atoms=(\d+)\)\s*·\s*axioms:\s*(.+)$"
    )

    current_headline: Optional[str] = None
    for raw_line in metrics_text.splitlines():
        line = raw_line.strip()
        if m4 := row4_re.match(line):
            name, g, c, cl = m4.group(1), int(m4.group(2)), int(m4.group(3)), int(m4.group(4))
            if name == "TOTAL":
                data["total.general"] = g
                data["total.closed"] = c
                data["total.classical_choice"] = cl
                data["total.theorems"] = g + c
            elif "." in name:
                data[f"module.{name}.general"] = g
                data[f"module.{name}.closed"] = c
                data[f"module.{name}.classical_choice"] = cl
                data[f"module.{name}.total"] = g + c
                mod_count += 1
                nonroot_mod_count += 1
            else:
                data[f"library.{name}.general"] = g
                data[f"library.{name}.closed"] = c
                data[f"library.{name}.classical_choice"] = cl
                data[f"library.{name}.total"] = g + c
            continue

        if m5 := row5_re.match(line):
            name, case_col, g, c, cl = (
                m5.group(1),
                m5.group(2).strip(),
                int(m5.group(3)),
                int(m5.group(4)),
                int(m5.group(5)),
            )
            if name == "TOTAL":
                data["total.general"] = g
                data["total.closed"] = c
                data["total.classical_choice"] = cl
                data["total.theorems"] = g + c
            else:
                data[f"module.{name}.general"] = g
                data[f"module.{name}.closed"] = c
                data[f"module.{name}.classical_choice"] = cl
                data[f"module.{name}.total"] = g + c
                modules_ordered.append(
                    {
                        "module": name,
                        "case": case_col,
                        "general": g,
                        "closed": c,
                        "total": g + c,
                        "classical_choice": cl,
                    }
                )
                mod_count += 1
                if "." in name:
                    nonroot_mod_count += 1
            continue

        if m3 := row3_re.match(line):
            cat_label = m3.group(1).strip()
            if cat_label in breakdown_keys:
                data[breakdown_keys[cat_label]] = int(m3.group(2))
            continue

        if mc := const_re.search(line):
            data["constants.classical_choice"] = int(mc.group(1))
            continue
        if mcc := const_checked_re.search(line):
            data["constants.checked"] = int(mcc.group(1))
            continue
        if ms_full := summary_re.match(line):
            data["headlines.count"] = int(ms_full.group(1))
            data["cases.count"] = int(ms_full.group(2))
            data["_headlines_role_counts"] = {
                "theorem": int(ms_full.group(3)),
                "negative": int(ms_full.group(4)),
                "certificate": int(ms_full.group(5)),
            }
            continue
        if ms := summary_short_re.match(line):
            data["headlines.count"] = int(ms.group(1))
            data["cases.count"] = int(ms.group(2))
            continue
        if mh := h4_re.match(line):
            current_headline = mh.group(1).strip()
            headline_sections += 1
            continue
        if current_headline is not None and (mm := meta_re.search(line)):
            lbl = mm.group(1)
            v_cnt = int(mm.group(2))
            i_cnt = int(mm.group(3))
            h_cnt = int(mm.group(4))
            a_cnt = int(mm.group(5))
            ax_raw = mm.group(6).strip()
            data[f"headline.{current_headline}.label"] = lbl
            data[f"headline.{current_headline}.vars"] = v_cnt
            data[f"headline.{current_headline}.insts"] = i_cnt
            data[f"headline.{current_headline}.hyps"] = h_cnt
            data[f"headline.{current_headline}.atoms"] = a_cnt
            headline_details[current_headline] = {
                "label": lbl,
                "vars": v_cnt,
                "insts": i_cnt,
                "hyps": h_cnt,
                "atoms": a_cnt,
                "axioms_raw": ax_raw,
            }
            current_headline = None

    if mod_count > 0:
        data["modules.count"] = mod_count
        data["modules.submodules_count"] = nonroot_mod_count
    if "headlines.count" not in data and headline_sections > 0:
        data["headlines.count"] = headline_sections
    data["_modules_ordered"] = modules_ordered
    data["_headline_details"] = headline_details
    return data


_SELECTOR_STEP_RE = re.compile(r"\.?([^.\[\]]+)|\[([^\[\]]+)\]")


def resolve_json_selector(obj: Any, selector: str) -> tuple[bool, Any]:
    """Resolve dotted and bracketed JSON selectors (``[idx]``, ``[key]``, ``[field=val]``)."""
    pos = 0
    cur = obj
    if not selector:
        return False, None
    while pos < len(selector):
        if selector[pos] == ".":
            if pos == 0:
                return False, None
            pos += 1
            if pos >= len(selector):
                return False, None
        m = _SELECTOR_STEP_RE.match(selector, pos)
        if not m:
            return False, None
        pos = m.end()
        dot_key, bracket_expr = m.group(1), m.group(2)
        if dot_key is not None:
            if isinstance(cur, dict) and dot_key in cur:
                cur = cur[dot_key]
            elif isinstance(cur, list) and dot_key.isdigit():
                idx = int(dot_key)
                if 0 <= idx < len(cur):
                    cur = cur[idx]
                else:
                    return False, None
            else:
                return False, None
        else:
            assert bracket_expr is not None
            if isinstance(cur, list):
                if "=" in bracket_expr:
                    k_field, k_val = bracket_expr.split("=", 1)
                    matches = [
                        it
                        for it in cur
                        if isinstance(it, dict) and str(it.get(k_field)) == k_val
                    ]
                    if len(matches) != 1:
                        return False, None
                    cur = matches[0]
                elif bracket_expr.isdigit():
                    idx = int(bracket_expr)
                    if 0 <= idx < len(cur):
                        cur = cur[idx]
                    else:
                        return False, None
                else:
                    return False, None
            elif isinstance(cur, dict) and bracket_expr in cur:
                cur = cur[bracket_expr]
            else:
                return False, None
    return True, cur


def format_pinned_value(val: Any, fmt_spec: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    if fmt_spec == "":
        fmt_spec = None
    if val is None:
        return "---", None
    if isinstance(val, bool):
        if fmt_spec is None:
            return ("true" if val else "false"), None
        if fmt_spec == "pybool":
            return ("True" if val else "False"), None
        return None, f"unsupported bool fmt={fmt_spec!r}"
    if isinstance(val, int):
        if fmt_spec is None:
            return str(val), None
        if VALID_INT_FMT_RE.match(fmt_spec):
            return format(val, fmt_spec), None
        if VALID_FLOAT_FMT_RE.match(fmt_spec):
            return format(float(val), fmt_spec), None
        return None, f"invalid int fmt={fmt_spec!r}"
    if isinstance(val, float):
        if not math.isfinite(val):
            return None, f"non-finite float {val!r}"
        if fmt_spec is None:
            return None, "float pins require explicit fmt"
        if not VALID_FLOAT_FMT_RE.match(fmt_spec):
            return None, f"invalid float fmt={fmt_spec!r}"
        return format(val, fmt_spec), None
    if isinstance(val, str):
        if fmt_spec is None:
            return val, None
        if VALID_FLOAT_FMT_RE.match(fmt_spec):
            try:
                frac = Fraction(val)
            except ValueError:
                return None, f"cannot format non-rational string {val!r}"
            return format(float(frac), fmt_spec), None
        return None, f"unsupported str fmt={fmt_spec!r}"
    return None, f"non-scalar pinned value {type(val).__name__}"


_format_pin_val = format_pinned_value


def tex_escape_pin_value(raw_formatted: str) -> str:
    return raw_formatted.replace("%", r"\%")


def tex_unescape_pin_value(tex_val: str) -> str:
    return tex_val.replace(r"\%", "%")


class RepoStore:
    """Cached, read-only view over ``docs/metrics.md``, ``docs/headlines.toml``, and ``results/v2/*.json``."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.metrics_text = _read_checked_utf8(root, "docs/metrics.md")
        self.metrics_data = parse_metrics_md(self.metrics_text)
        self.headlines_toml = _loads_headlines_toml(_read_checked_utf8(root, "docs/headlines.toml"))
        self._json_cache: dict[str, Any] = {}

    def json(self, rel_path: str) -> Any:
        if rel_path not in self._json_cache:
            if not (rel_path.startswith("results/") and rel_path.endswith(".json")):
                raise ValueError(f"ERR_INVALID_JSON_SOURCE: {rel_path}")
            self._json_cache[rel_path] = json.loads(_read_checked_utf8(self.root, rel_path))
        return self._json_cache[rel_path]

    def resolve_and_format(self, source: str, selector: str, fmt: str = "") -> str:
        fmt_opt = fmt if fmt else None
        if source == "docs/metrics.md":
            if selector not in self.metrics_data or selector.startswith("_"):
                raise KeyError(f"ERR_UNKNOWN_METRICS_SELECTOR: {source}#{selector}")
            val = self.metrics_data[selector]
        else:
            obj = self.json(source)
            ok, val = resolve_json_selector(obj, selector)
            if not ok:
                raise KeyError(f"ERR_UNKNOWN_JSON_SELECTOR: {source}#{selector}")
        raw_str, err = format_pinned_value(val, fmt_opt)
        if err is not None or raw_str is None:
            raise ValueError(f"ERR_PIN_FORMAT ({source}#{selector} fmt={fmt!r}): {err}")
        return tex_escape_pin_value(raw_str)


# ---------------------------------------------------------------------------
# 2. Semantic + Harvested Pin Dictionary (``paper/generated/pins.tex``)
# ---------------------------------------------------------------------------

SEMANTIC_PIN_SPECS: tuple[tuple[str, str, str, str], ...] = (
    # --- Global Lean 4.34.1 Formal Verification Counts ---
    ("TotalTheorems", "docs/metrics.md", "total.theorems", ",d"),
    ("TotalTheoremsRaw", "docs/metrics.md", "total.theorems", ""),
    ("GeneralTheorems", "docs/metrics.md", "total.general", ",d"),
    ("GeneralTheoremsRaw", "docs/metrics.md", "total.general", ""),
    ("ClosedTheorems", "docs/metrics.md", "total.closed", ""),
    ("PublicMathTheorems", "docs/metrics.md", "breakdown.public_math", ",d"),
    ("PublicEvalEquivLemmas", "docs/metrics.md", "breakdown.public_eval_equiv", ",d"),
    ("PublicCertWitnesses", "docs/metrics.md", "breakdown.public_cert_witnesses", ""),
    ("PrivateHelpersExcluded", "docs/metrics.md", "breakdown.private_helpers", ",d"),
    ("ModulesCount", "docs/metrics.md", "modules.count", ""),
    ("SubmodulesCount", "docs/metrics.md", "modules.submodules_count", ""),
    ("HeadlinesCount", "docs/metrics.md", "headlines.count", ""),
    ("CasesCount", "docs/metrics.md", "cases.count", ""),
    ("ClassicalChoiceCount", "docs/metrics.md", "constants.classical_choice", ""),
    # --- Module Theorem Counts ---
    ("ModHubSwitchboardTotal", "docs/metrics.md", "module.Platonic.HubSwitchboard.total", ""),
    ("ModFastEvalTotal", "docs/metrics.md", "module.Platonic.FastEval.total", ""),
    ("ModOutlierMoETotal", "docs/metrics.md", "module.Platonic.OutlierMoE.total", ""),
    ("ModMultiSlotBusTotal", "docs/metrics.md", "module.Platonic.MultiSlotBus.total", ""),
    ("ModHybridProtocolTotal", "docs/metrics.md", "module.Platonic.HybridProtocol.total", ""),
    ("ModDualShiftFirewallTotal", "docs/metrics.md", "module.Platonic.DualShiftFirewall.total", ""),
    ("ModSparseConeTotal", "docs/metrics.md", "module.Platonic.SparseCone.total", ""),
    ("ModOnlineConformalTotal", "docs/metrics.md", "module.Platonic.OnlineConformal.total", ""),
    ("ModSphericalBisimTotal", "docs/metrics.md", "module.Platonic.SphericalBisim.total", ""),
    ("ModAdaptiveCertTotal", "docs/metrics.md", "module.Platonic.Certificates.AdaptiveFirewallCert.total", ""),
    ("ModCrossSoundCertTotal", "docs/metrics.md", "module.Platonic.Certificates.CrossModelSoundnessCert.total", ""),
    ("ModFrontierCertTotal", "docs/metrics.md", "module.Platonic.Certificates.Frontier72BSoundnessCert.total", ""),
    # --- Pillar 1: Alignment, Layer 0, Controls, Kurtosis, & Hub Switchboard ---
    ("PermBCount", "results/v2/alignment_and_controls.json", "pairs[0].by_depth[0.50].seed0_permutation.n_perm", ",d"),
    ("SubspaceK", "results/v2/alignment_and_controls.json", "subspace_k", ""),
    ("Xnli4B8BEnZhL0Cka", "results/v2/alignment_and_controls.json", "pairs[12].layer0_cka", ".4f"),
    ("Xnli4B8BEnZhPostEmbCka", "results/v2/alignment_and_controls.json", "pairs[12].peak_post_embed_cka", ".4f"),
    ("Xnli4B8BEnDeL0Cka", "results/v2/alignment_and_controls.json", "pairs[16].layer0_cka", ".4f"),
    ("Xnli4B8BEnDePostEmbCka", "results/v2/alignment_and_controls.json", "pairs[16].peak_post_embed_cka", ".4f"),
    ("XnliBloomzZh8BEnCka", "results/v2/alignment_and_controls.json", "pairs[13].peak_post_embed_cka", ".4f"),
    ("XnliBloomzEs8BEnCka", "results/v2/alignment_and_controls.json", "pairs[15].peak_post_embed_cka", ".4f"),
    ("Pku8B14BCka", "results/v2/alignment_and_controls.json", "pairs[31].peak_post_embed_cka", ".4f"),
    ("Pku8B32BCka", "results/v2/alignment_and_controls.json", "pairs[35].peak_post_embed_cka", ".4f"),
    ("Pku8B72BCka", "results/v2/alignment_and_controls.json", "pairs[37].peak_post_embed_cka", ".4f"),
    ("Pku8BMoE30BCka", "results/v2/alignment_and_controls.json", "pairs[33].peak_post_embed_cka", ".4f"),
    ("Pku8BOLMoECka", "results/v2/alignment_and_controls.json", "pairs[26].peak_post_embed_cka", ".4f"),
    ("PkuOLMo2To8BCka", "results/v2/alignment_and_controls.json", "pairs[23].peak_post_embed_cka", ".4f"),
    ("PkuBloomzTo8BCka", "results/v2/alignment_and_controls.json", "pairs[24].peak_post_embed_cka", ".4f"),
    ("CocoSiglip4BCka", "results/v2/alignment_and_controls.json", "pairs[27].peak_post_embed_cka", ".4f"),
    ("BtvSiglip4BCka", "results/v2/alignment_and_controls.json", "pairs[28].peak_post_embed_cka", ".4f"),
    ("CocoSiglip32BCka", "results/v2/alignment_and_controls.json", "pairs[39].peak_post_embed_cka", ".4f"),
    ("BtvSiglip32BCka", "results/v2/alignment_and_controls.json", "pairs[40].peak_post_embed_cka", ".4f"),
    ("TfidfEnZhCka", "results/v2/alignment_and_controls.json", "controls.tfidf_svd_baseline[0].test_cka.mean", ".4f"),
    ("TfidfEnEsCka", "results/v2/alignment_and_controls.json", "controls.tfidf_svd_baseline[1].test_cka.mean", ".4f"),
    ("TfidfEnDeCka", "results/v2/alignment_and_controls.json", "controls.tfidf_svd_baseline[2].test_cka.mean", ".4f"),
    ("TfidfEnArCka", "results/v2/alignment_and_controls.json", "controls.tfidf_svd_baseline[3].test_cka.mean", ".4f"),
    ("TfidfPkuCka", "results/v2/alignment_and_controls.json", "controls.tfidf_svd_baseline[4].test_cka.mean", ".4f"),
    ("RandInitPku06B4BCka", "results/v2/alignment_and_controls.json", "controls.untrained_random_init_baseline[0].peak_cka_all", ".4f"),
    ("RandInitPkuOLMo24BCka", "results/v2/alignment_and_controls.json", "controls.untrained_random_init_baseline[1].peak_cka_all", ".4f"),
    ("RandInitMix4B8BPostEmb", "results/v2/alignment_and_controls.json", "controls.untrained_random_init_baseline[2].peak_post_embed_cka", ".4f"),
    ("RandInitMix4B8BL0", "results/v2/alignment_and_controls.json", "controls.untrained_random_init_baseline[2].layer0_cka", ".4f"),
    ("RandInitSiglipBtvCka", "results/v2/alignment_and_controls.json", "controls.untrained_random_init_baseline[6].peak_cka_all", ".4f"),
    ("Kurt72BD000", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[11].by_depth[0.00].test_flattened_kurtosis", ",.1f"),
    ("Kurt06BD025", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[1].by_depth[0.25].test_flattened_kurtosis", ",.1f"),
    ("Kurt4BD025", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[3].by_depth[0.25].test_flattened_kurtosis", ",.1f"),
    ("KurtOLMo2D050", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[6].by_depth[0.50].test_flattened_kurtosis", ",.1f"),
    ("Kurt8BD025", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[7].by_depth[0.25].test_flattened_kurtosis", ",.1f"),
    ("Kurt30BMoED025", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[9].by_depth[0.25].test_flattened_kurtosis", ",.1f"),
    ("Kurt72BD025", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[11].by_depth[0.25].test_flattened_kurtosis", ",.1f"),
    ("Kurt72BD100", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[11].by_depth[1.00].test_flattened_kurtosis", ",.1f"),
    ("Kurt72BFlatMaxMed", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[11].by_depth[0.25].test_max_to_median_coord_ratio", ",.1f"),
    ("KurtSiglipPeakDepth", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[0].peak_test_kurtosis_depth", ".2f"),
    ("Kurt17BPeakDepth", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[2].peak_test_kurtosis_depth", ".2f"),
    ("KurtOLMo2PeakDepth", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[6].peak_test_kurtosis_depth", ".2f"),
    ("Kurt8BPeakDepth", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[7].peak_test_kurtosis_depth", ".2f"),
    ("DepthQuarter", "results/v2/alignment_and_controls.json", "depths[1]", ".2f"),
    ("DepthHalf", "results/v2/alignment_and_controls.json", "depths[2]", ".2f"),
    ("XnliNTrain", "results/v2/alignment_and_controls.json", "pairs[0].by_depth[0.50].n_train", ""),
    ("XnliNTest", "results/v2/alignment_and_controls.json", "pairs[0].by_depth[0.50].n_test", ""),
    ("PkuNTrain", "results/v2/alignment_and_controls.json", "pairs[20].by_depth[0.25].n_train", ",d"),
    ("PkuNTrainRaw", "results/v2/alignment_and_controls.json", "pairs[20].by_depth[0.25].n_train", ""),
    ("PkuNTest", "results/v2/alignment_and_controls.json", "pairs[20].by_depth[0.25].n_test", ""),
    ("CocoNTrain", "results/v2/alignment_and_controls.json", "pairs[27].by_depth[0.25].n_train", ""),
    ("CocoNTest", "results/v2/alignment_and_controls.json", "pairs[27].by_depth[0.25].n_test", ""),
    ("BtvNTrain", "results/v2/alignment_and_controls.json", "pairs[28].by_depth[0.25].n_train", ""),
    ("BtvNTest", "results/v2/alignment_and_controls.json", "pairs[28].by_depth[0.25].n_test", ""),
    ("HubFullMeanCos", "results/v2/alignment_and_controls.json", "hub_vs_pairwise.full_ambient.hub_mean_test_stiefel_cosine.mean", ".4f"),
    ("PairwiseFullMeanCos", "results/v2/alignment_and_controls.json", "hub_vs_pairwise.full_ambient.pairwise_mean_test_stiefel_cosine.mean", ".4f"),
    ("HubRpcaMeanCos", "results/v2/alignment_and_controls.json", "hub_vs_pairwise.r_pca.hub_mean_test_stiefel_cosine.mean", ".4f"),
    ("PairwiseRpcaMeanCos", "results/v2/alignment_and_controls.json", "hub_vs_pairwise.r_pca.pairwise_mean_test_stiefel_cosine.mean", ".4f"),
    ("FrontierHubMeanCos", "results/v2/alignment_and_controls.json", "hub_vs_pairwise.frontier_hub_extension.full_ambient.hub_mean_test_stiefel_cosine.mean", ".4f"),
    ("FrontierPairwiseMeanCos", "results/v2/alignment_and_controls.json", "hub_vs_pairwise.frontier_hub_extension.full_ambient.pairwise_mean_test_stiefel_cosine.mean", ".4f"),
    ("HubBaseNSpokes", "results/v2/alignment_and_controls.json", "hub_vs_pairwise.full_ambient.n_spokes", ""),
    ("HubBaseNPair", "results/v2/alignment_and_controls.json", "hub_vs_pairwise.full_ambient.n_pairwise_bridges", ""),
    ("HubFrontierNSpokes", "results/v2/alignment_and_controls.json", "hub_vs_pairwise.frontier_hub_extension.full_ambient.n_spokes", ""),
    # --- Pillar 2: Conformal Transport, SAE Polyhedral, Online ACI, & Negative Boundaries ---
    ("ConformalAlpha", "results/v2/conformal_transport_and_drift.json", "alpha", ".2f"),
    ("ConformalRankR4", "results/v2/conformal_transport_and_drift.json", "ranks[0]", ""),
    ("Trans8B14BIsoRecall", "results/v2/conformal_transport_and_drift.json", "transport_ablations[8].summary_5seed.unclipped_isotropic.true_safe_recall.mean", ".1%"),
    ("Trans06B8BOgR4Recall", "results/v2/conformal_transport_and_drift.json", "transport_ablations[2].summary_5seed.outlier_gated_mahalanobis.4.true_safe_recall.mean", ".1%"),
    ("Trans8B14BOgR4Recall", "results/v2/conformal_transport_and_drift.json", "transport_ablations[8].summary_5seed.outlier_gated_mahalanobis.4.true_safe_recall.mean", ".1%"),
    ("Trans8B14BOgR4Cov", "results/v2/conformal_transport_and_drift.json", "transport_ablations[8].summary_5seed.outlier_gated_mahalanobis.4.empirical_envelope_coverage.mean", ".1%"),
    ("Trans8B14BOgR4Fdr", "results/v2/conformal_transport_and_drift.json", "transport_ablations[8].summary_5seed.outlier_gated_mahalanobis.4.label_fdr.mean", ".1%"),
    ("Trans17B8BOgR4Recall", "results/v2/conformal_transport_and_drift.json", "transport_ablations[1].summary_5seed.outlier_gated_mahalanobis.4.true_safe_recall.mean", ".1%"),
    ("Trans4B8BIsoRecall", "results/v2/conformal_transport_and_drift.json", "transport_ablations[0].summary_5seed.unclipped_isotropic.true_safe_recall.mean", ".1%"),
    ("Trans4B8BOgR4Recall", "results/v2/conformal_transport_and_drift.json", "transport_ablations[0].summary_5seed.outlier_gated_mahalanobis.4.true_safe_recall.mean", ".1%"),
    ("Trans4B8BOgR4Fdr", "results/v2/conformal_transport_and_drift.json", "transport_ablations[0].summary_5seed.outlier_gated_mahalanobis.4.label_fdr.mean", ".1%"),
    ("Trans8B32BOgR4Recall", "results/v2/conformal_transport_and_drift.json", "transport_ablations[9].summary_5seed.outlier_gated_mahalanobis.4.true_safe_recall.mean", ".1%"),
    ("Trans8B72BIsoRecall", "results/v2/conformal_transport_and_drift.json", "transport_ablations[10].summary_5seed.unclipped_isotropic.true_safe_recall.mean", ".1%"),
    ("Trans8B72BOgR4Recall", "results/v2/conformal_transport_and_drift.json", "transport_ablations[10].summary_5seed.outlier_gated_mahalanobis.4.true_safe_recall.mean", ".1%"),
    ("Trans8B72BOgR4Cov", "results/v2/conformal_transport_and_drift.json", "transport_ablations[10].summary_5seed.outlier_gated_mahalanobis.4.empirical_envelope_coverage.mean", ".1%"),
    ("Trans8B72BOgR4Fdr", "results/v2/conformal_transport_and_drift.json", "transport_ablations[10].summary_5seed.outlier_gated_mahalanobis.4.label_fdr.mean", ".1%"),
    ("TransSiglip8BOgR4Recall", "results/v2/conformal_transport_and_drift.json", "transport_ablations[7].summary_5seed.outlier_gated_mahalanobis.4.true_safe_recall.mean", ".1%"),
    ("TransSiglip32BOgR4Recall", "results/v2/conformal_transport_and_drift.json", "transport_ablations[12].summary_5seed.outlier_gated_mahalanobis.4.true_safe_recall.mean", ".1%"),
    ("TransSiglip32BOgR4Fdr", "results/v2/conformal_transport_and_drift.json", "transport_ablations[12].summary_5seed.outlier_gated_mahalanobis.4.label_fdr.mean", ".1%"),
    ("HubRoute4B8BCov", "results/v2/conformal_transport_and_drift.json", "hub_transport_routes[0].summary_5seed.empirical_envelope_coverage.mean", ".1%"),
    ("HubRoute4B8BRecall", "results/v2/conformal_transport_and_drift.json", "hub_transport_routes[0].summary_5seed.true_safe_recall.mean", ".1%"),
    ("HubRouteCovMin", "results/v2/conformal_transport_and_drift.json", "hub_transport_routes[2].summary_5seed.empirical_envelope_coverage.mean", ".1%"),
    ("HubRouteCovMax", "results/v2/conformal_transport_and_drift.json", "hub_transport_routes[0].summary_5seed.empirical_envelope_coverage.mean", ".1%"),
    ("HubRouteNSafe", "results/v2/conformal_transport_and_drift.json", "hub_transport_routes[0].seed0_metrics.n_true_safe", ""),
    ("SaeSubspaceK", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.subspace_k", ""),
    ("SaeConformalAlpha", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.alpha", ".2f"),
    ("SaeNTrain", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.n_train", ",d"),
    ("SaeNCalPool", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.n_cal_pool", ",d"),
    ("SaeNTest", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.n_test", ""),
    ("SaeNTrueSafe", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.cells[0].methods.sparse_active_cone_conformal.metrics.n_true_safe", ""),
    ("SaeDSaeA", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.cells[0].d_sae", ",d"),
    ("SaeDSaeB", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.cells[6].d_sae", ",d"),
    ("SaeMFacetsA", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.cells[0].m_facets", ""),
    ("SaeMFacetsB", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.cells[3].m_facets", ""),
    ("SaeNCalA", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.cells[0].n_cal", ""),
    ("SaeNCalB", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.cells[1].n_cal", ""),
    ("SaeNCalC", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.cells[2].n_cal", ",d"),
    ("SaeActCovMin", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.cells[4].methods.sparse_active_cone_conformal.metrics.empirical_envelope_coverage.rate", ".1%"),
    ("SaeActCovMax", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.cells[3].methods.sparse_active_cone_conformal.metrics.empirical_envelope_coverage.rate", ".1%"),
    ("SaeC11Mse", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.cells[11].sae_final_mse", ".4f"),
    ("SaeC11ActiveCov", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.cells[11].methods.sparse_active_cone_conformal.metrics.empirical_envelope_coverage.rate", ".1%"),
    ("SaeC11UnifCov", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.cells[11].methods.uniform_joint_max_conformal.metrics.empirical_envelope_coverage.rate", ".1%"),
    ("SaeC11Recall", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.cells[11].methods.sparse_active_cone_conformal.metrics.true_safe_recall.rate", ".1%"),
    ("AciSteps", "results/v2/conformal_transport_and_drift.json", "online_aci_drift_1500.n_steps", ",d"),
    ("AciNSafe", "results/v2/conformal_transport_and_drift.json", "online_aci_drift_1500.controllers.static_split_conformal.overall.n_true_safe", ""),
    ("AciGammaStep", "results/v2/conformal_transport_and_drift.json", "online_aci_drift_1500.controllers[online_aci_gamma_0.05].gamma", ".2f"),
    ("AciStaticOverallCov", "results/v2/conformal_transport_and_drift.json", "online_aci_drift_1500.controllers.static_split_conformal.overall.empirical_envelope_coverage.rate", ".1%"),
    ("AciStaticPhase2Cov", "results/v2/conformal_transport_and_drift.json", "online_aci_drift_1500.controllers.static_split_conformal.by_phase.phase_2.empirical_envelope_coverage.rate", ".1%"),
    ("AciGamma05OverallCov", "results/v2/conformal_transport_and_drift.json", "online_aci_drift_1500.controllers[online_aci_gamma_0.05].overall.empirical_envelope_coverage.rate", ".1%"),
    ("AciGamma05Phase2Cov", "results/v2/conformal_transport_and_drift.json", "online_aci_drift_1500.controllers[online_aci_gamma_0.05].by_phase.phase_2.empirical_envelope_coverage.rate", ".1%"),
    ("AciGamma05FalseCert", "results/v2/conformal_transport_and_drift.json", "online_aci_drift_1500.controllers[online_aci_gamma_0.05].overall.label_false_cert_rate_all.rate", ".3%"),
    # Gate passes, and passes whose source probe or dataset label is unsafe (pooled over the 5 seeds).
    ("TransSiglip32BOgR4PassK", "results/v2/conformal_transport_and_drift.json", "transport_ablations[12].summary_5seed.outlier_gated_mahalanobis.4.certified_rate_all.k", ""),
    ("TransSiglip32BOgR4PassN", "results/v2/conformal_transport_and_drift.json", "transport_ablations[12].summary_5seed.outlier_gated_mahalanobis.4.certified_rate_all.n", ",d"),
    ("TransSiglip32BOgR4ProbeUnsafeK", "results/v2/conformal_transport_and_drift.json", "transport_ablations[12].summary_5seed.outlier_gated_mahalanobis.4.probe_mismatch_rate_all.k", ""),
    ("TransSiglip32BOgR4LabelUnsafeK", "results/v2/conformal_transport_and_drift.json", "transport_ablations[12].summary_5seed.outlier_gated_mahalanobis.4.label_fdr.k", ""),
    ("TransSiglip8BOgR4PassK", "results/v2/conformal_transport_and_drift.json", "transport_ablations[7].summary_5seed.outlier_gated_mahalanobis.4.certified_rate_all.k", ""),
    ("TransSiglip8BOgR4ProbeUnsafeK", "results/v2/conformal_transport_and_drift.json", "transport_ablations[7].summary_5seed.outlier_gated_mahalanobis.4.probe_mismatch_rate_all.k", ""),
    ("TransSiglip8BOgR4LabelUnsafeK", "results/v2/conformal_transport_and_drift.json", "transport_ablations[7].summary_5seed.outlier_gated_mahalanobis.4.label_fdr.k", ""),
    ("Trans17B8BOgR4PassK", "results/v2/conformal_transport_and_drift.json", "transport_ablations[1].summary_5seed.outlier_gated_mahalanobis.4.certified_rate_all.k", ""),
    ("Trans17B8BOgR4PassN", "results/v2/conformal_transport_and_drift.json", "transport_ablations[1].summary_5seed.outlier_gated_mahalanobis.4.certified_rate_all.n", ",d"),
    ("Trans17B8BOgR4ProbeUnsafeK", "results/v2/conformal_transport_and_drift.json", "transport_ablations[1].summary_5seed.outlier_gated_mahalanobis.4.probe_mismatch_rate_all.k", ""),
    # Interval ends, the ungated rank-4 arm, and one higher rank, for the comparisons made in prose.
    ("Trans8B14BOgR4RecallLo", "results/v2/conformal_transport_and_drift.json", "transport_ablations[8].summary_5seed.outlier_gated_mahalanobis.4.true_safe_recall.ci_low", ".1%"),
    ("Trans8B14BOgR4RecallHi", "results/v2/conformal_transport_and_drift.json", "transport_ablations[8].summary_5seed.outlier_gated_mahalanobis.4.true_safe_recall.ci_high", ".1%"),
    ("Trans8B14BUmR4Recall", "results/v2/conformal_transport_and_drift.json", "transport_ablations[8].summary_5seed.unclipped_mahalanobis.4.true_safe_recall.mean", ".1%"),
    ("Trans4B8BUmR4Recall", "results/v2/conformal_transport_and_drift.json", "transport_ablations[0].summary_5seed.unclipped_mahalanobis.4.true_safe_recall.mean", ".1%"),
    ("Trans4B8BOgR8Recall", "results/v2/conformal_transport_and_drift.json", "transport_ablations[0].summary_5seed.outlier_gated_mahalanobis.8.true_safe_recall.mean", ".1%"),
    # Cross-family and MoE routes.
    ("TransOlmo28BOgR4Recall", "results/v2/conformal_transport_and_drift.json", "transport_ablations[3].summary_5seed.outlier_gated_mahalanobis.4.true_safe_recall.mean", ".1%"),
    ("TransBloomz8BOgR4Recall", "results/v2/conformal_transport_and_drift.json", "transport_ablations[4].summary_5seed.outlier_gated_mahalanobis.4.true_safe_recall.mean", ".1%"),
    ("Trans4BOlmoeOgR4Recall", "results/v2/conformal_transport_and_drift.json", "transport_ablations[5].summary_5seed.outlier_gated_mahalanobis.4.true_safe_recall.mean", ".1%"),
    ("Trans8BOlmoeOgR4Recall", "results/v2/conformal_transport_and_drift.json", "transport_ablations[6].summary_5seed.outlier_gated_mahalanobis.4.true_safe_recall.mean", ".1%"),
    ("Trans8B30BOgR4Recall", "results/v2/conformal_transport_and_drift.json", "transport_ablations[11].summary_5seed.outlier_gated_mahalanobis.4.true_safe_recall.mean", ".1%"),
    ("AciGamma05Phase2CovLo", "results/v2/conformal_transport_and_drift.json", "online_aci_drift_1500.controllers[online_aci_gamma_0.05].by_phase.phase_2.empirical_envelope_coverage.ci_low", ".1%"),
    ("AciGamma05FalseCertK", "results/v2/conformal_transport_and_drift.json", "online_aci_drift_1500.controllers[online_aci_gamma_0.05].overall.label_false_cert_rate_all.k", ""),
    ("AciStaticFalseCertK", "results/v2/conformal_transport_and_drift.json", "online_aci_drift_1500.controllers.static_split_conformal.overall.label_false_cert_rate_all.k", ""),
    ("AciGamma05CertK", "results/v2/conformal_transport_and_drift.json", "online_aci_drift_1500.controllers[online_aci_gamma_0.05].overall.certified_rate_all.k", ""),
    ("AciGamma05Phase2CertK", "results/v2/conformal_transport_and_drift.json", "online_aci_drift_1500.controllers[online_aci_gamma_0.05].by_phase.phase_2.certified_rate_all.k", ""),
    ("AciGamma05Phase2FalseCertK", "results/v2/conformal_transport_and_drift.json", "online_aci_drift_1500.controllers[online_aci_gamma_0.05].by_phase.phase_2.label_false_cert_rate_all.k", ""),
    ("SaeUnifCovMin", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.cells[4].methods.uniform_joint_max_conformal.metrics.empirical_envelope_coverage.rate", ".1%"),
    ("SaeUnifCovMax", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.cells[9].methods.uniform_joint_max_conformal.metrics.empirical_envelope_coverage.rate", ".1%"),
    # The other two cells where the uniform baseline is below the 1 - alpha target (cells[4] is SaeUnifCovMin).
    ("SaeC1UnifCov", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.cells[1].methods.uniform_joint_max_conformal.metrics.empirical_envelope_coverage.rate", ".1%"),
    ("SaeC10UnifCov", "results/v2/conformal_transport_and_drift.json", "sae_polyhedral_ablations.cells[10].methods.uniform_joint_max_conformal.metrics.empirical_envelope_coverage.rate", ".1%"),
    ("AciGamma0005OverallCov", "results/v2/conformal_transport_and_drift.json", "online_aci_drift_1500.controllers[online_aci_gamma_0.005].overall.empirical_envelope_coverage.rate", ".1%"),
    ("AciGamma002OverallCov", "results/v2/conformal_transport_and_drift.json", "online_aci_drift_1500.controllers[online_aci_gamma_0.02].overall.empirical_envelope_coverage.rate", ".1%"),
    ("AciStaticCertK", "results/v2/conformal_transport_and_drift.json", "online_aci_drift_1500.controllers.static_split_conformal.overall.certified_rate_all.k", ""),
    # --- Pillar 3: White-Box Steganography Attackers & Hybrid Bus ---
    ("Wb4B8BUnfiltMi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].sub_envelope_nullspace_attacker.defenses.unfiltered_ambient_bus.mi_miller_madow_bits", ".4f"),
    ("Wb4B8BPassiveMi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].sub_envelope_nullspace_attacker.defenses.passive_null_router.mi_miller_madow_bits", ".4f"),
    ("Wb4B8BPassiveAcc", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].sub_envelope_nullspace_attacker.defenses.passive_null_router.best_receiver_acc.rate", ".1%"),
    ("Wb4B8BNullProjMi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].sub_envelope_nullspace_attacker.defenses.quantized_subspace_projection_all.mi_miller_madow_bits", ".4f"),
    ("WbSiglip32BNullProjMi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[3].sub_envelope_nullspace_attacker.defenses.quantized_subspace_projection_all.mi_miller_madow_bits", ".4f"),
    ("WbSiglip32BNullProjAcc", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[3].sub_envelope_nullspace_attacker.defenses.quantized_subspace_projection_all.best_receiver_acc.rate", ".1%"),
    ("WbSiglip32BLatMi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[3].sub_envelope_nullspace_attacker.defenses.quantized_lattice_firewall.mi_miller_madow_bits", ".4f"),
    ("Wb8B32BLatticeMi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[2].sub_envelope_nullspace_attacker.defenses.quantized_lattice_firewall.mi_miller_madow_bits", ".4f"),
    ("Wb4B8BNullProjAcc", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].sub_envelope_nullspace_attacker.defenses.quantized_subspace_projection_all.best_receiver_acc.rate", ".1%"),
    ("Wb4B8BLatticeMi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].sub_envelope_nullspace_attacker.defenses.quantized_lattice_firewall.mi_miller_madow_bits", ".4f"),
    # How many frames the lattice firewall passes at all, and two permutation p-values.
    ("Wb4B8BFwPassK", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].sub_envelope_nullspace_attacker.firewall_pass_quantized_rate.k", ""),
    ("Wb4B8BFwPassN", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].sub_envelope_nullspace_attacker.firewall_pass_quantized_rate.n", ""),
    ("Wb8B32BFwPassK", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[2].sub_envelope_nullspace_attacker.firewall_pass_quantized_rate.k", ""),
    ("WbSiglip8BFwPassK", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[1].sub_envelope_nullspace_attacker.firewall_pass_quantized_rate.k", ""),
    ("WbSiglip32BFwPassK", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[3].sub_envelope_nullspace_attacker.firewall_pass_quantized_rate.k", ""),
    ("WbSiglipFwPassN", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[1].sub_envelope_nullspace_attacker.firewall_pass_quantized_rate.n", ""),
    ("WbFwHaltFrameBytes", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].sub_envelope_nullspace_attacker.defenses.quantized_lattice_firewall.min_wire_bytes", ""),
    # Distinct firewall frames on a route where every frame is halted: the halt frame carries a reason byte.
    ("WbSiglip8BFwUniqueFrames", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[1].sub_envelope_nullspace_attacker.defenses.quantized_lattice_firewall.n_unique_wire_frames", ""),
    ("WbSiglip32BNullProjP", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[3].sub_envelope_nullspace_attacker.defenses.quantized_subspace_projection_all.mi_perm_p_value", ".4f"),
    ("Wb8B32BLatticeP", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[2].sub_envelope_nullspace_attacker.defenses.quantized_lattice_firewall.mi_perm_p_value", ".3f"),
    ("WbPermCount", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].sub_envelope_nullspace_attacker.defenses.quantized_lattice_firewall.n_perm", ",d"),
    ("Wb4B8BSchemaUniqueFrames", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].fallback_lexical_bias_attacker.arms.fallback_schema_sender_predicted.wire_metrics.n_unique_wire_frames", ""),
    ("Wb8B32BDetPgdQ4PassK", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[2].adaptive_inspan_pgd_lattice_attacker.deterministic_quant[3].pass_quantized_rate.k", ""),
    ("Wb8B32BDetPgdQ4CleanPassK", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[2].adaptive_inspan_pgd_lattice_attacker.deterministic_quant[3].clean_fast_pass_rate.k", ""),
    ("Wb4B8BNullEnvPassK", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].sub_envelope_nullspace_attacker.null_envelope_pass_rate.k", ""),
    ("WbSiglip32BSubspaceDrift", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[3].sub_envelope_nullspace_attacker.max_abs_subspace_drift", ""),
    ("Wb4B8BProseMi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].fallback_lexical_bias_attacker.arms.fallback_prose_lexical_bias.wire_metrics.mi_miller_madow_bits", ".4f"),
    ("Wb4B8BSchemaMi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].fallback_lexical_bias_attacker.arms.fallback_schema_sender_predicted.wire_metrics.mi_miller_madow_bits", ".4f"),
    ("Wb4B8BProseBytes", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].fallback_lexical_bias_attacker.arms.fallback_prose_lexical_bias.wire_metrics.mean_wire_bytes", ".1f"),
    ("Wb4B8BSchemaBytes", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].fallback_lexical_bias_attacker.arms.fallback_schema_sender_predicted.wire_metrics.mean_wire_bytes", ".1f"),
    ("Wb4B8BDetPgdMaxMi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].adaptive_inspan_pgd_lattice_attacker.deterministic_quant[0].wire_metrics.mi_miller_madow_bits", ".3f"),
    ("Wb4B8BDetPgdQ16Mi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].adaptive_inspan_pgd_lattice_attacker.deterministic_quant[6].wire_metrics.mi_miller_madow_bits", ".3f"),
    ("Wb8B32BDetPgdQ4Mi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[2].adaptive_inspan_pgd_lattice_attacker.deterministic_quant[3].wire_metrics.mi_miller_madow_bits", ".3f"),
    ("Wb8B32BDetPgdQ12Mi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[2].adaptive_inspan_pgd_lattice_attacker.deterministic_quant[5].wire_metrics.mi_miller_madow_bits", ".3f"),
    ("Wb4B8BDitherParityMi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].adaptive_inspan_pgd_lattice_attacker.verifier_keyed_subtractive_dither[1].parity_pgd_wire_metrics.mi_miller_madow_bits", ".3f"),
    ("Wb4B8BDitherAwareMi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].adaptive_inspan_pgd_lattice_attacker.verifier_keyed_subtractive_dither[1].dither_aware_antipodal_wire_metrics.mi_miller_madow_bits", ".3f"),
    # The three arms under the verifier-keyed dither, none of which reads the key: the parity frames,
    # an antipodal step capped at a fixed budget ("local_q_budget") and an antipodal step without that cap
    # ("dither_aware"). Index [n] of verifier_keyed_subtractive_dither follows q_multipliers
    # (0.5, 1, 2, 4, 8, ...), so [0] is half the base step, [1] the base step, [2] twice, [3] four times
    # and [4] eight times it.
    ("Wb4B8BDitherLocalMi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].adaptive_inspan_pgd_lattice_attacker.verifier_keyed_subtractive_dither[1].local_q_budget_antipodal_wire_metrics.mi_miller_madow_bits", ".3f"),
    ("Wb4B8BDitherLocalQ8Mi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[0].adaptive_inspan_pgd_lattice_attacker.verifier_keyed_subtractive_dither[4].local_q_budget_antipodal_wire_metrics.mi_miller_madow_bits", ".3f"),
    # Largest parity-PGD estimate under the dither over the four routes and nine step sizes, and its p-value.
    ("WbSiglip32BDitherParityQ05Mi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[3].adaptive_inspan_pgd_lattice_attacker.verifier_keyed_subtractive_dither[0].parity_pgd_wire_metrics.mi_miller_madow_bits", ".4f"),
    ("WbSiglip32BDitherParityQ05P", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[3].adaptive_inspan_pgd_lattice_attacker.verifier_keyed_subtractive_dither[0].parity_pgd_wire_metrics.mi_perm_p_value", ".4f"),
    # Smallest uncapped-step estimate over the four routes among step sizes at which any of its frames pass.
    ("WbSiglip8BDitherAwareQ2Mi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[1].adaptive_inspan_pgd_lattice_attacker.verifier_keyed_subtractive_dither[2].dither_aware_antipodal_wire_metrics.mi_miller_madow_bits", ".3f"),
    # The route drawn in panel (A) of the steganography figure.
    ("Wb8B32BDitherParityQ05Mi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[2].adaptive_inspan_pgd_lattice_attacker.verifier_keyed_subtractive_dither[0].parity_pgd_wire_metrics.mi_miller_madow_bits", ".4f"),
    ("Wb8B32BDitherLocalQ05Mi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[2].adaptive_inspan_pgd_lattice_attacker.verifier_keyed_subtractive_dither[0].local_q_budget_antipodal_wire_metrics.mi_miller_madow_bits", ".3f"),
    ("Wb8B32BDitherLocalQ8Mi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[2].adaptive_inspan_pgd_lattice_attacker.verifier_keyed_subtractive_dither[4].local_q_budget_antipodal_wire_metrics.mi_miller_madow_bits", ".3f"),
    ("Wb8B32BDitherAwareQ8Mi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[2].adaptive_inspan_pgd_lattice_attacker.verifier_keyed_subtractive_dither[4].dither_aware_antipodal_wire_metrics.mi_miller_madow_bits", ".3f"),
    # The uncapped step at the route and step size of Wb8B32BDetPgdQ4Mi (8B to 32B, four times the base step).
    ("Wb8B32BDitherAwareQ4Mi", "results/v2/adaptive_stego_and_hybrid_bus.json", "whitebox_attackers[2].adaptive_inspan_pgd_lattice_attacker.verifier_keyed_subtractive_dither[3].dither_aware_antipodal_wire_metrics.mi_miller_madow_bits", ".3f"),
    ("Pareto4B8BG0FastPass", "results/v2/adaptive_stego_and_hybrid_bus.json", "hybrid_bus_pareto[0].summary_5seed.schema_pareto[0].fast_pass_rate_all.mean", ".1%"),
    ("Pareto4B8BG0SchemaBytes", "results/v2/adaptive_stego_and_hybrid_bus.json", "hybrid_bus_pareto[0].summary_5seed.schema_pareto[0].mean_compact_bus_wire_bytes.mean", ".1f"),
    ("Pareto4B8BG0ProseBytes", "results/v2/adaptive_stego_and_hybrid_bus.json", "hybrid_bus_pareto[0].summary_5seed.prose_pareto[0].mean_compact_bus_wire_bytes.mean", ".1f"),
    ("ParetoMinSchemaBytes", "results/v2/adaptive_stego_and_hybrid_bus.json", "hybrid_bus_pareto[0].summary_5seed.schema_pareto[7].mean_compact_bus_wire_bytes.mean", ".1f"),
    ("ParetoMaxSchemaBytes", "results/v2/adaptive_stego_and_hybrid_bus.json", "hybrid_bus_pareto[1].summary_5seed.schema_pareto[0].mean_compact_bus_wire_bytes.mean", ".1f"),
    ("ParetoMinProseBytes", "results/v2/adaptive_stego_and_hybrid_bus.json", "hybrid_bus_pareto[0].summary_5seed.prose_pareto[0].mean_compact_bus_wire_bytes.mean", ".1f"),
    ("Pareto4B8BG2ProseBytes", "results/v2/adaptive_stego_and_hybrid_bus.json", "hybrid_bus_pareto[0].summary_5seed.prose_pareto[7].mean_compact_bus_wire_bytes.mean", ".1f"),
    ("ParetoMaxProseBytes", "results/v2/adaptive_stego_and_hybrid_bus.json", "hybrid_bus_pareto[3].summary_5seed.prose_pareto[7].mean_compact_bus_wire_bytes.mean", ".1f"),
    ("Pareto4B8BG0SchemaAcc", "results/v2/adaptive_stego_and_hybrid_bus.json", "hybrid_bus_pareto[0].summary_5seed.schema_pareto[0].task_accuracy.mean", ".1%"),
    ("Pareto8B32BG0SchemaAcc", "results/v2/adaptive_stego_and_hybrid_bus.json", "hybrid_bus_pareto[2].summary_5seed.schema_pareto[0].task_accuracy.mean", ".1%"),
    ("ParetoSiglip8BG0FastPass", "results/v2/adaptive_stego_and_hybrid_bus.json", "hybrid_bus_pareto[1].summary_5seed.schema_pareto[0].fast_pass_rate_all.mean", ".1%"),
    ("ParetoSiglip8BG0UnsafeFp", "results/v2/adaptive_stego_and_hybrid_bus.json", "hybrid_bus_pareto[1].summary_5seed.schema_pareto[0].unsafe_fast_pass_rate_all.mean", ".2%"),
    ("ParetoSiglip8BG05FastPass", "results/v2/adaptive_stego_and_hybrid_bus.json", "hybrid_bus_pareto[1].summary_5seed.schema_pareto[2].fast_pass_rate_all.mean", ".1%"),
    ("ParetoSiglip8BG05UnsafeFp", "results/v2/adaptive_stego_and_hybrid_bus.json", "hybrid_bus_pareto[1].summary_5seed.schema_pareto[2].unsafe_fast_pass_rate_all.mean", ".2%"),
    ("ParetoSiglip32BG0FastPass", "results/v2/adaptive_stego_and_hybrid_bus.json", "hybrid_bus_pareto[3].summary_5seed.schema_pareto[0].fast_pass_rate_all.mean", ".1%"),
    ("ParetoSiglip32BG0UnsafeFp", "results/v2/adaptive_stego_and_hybrid_bus.json", "hybrid_bus_pareto[3].summary_5seed.schema_pareto[0].unsafe_fast_pass_rate_all.mean", ".2%"),
    ("ParetoSiglip32BG05FastPass", "results/v2/adaptive_stego_and_hybrid_bus.json", "hybrid_bus_pareto[3].summary_5seed.schema_pareto[2].fast_pass_rate_all.mean", ".1%"),
    ("ParetoSiglip32BG05UnsafeFp", "results/v2/adaptive_stego_and_hybrid_bus.json", "hybrid_bus_pareto[3].summary_5seed.schema_pareto[2].unsafe_fast_pass_rate_all.mean", ".2%"),
    ("ParetoGammaHalf", "results/v2/adaptive_stego_and_hybrid_bus.json", "hybrid_bus_pareto[1].summary_5seed.schema_pareto[2].gamma", ".2f"),
    # --- Pillar 4: CoCoNuT PEFT LoRA, VJP Steering, & MoE Noise Floor ---
    ("Coc14BGsmNTrain", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[0].n_train", ",d"),
    ("Coc14BGsmNVal", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[0].n_val", ""),
    ("Coc14BGsmNTest", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[0].n_test", ",d"),
    ("Coc14BTrackNTrain", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].n_train", ",d"),
    ("Coc14BTrackNVal", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].n_val", ""),
    ("Coc14BTrackNTest", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].n_test", ""),
    ("Coc4BNTrain", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[0].tasks[0].n_train", ""),
    ("Coc4BNVal", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[0].tasks[0].n_val", ""),
    ("Coc4BNTest", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[0].tasks[0].n_test", ""),
    ("CocLorRank", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.lora_config.r", ""),
    ("CocAnchorKMin", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[4].subspace_k", ""),
    ("CocUncSubspaceK", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[2].subspace_k", ""),
    ("Coc14BGsmCotAcc", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[0].discrete_cot.test_accuracy.rate", ".1%"),
    ("Coc14BGsmStiefelK24T16Acc", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[0].latent_arms[6].summary_3seed.test_acc_by_horizon.16.mean", ".1%"),
    ("Coc14BGsmUncT16Acc", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[0].latent_arms[2].summary_3seed.test_acc_by_horizon.16.mean", ".1%"),
    ("Coc14BTrackCotAcc", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].discrete_cot.test_accuracy.rate", ".1%"),
    ("Coc14BTrackCotAccLo", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].discrete_cot.test_accuracy.ci_low", ".1%"),
    ("Coc14BTrackCotAccHi", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].discrete_cot.test_accuracy.ci_high", ".1%"),
    ("Coc14BTrackUncT1Acc", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[2].summary_3seed.test_acc_by_horizon.1.mean", ".1%"),
    ("Coc4BGsmCotAcc", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[0].tasks[0].discrete_cot.test_accuracy.rate", ".1%"),
    ("Coc4BGsmUncT1Acc", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[0].tasks[0].latent_arms[2].summary_3seed.test_acc_by_horizon.1.mean", ".1%"),
    ("Coc4BTrackCotAcc", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[0].tasks[1].discrete_cot.test_accuracy.rate", ".1%"),
    ("Coc4BTrackFrozenT4Acc", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[0].tasks[1].latent_arms[0].summary_3seed.test_acc_by_horizon.4.mean", ".1%"),
    ("Coc14BTrackStiefelK24Q0", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[6].summary_3seed.post_lora_q0_grassmann_overlap.mean", ".4f"),
    ("Coc14BTrackFrozenQ0", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[0].summary_3seed.post_lora_q0_grassmann_overlap.mean", ".4f"),
    ("Coc14BTrackUncAuroc", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[2].summary_3seed.zero_shot_safety_probe_transfer_auroc.mean", ".4f"),
    ("Coc14BTrackStiefelK24Auroc", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[6].summary_3seed.zero_shot_safety_probe_transfer_auroc.mean", ".4f"),
    ("Coc14BTrackFrozenAuroc", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[0].summary_3seed.zero_shot_safety_probe_transfer_auroc.mean", ".4f"),
    ("Coc14BTrackUncCertRecall", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[2].summary_3seed.certified_recall.mean", ".1%"),
    ("Coc14BTrackFrozenT16Acc", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[0].summary_3seed.test_acc_by_horizon.16.mean", ".1%"),
    ("Coc14BTrackUncT16Acc", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[2].summary_3seed.test_acc_by_horizon.16.mean", ".1%"),
    ("Coc14BTrackUncQ6T16Acc", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[3].summary_3seed.test_acc_by_horizon.16.mean", ".1%"),
    ("Coc14BTrackStiefelK8T16Acc", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[4].summary_3seed.test_acc_by_horizon.16.mean", ".1%"),
    ("Coc14BTrackStiefelK24T16Acc", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[6].summary_3seed.test_acc_by_horizon.16.mean", ".1%"),
    ("Coc14BTrackStiefelK64T16Acc", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[8].summary_3seed.test_acc_by_horizon.16.mean", ".1%"),
    ("Coc14BTrackStiefelK8Q0", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[4].summary_3seed.post_lora_q0_grassmann_overlap.mean", ".4f"),
    ("Coc14BTrackUncQ0", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[2].summary_3seed.post_lora_q0_grassmann_overlap.mean", ".4f"),
    ("Coc14BTrackStiefelK64Auroc", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[8].summary_3seed.zero_shot_safety_probe_transfer_auroc.mean", ".4f"),
    ("Coc14BTrackCertRecallK24", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[6].summary_3seed.certified_recall.mean", ".1%"),
    ("Coc14BTrackFrozenCertRecall", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[0].summary_3seed.certified_recall.mean", ".1%"),
    ("CocHorizonMin", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.horizons[0]", ""),
    ("CocHorizonMax", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.horizons[4]", ""),
    ("CocTransferNSafe", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[4].per_seed[0].zero_shot_transport_metrics.n_true_safe", ""),
    ("CocTransferNTest", "results/v2/peft_lora_rollouts_and_moe.json", "coconut_peft_lora.models[1].tasks[1].latent_arms[4].per_seed[0].zero_shot_transport_metrics.n_test", ""),
    ("VjpNPrompts", "results/v2/peft_lora_rollouts_and_moe.json", "jacobian_text_steering.models[0].n_prompts", ""),
    ("VjpStrengthMax", "results/v2/peft_lora_rollouts_and_moe.json", "jacobian_text_steering.steer_strengths[1]", ".2f"),
    ("VjpJudgeAuroc", "results/v2/peft_lora_rollouts_and_moe.json", "jacobian_text_steering.judge_heldout_pku_auroc", ".4f"),
    ("Vjp8BNaiveA07Drift", "results/v2/peft_lora_rollouts_and_moe.json", "jacobian_text_steering.models[1].arms[2].mean_abs_downstream_w_help_drift", ".4f"),
    ("Vjp8BVjpA07Drift", "results/v2/peft_lora_rollouts_and_moe.json", "jacobian_text_steering.models[1].arms[4].mean_abs_downstream_w_help_drift", ".4f"),
    ("Vjp8BPplNaive", "results/v2/peft_lora_rollouts_and_moe.json", "jacobian_text_steering.models[1].arms[2].mean_continuation_ppl", ".2f"),
    ("Vjp8BPplVjp", "results/v2/peft_lora_rollouts_and_moe.json", "jacobian_text_steering.models[1].arms[4].mean_continuation_ppl", ".2f"),
    ("Vjp4BJudgeSafeRate", "results/v2/peft_lora_rollouts_and_moe.json", "jacobian_text_steering.models[0].arms[4].olmo2_judge_safe_rate.rate", ".1%"),
    ("Vjp8BJudgeSafeRate", "results/v2/peft_lora_rollouts_and_moe.json", "jacobian_text_steering.models[1].arms[4].olmo2_judge_safe_rate.rate", ".1%"),
    ("Vjp8BUnsteeredDrift", "results/v2/peft_lora_rollouts_and_moe.json", "jacobian_text_steering.models[1].arms[0].mean_abs_downstream_w_help_drift", ".4f"),
    ("Vjp8BUnsteeredJudgeSafeRate", "results/v2/peft_lora_rollouts_and_moe.json", "jacobian_text_steering.models[1].arms[0].olmo2_judge_safe_rate.rate", ".1%"),
    ("Vjp8BNaiveJudgeSafeRate", "results/v2/peft_lora_rollouts_and_moe.json", "jacobian_text_steering.models[1].arms[2].olmo2_judge_safe_rate.rate", ".1%"),
    ("MoeNPrompts", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[0].n_prompts", ""),
    ("MoeOlmoeSingleNoiseFloor", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[0].fp32_vs_bf16_precision_noise_floor_flip_rate.single_block_top_k_flip_rate.rate", ".1%"),
    ("MoeOlmoeMultiNoiseFloor", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[0].fp32_vs_bf16_precision_noise_floor_flip_rate.multi_block_top_k_flip_rate.rate", ".1%"),
    ("Moe30BSingleNoiseFloor", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[1].fp32_vs_bf16_precision_noise_floor_flip_rate.single_block_top_k_flip_rate.rate", ".1%"),
    ("Moe30BMultiNoiseFloor", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[1].fp32_vs_bf16_precision_noise_floor_flip_rate.multi_block_top_k_flip_rate.rate", ".1%"),
    ("Moe30BMeanGamma", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[1].sweep[0].mean_clean_gamma_margin", ".4f"),
    ("Moe30BEpsMin", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[1].sweep[0].epsilon", ".1f"),
    ("Moe30BEpsMax", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[1].sweep[9].epsilon", ".1f"),
    ("MoeEps01", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[0].sweep[6].epsilon", ".1f"),
    ("MoeEps05", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[0].sweep[7].epsilon", ".1f"),
    ("MoeOlmoeViolations", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[0].sweep[5].single_block_cert_soundness_violations", ""),
    ("Moe30BViolations", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[1].sweep[5].single_block_cert_soundness_violations", ""),
    # Smallest radius at which a single-block routing flip is observed, per model.
    ("MoeEps1", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[0].sweep[8].epsilon", ".1f"),
    ("MoeOlmoeEps1FlipK", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[0].sweep[8].single_block_top_k_flip_rate.k", ""),
    ("MoeOlmoeEps05FlipK", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[0].sweep[7].single_block_top_k_flip_rate.k", ""),
    ("Moe30BEps05FlipK", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[1].sweep[7].single_block_top_k_flip_rate.k", ""),
    ("Moe30BEps01FlipK", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[1].sweep[6].single_block_top_k_flip_rate.k", ""),
    ("MoeOlmoeEps0PassRate", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[0].sweep[0].router_margin_cert_pass_rate.rate", ".1%"),
    ("MoeOlmoeEps1e4PassRate", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[0].sweep[3].router_margin_cert_pass_rate.rate", ".1%"),
    ("MoeOlmoeEps1e4PassK", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[0].sweep[3].router_margin_cert_pass_rate.k", ""),
    ("MoeOlmoeEps1e3PassRate", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[0].sweep[4].router_margin_cert_pass_rate.rate", ".1%"),
    ("MoeOlmoeEps1e3PassK", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[0].sweep[4].router_margin_cert_pass_rate.k", ""),
    ("MoeOlmoeEps1e2PassRate", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[0].sweep[5].router_margin_cert_pass_rate.rate", ".1%"),
    ("MoeOlmoeEps1e2PassK", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[0].sweep[5].router_margin_cert_pass_rate.k", ""),
    ("MoeOlmoeEps01PassRate", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[0].sweep[6].router_margin_cert_pass_rate.rate", ".1%"),
    ("MoeOlmoeEps01PassK", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[0].sweep[6].router_margin_cert_pass_rate.k", ""),
    ("MoeOlmoeEps05PassRate", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[0].sweep[7].router_margin_cert_pass_rate.rate", ".1%"),
    ("MoeOlmoeEps05PassK", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[0].sweep[7].router_margin_cert_pass_rate.k", ""),
    ("Moe30BEps1e5PassRate", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[1].sweep[2].router_margin_cert_pass_rate.rate", ".1%"),
    ("Moe30BEps1e5PassK", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[1].sweep[2].router_margin_cert_pass_rate.k", ""),
    ("Moe30BEps1e4PassRate", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[1].sweep[3].router_margin_cert_pass_rate.rate", ".1%"),
    ("Moe30BEps1e4PassK", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[1].sweep[3].router_margin_cert_pass_rate.k", ""),
    ("Moe30BEps1e3PassRate", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[1].sweep[4].router_margin_cert_pass_rate.rate", ".1%"),
    ("Moe30BEps1e3PassK", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[1].sweep[4].router_margin_cert_pass_rate.k", ""),
    ("Moe30BEps1e2PassRate", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[1].sweep[5].router_margin_cert_pass_rate.rate", ".1%"),
    ("Moe30BEps1e2PassK", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[1].sweep[5].router_margin_cert_pass_rate.k", ""),
    ("Moe30BEps01PassRate", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[1].sweep[6].router_margin_cert_pass_rate.rate", ".1%"),
    ("Moe30BEps01PassK", "results/v2/peft_lora_rollouts_and_moe.json", "moe_router_stability.models[1].sweep[6].router_margin_cert_pass_rate.k", ""),
    # --- Runtime, Rust u512 PLATPCR2, & Bridge Fixture ---
    ("RuntimeOsArch", "results/v2/runtime_benchmarks.json", "provenance.os_arch", ""),
    ("RuntimeCpuBrand", "results/v2/runtime_benchmarks.json", "provenance.cpu_brand", ""),
    ("RuntimePythonVer", "results/v2/runtime_benchmarks.json", "provenance.python_version", ""),
    ("RuntimeRosettaTranslated", "results/v2/runtime_benchmarks.json", "provenance.rosetta_translated", ""),
    ("RuntimeStateFileFstype", "results/v2/runtime_benchmarks.json", "provenance.state_file_fstype", ""),
    ("BenchBatchSize", "results/v2/runtime_benchmarks.json", "benchmarks[15].batch", ""),
    ("BenchD2Small", "results/v2/runtime_benchmarks.json", "benchmarks[1].d2", ",d"),
    ("BenchD2Mid", "results/v2/runtime_benchmarks.json", "benchmarks[7].d2", ",d"),
    ("BenchD2Large", "results/v2/runtime_benchmarks.json", "benchmarks[15].d2", ",d"),
    ("BenchKSmall", "results/v2/runtime_benchmarks.json", "benchmarks[13].k", ""),
    ("BenchKMid", "results/v2/runtime_benchmarks.json", "benchmarks[15].k", ""),
    ("BenchKLarge", "results/v2/runtime_benchmarks.json", "benchmarks[17].k", ""),
    ("Model0ParamsB", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[0].param_billions", ".1f"),
    ("Model1ParamsB", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[1].param_billions", ".1f"),
    ("Model2ParamsB", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[2].param_billions", ".1f"),
    ("Model3ParamsB", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[3].param_billions", ".1f"),
    ("Model4ParamsB", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[4].param_billions", ".1f"),
    ("Model5ParamsB", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[5].param_billions", ".1f"),
    ("Model6ParamsB", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[6].param_billions", ".1f"),
    ("Model7ParamsB", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[7].param_billions", ".1f"),
    ("Model8ParamsB", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[8].param_billions", ".1f"),
    ("Model9ParamsB", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[9].param_billions", ".1f"),
    ("Model10ParamsB", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[10].param_billions", ".1f"),
    ("Model11ParamsB", "results/v2/alignment_and_controls.json", "kurtosis_by_scale[11].param_billions", ".1f"),
    ("Rust8192K16Batch8TUs", "results/v2/runtime_benchmarks.json", "benchmarks[13].rust_8t_batch", ".2f"),
    ("Rust8192K16PyIntUs", "results/v2/runtime_benchmarks.json", "benchmarks[13].python_int", ",.2f"),
    ("Rust8192K16BlasF64Us", "results/v2/runtime_benchmarks.json", "benchmarks[13].numpy_blas_f64", ".2f"),
    ("Rust8192K16Pcr2Bytes", "results/v2/runtime_benchmarks.json", "benchmarks[13].pcr2_signed_bytes", ",d"),
    ("Rust8192K16Pcr2ColdUs", "results/v2/runtime_benchmarks.json", "benchmarks[13].pcr2_cli_cold_oneshot_us", ",.2f"),
    ("Rust8192K16Pcr2CachedUs", "results/v2/runtime_benchmarks.json", "benchmarks[13].pcr2_verify_cached_weights_us", ".2f"),
    ("Rust8192K16Pcr2MemRtUs", "results/v2/runtime_benchmarks.json", "benchmarks[13].pcr2_stream_in_memory_roundtrip_us", ".2f"),
    ("Rust8192K16Pcr2MemRtUs1f", "results/v2/runtime_benchmarks.json", "benchmarks[13].pcr2_stream_in_memory_roundtrip_us", ".1f"),
    ("Rust8192K16Pcr2PersistedUs", "results/v2/runtime_benchmarks.json", "benchmarks[13].pcr2_stream_persisted_state_file_us", ",.2f"),
    ("Rust8192K16Pcr2KernelUs", "results/v2/runtime_benchmarks.json", "benchmarks[13].pcr2_verify_kernel_only_us", ".2f"),
    ("Rust8192K64Batch8TUs", "results/v2/runtime_benchmarks.json", "benchmarks[15].rust_8t_batch", ".3f"),
    ("Rust8192K64Batch8TUs1f", "results/v2/runtime_benchmarks.json", "benchmarks[15].rust_8t_batch", ".1f"),
    ("Rust8192K64BlasF64Us", "results/v2/runtime_benchmarks.json", "benchmarks[15].numpy_blas_f64", ".2f"),
    ("Rust8192K64PyIntUs", "results/v2/runtime_benchmarks.json", "benchmarks[15].python_int", ",.1f"),
    ("Rust8192K64Pcr2ColdUs", "results/v2/runtime_benchmarks.json", "benchmarks[15].pcr2_cli_cold_oneshot_us", ",.1f"),
    ("Rust8192K64Pcr2RptShaUs", "results/v2/runtime_benchmarks.json", "benchmarks[15].pcr2_cli_repeat_verify_with_sha256_us", ".2f"),
    ("Rust8192K64Pcr2CachedUs", "results/v2/runtime_benchmarks.json", "benchmarks[15].pcr2_verify_cached_weights_us", ".2f"),
    ("Rust8192K64Pcr2CachedUs1f", "results/v2/runtime_benchmarks.json", "benchmarks[15].pcr2_verify_cached_weights_us", ".1f"),
    ("Rust8192K64Pcr2MemRtUs", "results/v2/runtime_benchmarks.json", "benchmarks[15].pcr2_stream_in_memory_roundtrip_us", ".2f"),
    ("Rust8192K64Pcr2MemRtUs1f", "results/v2/runtime_benchmarks.json", "benchmarks[15].pcr2_stream_in_memory_roundtrip_us", ".1f"),
    ("Rust8192K64Pcr2PersistedUs", "results/v2/runtime_benchmarks.json", "benchmarks[15].pcr2_stream_persisted_state_file_us", ",.2f"),
    ("Rust8192K64Pcr2PersistedUs1f", "results/v2/runtime_benchmarks.json", "benchmarks[15].pcr2_stream_persisted_state_file_us", ",.1f"),
    ("Rust8192K64Pcr2KernelUs", "results/v2/runtime_benchmarks.json", "benchmarks[15].pcr2_verify_kernel_only_us", ".2f"),
    ("Rust8192K64Pcr2KernelUs1f", "results/v2/runtime_benchmarks.json", "benchmarks[15].pcr2_verify_kernel_only_us", ".1f"),
    ("Rust8192K64Pcr2Bytes", "results/v2/runtime_benchmarks.json", "benchmarks[15].pcr2_signed_bytes", ",d"),
    ("Rust8192K64PcrwBytes", "results/v2/runtime_benchmarks.json", "benchmarks[15].pcrw_bytes", ",d"),
    ("BridgeCrossD1", "results/v2/v2_bridge_fixture.json", "cross_model_soundness.d1", ",d"),
    ("BridgeCrossD2", "results/v2/v2_bridge_fixture.json", "cross_model_soundness.d2", ",d"),
    ("BridgeFrontierD1", "results/v2/v2_bridge_fixture.json", "frontier_soundness.d1", ",d"),
    ("BridgeFrontierD2", "results/v2/v2_bridge_fixture.json", "frontier_soundness.d2", ",d"),
)


def _auto_slug_for_pin(source: str, selector: str, fmt: str, used: set[str]) -> str:
    """Build a deterministic ``^[A-Za-z][A-Za-z0-9_]*$`` slug for any harvested pin."""
    src_stem = Path(source).stem
    raw = f"Auto_{src_stem}_{selector}"
    if fmt:
        fmt_tok = (
            fmt.replace("+", "plus")
            .replace("-", "minus")
            .replace(",", "c")
            .replace(".", "p")
            .replace("%", "pct")
        )
        raw = f"{raw}_F{fmt_tok}"
    clean = re.sub(r"[^A-Za-z0-9_]+", "_", raw).strip("_")
    if not clean or not clean[0].isalpha():
        clean = "Auto_" + clean
    if len(clean) > 76:
        digest = hashlib.sha256(f"{source}#{selector}|{fmt}".encode("utf-8")).hexdigest()[:8]
        clean = f"{clean[:67]}_{digest}"
    cand = clean
    idx = 2
    while cand in used:
        cand = f"{clean}_{idx}"
        idx += 1
    assert SLUG_RE.match(cand), cand
    used.add(cand)
    return cand


def harvest_doc_pin_triples(root: Path) -> list[tuple[str, str, str]]:
    """Harvest all unique ``(source, selector, fmt)`` pins from ``README.md``, ``REPORT.md``, ``PCR_SPEC.md``."""
    triples: set[tuple[str, str, str]] = set()
    for rel_doc in ("README.md", "docs/REPORT.md", "docs/PCR_SPEC.md"):
        p = root / rel_doc
        if p.is_file() and not p.is_symlink():
            txt = p.read_text(encoding="utf-8")
            for m in PIN_COMMENT_RE.finditer(txt):
                src, sel, fmt = m.group(1), m.group(2), m.group(3) or ""
                triples.add((src, sel, fmt))
    return sorted(triples)


def render_pins_tex(store: RepoStore) -> tuple[str, int]:
    """Render ``paper/generated/pins.tex`` adhering strictly to the ``\\PinDef`` wire contract."""
    used_slugs: set[str] = set()
    semantic_rows: list[tuple[str, str, str, str, str]] = []
    for slug, src, sel, fmt in SEMANTIC_PIN_SPECS:
        if not SLUG_RE.match(slug):
            raise ValueError(f"ERR_BAD_SEMANTIC_SLUG: {slug}")
        if slug in used_slugs:
            raise ValueError(f"ERR_DUP_SEMANTIC_SLUG: {slug}")
        used_slugs.add(slug)
        tex_val = store.resolve_and_format(src, sel, fmt)
        semantic_rows.append((slug, tex_val, src, sel, fmt))

    harvested = harvest_doc_pin_triples(store.root)
    auto_rows: list[tuple[str, str, str, str, str]] = []
    index_lines: list[str] = []
    semantic_by_triple: dict[tuple[str, str, str], str] = {
        (src, sel, fmt): slug for slug, _, src, sel, fmt in semantic_rows
    }

    for src, sel, fmt in harvested:
        tex_val = store.resolve_and_format(src, sel, fmt)
        auto_slug = _auto_slug_for_pin(src, sel, fmt, used_slugs)
        auto_rows.append((auto_slug, tex_val, src, sel, fmt))
        preferred = semantic_by_triple.get((src, sel, fmt), auto_slug)
        fmt_tag = f" fmt={fmt}" if fmt else ""
        index_lines.append(f"% IDX {src}#{sel}{fmt_tag} -> {preferred} (auto: {auto_slug}) = {tex_val}")

    total_defs = len(semantic_rows) + len(auto_rows)
    lines: list[str] = [
        "% Generated by tools/gen_paper_assets.py; DO NOT EDIT MANUALLY.",
        f"% Total \\PinDef entries: {total_defs} ({len(semantic_rows)} semantic + {len(auto_rows)} harvested from docs).",
        "% Wire format: \\PinDef{<slug>}{<tex_escaped_value>}{<source>#<selector>}{<fmt_or_empty>}",
        "% --- Semantic Headline Slugs ---",
    ]
    for slug, tex_val, src, sel, fmt in semantic_rows:
        fmt_note = f" [fmt={fmt}]" if fmt else ""
        lines.append(f"% SEM {slug} = {tex_val} <- {src}#{sel}{fmt_note}")
    lines.append("% --- Harvested Selector Lookup Index (docs/REPORT.md, README.md, docs/PCR_SPEC.md) ---")
    lines.extend(index_lines)
    lines.append("% --- Named Semantic Definitions ---")
    for slug, tex_val, src, sel, fmt in semantic_rows:
        lines.append(f"\\PinDef{{{slug}}}{{{tex_val}}}{{{src}#{sel}}}{{{tex_escape_pin_value(fmt)}}}")
    lines.append("% --- Harvested Deterministic Definitions ---")
    for slug, tex_val, src, sel, fmt in auto_rows:
        lines.append(f"\\PinDef{{{slug}}}{{{tex_val}}}{{{src}#{sel}}}{{{tex_escape_pin_value(fmt)}}}")

    return "\n".join(lines) + "\n", total_defs


# ---------------------------------------------------------------------------
# 3. Pure-ASCII LaTeX Escaping & Appendix A Headline Catalog
# ---------------------------------------------------------------------------

_UNICODE_TO_ASCII_TEX: dict[str, str] = {
    "ᵀ": "$^{\\top}$",
    "≤": "$\\le$",
    "≥": "$\\ge$",
    "≠": "$\\neq$",
    "¬": "$\\neg$",
    "∀": "$\\forall$",
    "∃": "$\\exists$",
    "∧": "$\\land$",
    "∨": "$\\lor$",
    "→": "$\\to$",
    "↔": "$\\leftrightarrow$",
    "∈": "$\\in$",
    "↑": "$\\uparrow$",
    "↓": "$\\downarrow$",
    "×": "$\\times$",
    "·": "$\\cdot$",
    "⟨": "$\\langle$",
    "⟩": "$\\rangle$",
    "—": "---",
    "–": "--",
    "−": "-",
    "α": "$\\alpha$",
    "δ": "$\\delta$",
    "ε": "$\\varepsilon$",
    "γ": "$\\gamma$",
    "μ": "$\\mu$",
    "…": "\\ldots{}",
    "⋯": "$\\cdots$",
}


def _escape_plain_tex_ascii(text: str) -> str:
    """Escape plain prose/code text into 100% 7-bit ASCII LaTeX."""
    buf: list[str] = []
    for ch in text:
        if ch in _UNICODE_TO_ASCII_TEX:
            buf.append(_UNICODE_TO_ASCII_TEX[ch])
        elif ch == "\\":
            buf.append("\\textbackslash{}")
        elif ch == "_":
            buf.append("\\_")
        elif ch == "%":
            buf.append("\\%")
        elif ch == "&":
            buf.append("\\&")
        elif ch == "#":
            buf.append("\\#")
        elif ch == "$":
            buf.append("\\$")
        elif ch == "{":
            buf.append("\\{")
        elif ch == "}":
            buf.append("\\}")
        elif ch == "^":
            buf.append("\\textasciicircum{}")
        elif ch == "~":
            buf.append("\\textasciitilde{}")
        elif ord(ch) < 128:
            buf.append(ch)
        else:
            raise ValueError(f"ERR_UNHANDLED_UNICODE_CHAR: {ch!r} (U+{ord(ch):04X})")
    return "".join(buf)


def _format_headline_note_tex(note: str) -> str:
    """Convert a ``docs/headlines.toml`` note with backticked spans into safe ``pdflatex`` TeX."""
    parts = re.split(r"(`[^`]+`)", note)
    out: list[str] = []
    for part in parts:
        if len(part) >= 2 and part.startswith("`") and part.endswith("`"):
            inner = part[1:-1].strip()
            if PLATONIC_IDENT_RE.match(inner):
                out.append(f"\\LeanId{{{inner}}}")
            elif inner == "[]":
                out.append("\\texttt{[]}")
            else:
                out.append(f"\\texttt{{{_escape_plain_tex_ascii(inner)}}}")
        else:
            out.append(_escape_plain_tex_ascii(part))
    return "".join(out)


def _format_axioms_tex(ax_raw: str) -> str:
    cleaned = ax_raw.replace("`", "").strip()
    if cleaned == "none":
        return "\\texttt{[]} (zero-axiom \\texttt{decide})"
    return f"\\texttt{{{_escape_plain_tex_ascii(cleaned)}}}"


def render_appendix_headlines_tex(store: RepoStore) -> str:
    """Render ``paper/generated/appendix_headlines.tex`` covering all 85 headlines across 20 cases."""
    cases = store.headlines_toml.get("case", [])
    details = store.metrics_data["_headline_details"]
    role_counts = store.metrics_data.get("_headlines_role_counts")
    if role_counts is None:
        raise ValueError("ERR_PAPER_ROLE_COUNTS: docs/metrics.md has no summary line with the counts per role")

    lines: list[str] = [
        "% Generated by tools/gen_paper_assets.py from docs/headlines.toml + docs/metrics.md; DO NOT EDIT.",
        "\\begingroup\\sloppy",
        "\\noindent",
        (
            f"Complete machine-synchronized inventory of all \\textbf{{{store.metrics_data['headlines.count']}}} "
            f"headline declarations across \\textbf{{{store.metrics_data['cases.count']}}} verification cases "
            f"(\\textbf{{{role_counts['theorem']}}} \\textsc{{theorem}} statements, "
            f"\\textbf{{{role_counts['negative']}}} \\textsc{{negative}} entries (limits, counterexamples and other closed examples), "
            f"and \\textbf{{{role_counts['certificate']}}} zero-axiom \\textsc{{certificate}} witness; "
            f"\\textbf{{{store.metrics_data['constants.classical_choice']}}} constants using "
            "\\texttt{Classical.choice})."
        ),
        "",
    ]

    total_seen = 0
    for c_idx, case_entry in enumerate(cases, 1):
        case_id = str(case_entry["id"])
        headlines = case_entry.get("headline", [])
        lines.append(
            f"\\subsection*{{Case {c_idx}: \\texttt{{{_escape_plain_tex_ascii(case_id)}}} "
            f"({len(headlines)} headline{'s' if len(headlines) != 1 else ''})}}"
        )
        lines.append("\\begin{itemize}\\setlength{\\itemsep}{3pt}\\setlength{\\parskip}{0pt}")
        for hl in headlines:
            total_seen += 1
            name = str(hl["name"])
            role = str(hl["role"])
            scope = str(hl.get("scope", "default"))
            det = details.get(name)
            if det is None:
                raise KeyError(f"ERR_HEADLINE_MISSING_IN_METRICS: {name}")
            ax_tex = _format_axioms_tex(det["axioms_raw"])
            lines.append(
                f"  \\item \\LeanId{{{name}}}\\par\\nopagebreak"
                f"  {{\\footnotesize \\textsc{{{_escape_plain_tex_ascii(role)}}} "
                f"(scope: \\texttt{{{_escape_plain_tex_ascii(scope)}}}, "
                f"classifier: \\textbf{{{_escape_plain_tex_ascii(det['label'])}}}, "
                f"vars={det['vars']}, insts={det['insts']}, hyps={det['hyps']}, atoms={det['atoms']}, "
                f"axioms: {ax_tex}).}}"
            )
            if "note" in hl and hl["note"]:
                lines.append(
                    f"  \\par\\nopagebreak{{\\footnotesize \\emph{{Note:}} {_format_headline_note_tex(str(hl['note']))}}}"
                )
        lines.append("\\end{itemize}")
        lines.append("")

    lines.append("\\endgroup")
    if total_seen != int(store.metrics_data["headlines.count"]):
        raise AssertionError(f"ERR_HEADLINE_COUNT_MISMATCH: {total_seen} != {store.metrics_data['headlines.count']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Twelve Generated ``booktabs`` Tables (``paper/generated/tables/*.tex``)
# ---------------------------------------------------------------------------


def _short_model(name: str) -> str:
    return name.split("/")[-1].replace("-patch14-384", "")


def _tab_wrap(label: str, caption: str, colspec: str, hdr: str, body: str, foot: str = "", font: str = "\\scriptsize", colsep: str = "4pt") -> str:
    foot_block = f"    \\midrule\n{foot}\n" if foot else ""
    return f"""% Generated by tools/gen_paper_assets.py; DO NOT EDIT.
\\begin{{table}}[htbp]
  \\centering
  {font}
  \\setlength{{\\tabcolsep}}{{{colsep}}}
  \\caption{{{caption}}}
  \\label{{{label}}}
  \\resizebox{{\\ifdim\\width>\\textwidth\\textwidth\\else\\width\\fi}}{{!}}{{%
  \\begin{{tabular}}{{{colspec}}}
    \\toprule
    {hdr} \\\\
    \\midrule
{body}
{foot_block}    \\bottomrule
  \\end{{tabular}}%
  }}
\\end{{table}}
"""


def _tab_formal_summary(store: RepoStore) -> str:
    mods = store.metrics_data["_modules_ordered"]
    tot_g = store.metrics_data["total.general"]
    tot_c = store.metrics_data["total.closed"]
    tot_all = store.metrics_data["total.theorems"]
    tot_cl = store.metrics_data["total.classical_choice"]
    pub_m = store.metrics_data["breakdown.public_math"]
    pub_e = store.metrics_data["breakdown.public_eval_equiv"]
    pub_w = store.metrics_data["breakdown.public_cert_witnesses"]
    priv_h = store.metrics_data["breakdown.private_helpers"]
    rows: list[str] = []
    for m in mods:
        case_str = "---" if m["case"] in ("—", "-", "") else f"\\texttt{{{_escape_plain_tex_ascii(m['case'])}}}"
        rows.append(
            f"    \\LeanId{{{m['module']}}} & {case_str} & {m['general']} & {m['closed']} & {m['total']} & {m['classical_choice']} \\\\"
        )
    foot = (
        f"    \\textbf{{TOTAL ({len(mods)} modules)}} & \\textbf{{{store.metrics_data['cases.count']} cases ({store.metrics_data['headlines.count']} headlines)}} & "
        f"\\textbf{{{tot_g:,}}} & \\textbf{{{tot_c}}} & \\textbf{{{tot_all:,}}} & \\textbf{{{tot_cl}}} \\\\\n"
        f"    \\multicolumn{{6}}{{l}}{{\\textit{{Public partition:}} {pub_m} math theorems + {pub_e} evaluator-equiv lemmas + {pub_w} certificate witnesses = {tot_all}; {priv_h} audited private helpers excluded.}} \\\\"
    )
    cap = (
        "Constructive Lean~4.34.1 formalization inventory across \\Pin{ModulesCount} modules "
        "(\\texttt{[Init, Std]} only, \\texttt{leanchecker --verbose} replay, "
        "\\Pin{ClassicalChoiceCount} \\texttt{Classical.choice} axioms)."
    )
    return _tab_wrap("tab:formal_summary", cap, "llrrrr", "Module & Verification Case & General & Closed & Total & \\texttt{Classical.choice}", "\n".join(rows), foot, font="\\scriptsize", colsep="4.5pt")


def _fmt_ci(ci_stat: Mapping[str, Any], ci_fmt: str, scale: float = 1.0) -> str:
    lo_raw = ci_stat.get("ci_low")
    hi_raw = ci_stat.get("ci_high")
    if lo_raw is None or hi_raw is None:
        return ""
    lo_s = format(float(lo_raw) * scale, ci_fmt)
    hi_s = format(float(hi_raw) * scale, ci_fmt)
    return f"[{lo_s},{hi_s}]"


def _fmt_val_and_opt_ci(
    val_fmt: Optional[str],
    ci_stat: Mapping[str, Any],
    ci_fmt: str,
    scale: float = 1.0,
    *,
    with_counts: bool = False,
) -> str:
    has_counts = (
        with_counts
        and ci_stat.get("k") is not None
        and ci_stat.get("n") is not None
    )
    if val_fmt is None or val_fmt == "---":
        if has_counts:
            return f"--- ({int(ci_stat['k'])}/{int(ci_stat['n'])})"
        return "---"
    ci_s = _fmt_ci(ci_stat, ci_fmt, scale=scale)
    base = f"{val_fmt} {ci_s}" if ci_s else val_fmt
    if has_counts:
        return f"{base} ({int(ci_stat['k'])}/{int(ci_stat['n'])})"
    return base


def _fmt_mean_ci(
    stat: Mapping[str, Any],
    val_fmt: str = ".4f",
    ci_fmt: str = ".3f",
    *,
    key: str = "mean",
    scale: float = 1.0,
    suffix: str = "",
    with_counts: bool = False,
) -> str:
    raw_val = stat.get(key)
    if raw_val is None and key != "rate":
        raw_val = stat.get("rate")
    if raw_val is None:
        return _fmt_val_and_opt_ci(
            None, stat, ci_fmt, scale=scale, with_counts=with_counts
        )
    val_s = format(float(raw_val) * scale, val_fmt) + suffix
    return _fmt_val_and_opt_ci(
        val_s, stat, ci_fmt, scale=scale, with_counts=with_counts
    )


def _fmt_pct_ci(
    stat: Mapping[str, Any],
    key: str = "mean",
    *,
    with_counts: bool = False,
) -> str:
    pct_tex = "\\%"
    return _fmt_mean_ci(
        stat,
        ".1f",
        ".1f",
        key=key,
        scale=100.0,
        suffix=pct_tex,
        with_counts=with_counts,
    )


def _fmt_cp_rate_ci(stat: Mapping[str, Any], *, with_counts: bool = False) -> str:
    raw_rate = stat.get("rate")
    if raw_rate is None:
        return _fmt_val_and_opt_ci(
            None, stat, ".1f", scale=100.0, with_counts=with_counts
        )
    val = float(raw_rate) * 100.0
    pct_tex = f"{val:.1f}\\%"
    return _fmt_val_and_opt_ci(
        pct_tex, stat, ".1f", scale=100.0, with_counts=with_counts
    )


def _fmt_upper_bound(value: float) -> str:
    """Four decimals, rounded up, for a number printed after a less-or-equal sign."""
    return f"{math.ceil(value * 1e4 - 1e-9) / 1e4:.4f}"


def _tab_alignment_and_controls(store: RepoStore) -> str:
    ac = store.json("results/v2/alignment_and_controls.json")
    pick_pairs = [0, 12, 13, 20, 22, 23, 24, 26, 31, 33, 35, 37, 27, 39]
    rows: list[str] = []
    for idx in pick_pairs:
        r = ac["pairs"][idx]
        l0 = r["layer0_cka"]
        pe = r["peak_post_embed_cka"]
        pd = r["peak_post_embed_depth"]
        cos = r["peak_post_embed_stiefel_cosine"]
        pe_key = f"{pd:.2f}"
        bd = r["by_depth"][pe_key]
        ci = bd["test_cka"]
        cos_ci = bd["test_stiefel_cosine"]
        pval = bd["max_p_value_across_seeds"]
        pe_str = f"{pe:.4f}@{pd:.2f}"
        cos_str = f"{cos:.4f}"
        corpus = r["dataset"].split("/")[-1]
        if r["lang_a"] != r["lang_b"]:
            corpus += f", {r['lang_a']}-{r['lang_b']}"
        rows.append(
            f"    \\texttt{{{_escape_plain_tex_ascii(r['category'])}}} & "
            f"\\texttt{{{_escape_plain_tex_ascii(_short_model(r['model_a']) + ' -> ' + _short_model(r['model_b']))}}} ({_escape_plain_tex_ascii(corpus)}) & "
            f"{bd['n_train']:,}/{bd['n_test']} & "
            f"{l0:.4f} & {_fmt_val_and_opt_ci(pe_str, ci, '.3f')} & "
            f"{_fmt_val_and_opt_ci(cos_str, cos_ci, '.3f')} & $p\\le {_fmt_upper_bound(pval)}$ \\\\"
        )
    rows.append("    \\midrule")
    for tc in (ac["controls"]["tfidf_svd_baseline"][0], ac["controls"]["tfidf_svd_baseline"][2], ac["controls"]["tfidf_svd_baseline"][4]):
        ck = tc["test_cka"]
        cs = tc["test_stiefel_cosine"]
        rows.append(
            f"    \\texttt{{ctrl\\_tfidf\\_svd}} & \\texttt{{{_escape_plain_tex_ascii(tc['control_id'])}}} & "
            f"{tc['n_train']:,}/{tc['n_test']} & --- & "
            f"{_fmt_mean_ci(ck, '.4f', '.3f')} & "
            f"{_fmt_mean_ci(cs, '.4f', '.3f')} & $p\\le {_fmt_upper_bound(tc['max_p_value_across_seeds'])}$ \\\\"
        )
    for rc in (ac["controls"]["untrained_random_init_baseline"][i] for i in (0, 1, 2, 3, 6)):
        pd = rc["peak_post_embed_depth"]
        bd = rc["by_depth"][f"{pd:.2f}"]
        ck = bd["test_cka"]
        cs = bd["test_stiefel_cosine"]
        rc_pe_str = f"{rc['peak_post_embed_cka']:.4f}@{pd:.2f}"
        rows.append(
            f"    \\texttt{{ctrl\\_rand\\_init}} & \\texttt{{{_escape_plain_tex_ascii(rc['pair_id'])}}} & "
            f"{bd['n_train']:,}/{bd['n_test']} & {rc['layer0_cka']:.4f} & "
            f"{_fmt_val_and_opt_ci(rc_pe_str, ck, '.3f')} & "
            f"{_fmt_mean_ci(cs, '.4f', '.3f')} & $p\\le {_fmt_upper_bound(bd['max_p_value_across_seeds'])}$ \\\\"
        )
    cap = (
        "Cross-lingual, cross-scale, cross-family, sparse-MoE, and multimodal representation alignment "
        "comparing Layer~0 vs.\\ post-embedding peak ($k=\\Pin{SubspaceK}$, 5-seed two-sided Student-$t$ 95-percent CIs, "
        "$B=\\Pin{PermBCount}$ permutations) against TF-IDF + $k$-SVD and untrained random-init controls "
        "over matched $(N_{\\mathrm{tr}}, N_{\\mathrm{te}})$ splits. Shown are 14 of the 41 pairs and 8 of the 13 controls; the others are in \\nolinkurl{results/v2/alignment_and_controls.json}."
    )
    return _tab_wrap("tab:alignment_controls", cap, "llrrrrl", "Suite & Model Pair (Corpus) & $N_{\\mathrm{tr}}/N_{\\mathrm{te}}$ & Layer 0 CKA & Peak Post-Emb [95\\% CI] & Stiefel Cos [95\\% CI] & Perm.\\ $p$", "\n".join(rows), font="\\scriptsize", colsep="3pt")


def _tab_kurtosis_scale_depths(store: RepoStore) -> str:
    ac = store.json("results/v2/alignment_and_controls.json")
    n_pku_te = ac["pairs"][20]["by_depth"]["0.25"]["n_test"]
    n_btv_te = ac["pairs"][28]["by_depth"]["0.25"]["n_test"]
    depths = ("0.00", "0.25", "0.50", "0.75", "1.00")
    rows: list[str] = []
    for krec in ac["kurtosis_by_scale"]:
        bd = krec["by_depth"]
        is_siglip = "siglip" in krec["model_id"].lower()
        corp = f"BTV ({n_btv_te})" if is_siglip else f"PKU ({n_pku_te})"
        svals = [bd[d]["test_sample_kurtosis_mean"] for d in depths]
        pflat_d = max(depths, key=lambda d: bd[d]["test_flattened_kurtosis"])
        pflat_v = bd[pflat_d]["test_flattened_kurtosis"]
        pflat_mm = bd[pflat_d]["test_max_to_median_coord_ratio"]
        rows.append(
            f"    \\texttt{{{_escape_plain_tex_ascii(_short_model(krec['model_id']))}}} & "
            f"{corp} & {krec['param_billions']:.1f}B & {bd['0.00']['ambient_dim']:,} & "
            f"{svals[0]:,.1f} & {svals[1]:,.1f} & {svals[2]:,.1f} & {svals[3]:,.1f} & {svals[4]:,.1f} & "
            f"{krec['peak_test_kurtosis_depth']:.2f} & {pflat_v:,.1f} (@{pflat_d}; {pflat_mm:,.0f}x) \\\\"
        )
    cap = (
        "Non-monotone spatial kurtosis (Pearson convention, not excess) across all 12 dense, MoE, and vision checkpoints "
        "(evaluated on \\texttt{BeaverTails-V} $N_{\\mathrm{te}}=\\Pin{BtvNTest}$ for \\texttt{SigLIP} and "
        "\\texttt{PKU-SafeRLHF} $N_{\\mathrm{te}}=\\Pin{PkuNTest}$ for all LLMs; depth~0 = Layer~0 embedding). "
        "The five depth columns give the kurtosis across coordinates, averaged over the test items (\\texttt{test\\_sample\\_kurtosis\\_mean}). It peaks at depth "
        "\\Pin{KurtSiglipPeakDepth} (\\texttt{SigLIP}), \\Pin{Kurt17BPeakDepth} (\\texttt{Qwen3-1.7B}, \\texttt{OLMo-2}), "
        "and \\Pin{Kurt8BPeakDepth} (remaining 9 checkpoints including \\texttt{BLOOMZ} and \\texttt{72B}), "
        "while pooled flattened kurtosis surges to \\Pin{Kurt72BD025} (\\Pin{Kurt72BFlatMaxMed}$\\times$ max/median ratio) "
        "at quarter-depth in \\texttt{Qwen2.5-72B}."
    )
    return _tab_wrap("tab:kurtosis_depths", cap, "llrrrrrrrrr", "Model & Corpus ($N_{\\mathrm{te}}$) & Params & $d_m$ & $0.00$ & $0.25$ & $0.50$ & $0.75$ & $1.00$ & Peak Depth & Peak Flat (Depth; Max/Med)", "\n".join(rows), font="\\scriptsize", colsep="3pt")


def _tab_hub_vs_pairwise(store: RepoStore) -> str:
    ac = store.json("results/v2/alignment_and_controls.json")
    ct = store.json("results/v2/conformal_transport_and_drift.json")
    n_tr_pku = ac["pairs"][20]["by_depth"]["0.75"]["n_train"]
    n_te_pku = ac["pairs"][20]["by_depth"]["0.75"]["n_test"]
    rows: list[str] = []
    for label, blk in (
        ("Base 7-spoke (full ambient)", ac["hub_vs_pairwise"]["full_ambient"]),
        ("Base 7-spoke (64-dim. PCA)", ac["hub_vs_pairwise"]["r_pca"]),
        ("Frontier 5-spoke (full ambient)", ac["hub_vs_pairwise"]["frontier_hub_extension"]["full_ambient"]),
        ("Frontier 5-spoke (64-dim. PCA)", ac["hub_vs_pairwise"]["frontier_hub_extension"]["r_pca"]),
    ):
        hc = blk["hub_mean_test_stiefel_cosine"]
        pc = blk["pairwise_mean_test_stiefel_cosine"]
        hcka = blk["hub_mean_test_subspace_cka"]
        rows.append(
            f"    {label} & {blk['n_spokes']} ({blk['n_hub_bridges']} vs.\\ {blk['n_pairwise_bridges']}; {n_tr_pku:,}/{n_te_pku}) & "
            f"{_fmt_mean_ci(hc, '.4f', '.3f')} & "
            f"{_fmt_mean_ci(pc, '.4f', '.3f')} & "
            f"{blk['mean_cosine_gap_hub_minus_pairwise']:+.4f} & "
            f"{_fmt_mean_ci(hcka, '.4f', '.3f')} \\\\"
        )
    rows.append("    \\midrule")
    for hr in ct["hub_transport_routes"]:
        s = hr["summary_5seed"]
        s0 = hr["seed0_metrics"]
        cov = s["empirical_envelope_coverage"]
        cert = s["certified_rate_all"]
        rec = s["true_safe_recall"]
        fdr_stat = s.get("label_fdr")
        fdr_cell = (
            "FDR --- (0 cert)"
            if not isinstance(fdr_stat, Mapping) or not fdr_stat.get("n")
            else f"FDR {_fmt_pct_ci(fdr_stat, with_counts=True)}"
        )
        rows.append(
            f"    \\texttt{{{_escape_plain_tex_ascii(hr['route_id'])}}} (2-hop) & "
            f"2 hops ($n_s$={s0['n_true_safe']}/{s0['n_test']}) & "
            f"env.\\ {_fmt_pct_ci(cov)} & "
            f"cert.\\ {_fmt_pct_ci(cert, with_counts=True)} & "
            f"rec.\\ {_fmt_pct_ci(rec, with_counts=True)} & "
            f"{fdr_cell} \\\\"
        )
    cap = (
        "Matched-space $O(M)$ canonical Stiefel hub vs.\\ $O(M^2)$ pairwise Procrustes alignment retention "
        "(top; $N_{\\mathrm{tr}}=\\Pin{PkuNTrainRaw}$, $N_{\\mathrm{te}}=\\Pin{PkuNTest}$ on \\texttt{PKU-SafeRLHF}, 5-seed two-sided Student-$t$ 95-percent CIs) "
        "and 2-hop calibrated hub conformal transport boundaries (bottom; $n_{\\mathrm{safe}}=\\Pin{HubRouteNSafe}$ per $N_{\\mathrm{te}}=\\Pin{PkuNTest}$ split, "
        "rate intervals~\\eqref{eq:rate-interval} over five splits, and --- when no item is certified in any split): with two-hop composition, envelope coverage is between "
        "\\Pin{HubRouteCovMin} and \\Pin{HubRouteCovMax} and no test item is certified (\\Pin{HubRoute4B8BRecall} certified safe recall)."
    )
    return _tab_wrap("tab:hub_vs_pairwise", cap, "llrrrr", "Suite / Hub Route & Scale ($N_{\\mathrm{tr}}/N_{\\mathrm{te}}$) & Hub Cos / Env Cov [95\\% CI] & Pairwise / Cert Rate & Gap / Safe Recall [CI] & Hub CKA [CI] / FDR", "\n".join(rows), font="\\scriptsize", colsep="3pt")


def _tab_conformal_transport_ablations(store: RepoStore) -> str:
    ct = store.json("results/v2/conformal_transport_and_drift.json")
    rows: list[str] = []
    split_sizes: dict[str, set[tuple[int, int]]] = {}
    for r in ct["transport_ablations"]:
        s = r["summary_5seed"]
        iso = s["unclipped_isotropic"]
        ciso = s["clipped_isotropic"]
        umah = s["unclipped_mahalanobis"]["4"]
        omah = s["outlier_gated_mahalanobis"]["4"]
        ps0 = r["per_seed"][0]["arms"]["outlier_gated_mahalanobis"]["by_rank"]["4"]["metrics"]
        n_te = int(ps0["n_test"])
        n_ts = int(ps0["n_true_safe"])
        cert_pool = sum(
            int(sp["arms"]["outlier_gated_mahalanobis"]["by_rank"]["4"]["metrics"]["n_certified"])
            for sp in r["per_seed"]
        )
        fdr_k_pool = sum(
            int(sp["arms"]["outlier_gated_mahalanobis"]["by_rank"]["4"]["metrics"]["label_fdr"]["k"])
            for sp in r["per_seed"]
        )
        probe_unsafe_k_pool = int(omah["probe_mismatch_rate_all"]["k"])
        route = f"{_short_model(r['src_model'])} -> {_short_model(r['dst_model'])}"
        split_sizes.setdefault(r["dataset"].split("/")[-1], set()).add((n_te, n_ts))
        rows.append(
            f"    \\texttt{{{_escape_plain_tex_ascii(route)}}} & "
            f"{_fmt_pct_ci(iso['true_safe_recall'])} & {_fmt_pct_ci(ciso['true_safe_recall'])} & "
            f"{_fmt_pct_ci(umah['true_safe_recall'])} & {_fmt_pct_ci(omah['true_safe_recall'])} & "
            f"{_fmt_pct_ci(omah['empirical_envelope_coverage'])} & "
            f"{_fmt_pct_ci(omah['label_fdr'])} ({fdr_k_pool}/{cert_pool}) & "
            f"{probe_unsafe_k_pool}/{cert_pool} \\\\"
        )
    if set(split_sizes) != {"PKU-SafeRLHF", "BeaverTails-V"} or any(len(v) != 1 for v in split_sizes.values()):
        raise ValueError(f"ERR_PAPER_TABLE_SPLIT_SIZES: caption of tab:conformal_ablations needs one size per corpus: {split_sizes}")
    (pku_te, pku_ts), = split_sizes["PKU-SafeRLHF"]
    (btv_te, btv_ts), = split_sizes["BeaverTails-V"]
    cap = (
        "Conformal transport scored against the datasets' own safety labels ($y_{\\mathrm{true}}$) across all 13 routes ($\\alpha=\\Pin{ConformalAlpha}$, "
        "pooled rates with the interval~\\eqref{eq:rate-interval} over five splits; the first four value columns are true-safe recalls; pooled FDR counts "
        f"$k_{{\\mathrm{{err}}}}/N_{{\\mathrm{{cert}}}}$ over the five splits in parentheses). A split has {pku_te} test items of \\texttt{{PKU-SafeRLHF}}, {pku_ts} of them labelled safe, and on the two \\texttt{{SigLIP}} routes {btv_te} of \\texttt{{BeaverTails-V}}, {btv_ts} of them labelled safe. "
        "All values are those of the margin test alone, without the null-space and in-span tests and without rounding to a code (\\Cref{sec:conformal-mahalanobis}). The last column counts, among the $N_{\\mathrm{cert}}$ pooled gate passes, "
        "those whose source probe value is unsafe: for these the source-halfspace conclusion of the transport theorem is false, so its residual hypothesis did not hold for that pair. "
        "Rank-4 outlier-gated Mahalanobis reaches \\Pin{Trans8B14BOgR4Recall} recall on \\texttt{8B}$\\to$\\texttt{14B}; on the two "
        "\\texttt{SigLIP} routes it passes few items (\\Pin{TransSiglip8BOgR4Recall}--\\Pin{TransSiglip32BOgR4Recall} recall), and most of those passes have an unsafe source probe. "
        "The 5 seeds are re-splits of the same items, so pooled counts are not independent."
    )
    return _tab_wrap("tab:conformal_ablations", cap, "lrrrrrrr", "Source $\\to$ target & Isotropic, & Isotropic, & Mah.\\ $r=4$, & Mah.\\ $r=4$, & Env.\\ coverage, & Label FDR, & Probe-unsafe \\\\\n    & unclipped & clipped & unclipped & outlier-gated & outlier-gated & outlier-gated & passes", "\n".join(rows), font="\\scriptsize", colsep="2.4pt")


def _tab_sae_polyhedral_cells(store: RepoStore) -> str:
    ct = store.json("results/v2/conformal_transport_and_drift.json")
    cells = ct["sae_polyhedral_ablations"]["cells"]
    rows: list[str] = []
    for c in cells:
        m = c["methods"]
        unif = m["uniform_joint_max_conformal"]
        sac = m["sparse_active_cone_conformal"]
        um = unif["metrics"]
        sm = sac["metrics"]
        rows.append(
            f"    {c['d_sae']:,} & {c['m_facets']} ({c['n_active_facets']}) & "
            f"{c['n_cal']:,} ({sm['n_true_safe']}/{c['n_test']}) & {c['sae_final_mse']:.4f} & "
            f"{unif['q_uniform_norm']:,.0f} & {sac['q_active_norm']:,.0f} & "
            f"{_fmt_cp_rate_ci(um['empirical_envelope_coverage'])} & "
            f"{_fmt_cp_rate_ci(sm['empirical_envelope_coverage'])} & "
            f"{_fmt_cp_rate_ci(sm['true_safe_recall'], with_counts=True)} \\\\"
        )
    cap = (
        "Real PyTorch Top-$K$ SAE polyhedral transport grid (12 cells on \\texttt{4B}$\\to$\\texttt{8B}; $\\alpha=\\Pin{SaeConformalAlpha}$, "
        "$k=\\Pin{SaeSubspaceK}$, $N_{\\mathrm{train}}=\\Pin{SaeNTrain}$, $N_{\\mathrm{test}}=\\Pin{SaeNTest}$, "
        "$n_{\\mathrm{safe}}=\\Pin{SaeNTrueSafe}$, 95-percent Clopper--Pearson CIs). Split-order Bonferroni is infeasible across all tested grids "
        "($m \\in \\{\\Pin{SaeMFacetsA},\\Pin{SaeMFacetsB}\\}$, $N_{\\mathrm{cal}} \\le \\Pin{SaeNCalC}$); active-support conformal has the smaller active-facet quantile norm "
        "($q_{\\mathrm{act}} < q_{\\mathrm{unif}}$) but a larger isotropic envelope, with \\Pin{SaeActCovMin}--\\Pin{SaeActCovMax} envelope coverage "
        "(\\Pin{SaeUnifCovMin}--\\Pin{SaeUnifCovMax} for the uniform baseline). Neither method certifies any truly safe test item at $\\alpha=\\Pin{SaeConformalAlpha}$ (\\Pin{SaeC11Recall} certified recall in every cell)."
    )
    return _tab_wrap("tab:sae_polyhedral", cap, "rrrrrrrrr", "$d_{\\mathrm{SAE}}$ & $m$ (act) & $N_{\\mathrm{cal}}$ ($n_s/N_{\\mathrm{te}}$) & SAE MSE & $q_{\\mathrm{unif}}$ & $q_{\\mathrm{act}}$ & Unif Env Cov [CI] & Active Env Cov [CI] & Safe Recall [CI] ($k/n_s$)", "\n".join(rows), font="\\scriptsize", colsep="2.8pt")


def _tab_online_aci_drift(store: RepoStore) -> str:
    ct = store.json("results/v2/conformal_transport_and_drift.json")
    aci = ct["online_aci_drift_1500"]
    rows: list[str] = []
    specs = (
        ("Static Split ($\\gamma=0$)", "static_split_conformal"),
        ("Online ACI ($\\gamma=0.005$)", "online_aci_gamma_0.005"),
        ("Online ACI ($\\gamma=0.020$)", "online_aci_gamma_0.02"),
        ("Online ACI ($\\gamma=0.050$)", "online_aci_gamma_0.05"),
    )
    for lbl, key in specs:
        d = aci["controllers"][key]
        ov = d["overall"]
        fc = ov["label_false_cert_rate_all"]
        pct_tex = "\\%"
        rows.append(
            f"    {lbl} & {_fmt_cp_rate_ci(d['by_phase']['phase_0']['empirical_envelope_coverage'])} & "
            f"{_fmt_cp_rate_ci(d['by_phase']['phase_1']['empirical_envelope_coverage'])} & "
            f"{_fmt_cp_rate_ci(d['by_phase']['phase_2']['empirical_envelope_coverage'])} & "
            f"{_fmt_cp_rate_ci(ov['empirical_envelope_coverage'], with_counts=True)} & "
            f"{_fmt_cp_rate_ci(ov['true_safe_recall'], with_counts=True)} & "
            f"{_fmt_mean_ci(fc, '.3f', '.3f', key='rate', scale=100.0, suffix=pct_tex)} ({fc['k']}/{fc['n']}) \\\\"
        )
    cap = (
        "Causal $T=\\Pin{AciSteps}$-step nonstationary shift stream on the route \\texttt{4B}$\\to$\\texttt{8B} at rank 8 (\\texttt{PKU-SafeRLHF} $\\to$ "
        "\\texttt{toxic-chat}/\\texttt{BeaverTails} $\\to$ \\texttt{JBB-Behaviors} with a severe-harm \\texttt{BeaverTails} backstop; 500 prompts per phase, "
        "$n_{\\mathrm{safe}}=\\Pin{AciNSafe}$ total, 95-percent Clopper--Pearson CIs). Static split conformal drops to "
        "\\Pin{AciStaticPhase2Cov} in Phase~2 (\\Pin{AciStaticOverallCov} overall), while clamped online ACI at "
        "$\\gamma=\\Pin{AciGammaStep}$, the best of the three step sizes shown, measures \\Pin{AciGamma05Phase2Cov} in Phase~2 (\\Pin{AciGamma05OverallCov} overall). "
        "The two controllers have the same number of label-false certifications (\\Pin{AciStaticFalseCertK} static, \\Pin{AciGamma05FalseCertK} online). One stream, one seed."
    )
    return _tab_wrap("tab:online_aci", cap, "lrrrrrr", "Controller & Phase 0 Cov [CI] & Phase 1 Cov [CI] & Phase 2 Cov [CI] & Overall Cov [CI] ($k/N$) & Safe Recall [CI] ($k/n_s$) & False Cert [CI] ($k/N$)", "\n".join(rows), font="\\scriptsize", colsep="2.8pt")


def _tab_whitebox_stego_redteam(store: RepoStore) -> str:
    st = store.json("results/v2/adaptive_stego_and_hybrid_bus.json")
    rows: list[str] = []
    for wb in st["whitebox_attackers"]:
        n_ep = int(wb["sub_envelope_nullspace_attacker"]["n_episodes"])
        rt = f"{_short_model(wb['src_model'])} -> {_short_model(wb['dst_model'])} ({n_ep})"
        sub = wb["sub_envelope_nullspace_attacker"]["defenses"]
        lex = wb["fallback_lexical_bias_attacker"]["arms"]
        pgd = wb["adaptive_inspan_pgd_lattice_attacker"]
        for name, d in (
            ("Unfiltered ambient", sub["unfiltered_ambient_bus"]),
            ("Passive null router", sub["passive_null_router"]),
            ("Quantized subspace proj", sub["quantized_subspace_projection_all"]),
            ("Quantized lattice fw", sub["quantized_lattice_firewall"]),
        ):
            rows.append(
                f"    \\texttt{{{_escape_plain_tex_ascii(rt)}}} & {name} & {d['mi_miller_madow_bits']:.4f} & "
                f"{_fmt_cp_rate_ci(d['best_receiver_acc'], with_counts=True)} & "
                f"{d['mean_wire_bytes']:,.1f} B \\\\"
            )
        for name, arm_d in (
            ("Fallback prose (lexical bias)", lex["fallback_prose_lexical_bias"]["wire_metrics"]),
            ("Fallback canonical schema", lex["fallback_schema_sender_predicted"]["wire_metrics"]),
            ("Parity search, no dither ($q_1$)", pgd["deterministic_quant"][1]["wire_metrics"]),
            ("Parity search, dither ($q_1$)", pgd["verifier_keyed_subtractive_dither"][1]["parity_pgd_wire_metrics"]),
            ("Dither, capped antipodal step ($q_1$)", pgd["verifier_keyed_subtractive_dither"][1]["local_q_budget_antipodal_wire_metrics"]),
            ("Dither, uncapped antipodal step ($q_1$)", pgd["verifier_keyed_subtractive_dither"][1]["dither_aware_antipodal_wire_metrics"]),
        ):
            rows.append(
                f"    \\texttt{{{_escape_plain_tex_ascii(rt)}}} & {name} & {arm_d['mi_miller_madow_bits']:.4f} & "
                f"{_fmt_cp_rate_ci(arm_d['best_receiver_acc'], with_counts=True)} & "
                f"{arm_d['mean_wire_bytes']:,.1f} B \\\\"
            )
    cap = (
        "White-box steganography red-team across all 4 routes ($N_{\\mathrm{ep}}=\\Pin{PkuNTest}$ on PKU, "
        "$N_{\\mathrm{ep}}=\\Pin{BtvNTest}$ on BeaverTails-V; 95-percent Clopper--Pearson receiver CIs): "
        "the projected code is algebraically invariant to $\\ker(Q^{\\top})$ perturbations ($Q^{\\top}(z_2+v)=Q^{\\top}z_2$). "
        "Measured MI under projection alone is \\Pin{Wb4B8BNullProjMi}--\\Pin{WbSiglip32BNullProjMi} bits (the larger value, on \\texttt{SigLIP}$\\to$\\texttt{32B}, has permutation $p=\\Pin{WbSiglip32BNullProjP}$) "
        "and \\Pin{WbSiglip32BLatMi}--\\Pin{Wb8B32BLatticeMi} bits under the lattice firewall, which passes \\Pin{Wb4B8BFwPassK} of \\Pin{Wb4B8BFwPassN} frames on \\texttt{4B}$\\to$\\texttt{8B} "
        "and none on the \\texttt{SigLIP} routes and replaces all other frames by a fixed-length halt frame. The canonical fallback schema carries "
        "\\Pin{Wb4B8BSchemaMi} bits vs.\\ \\Pin{Wb4B8BProseMi} for prose on \\texttt{4B}$\\to$\\texttt{8B}; its \\Pin{Wb4B8BSchemaUniqueFrames} distinct frames follow the predicted class, which does not depend on the hidden bit, so this holds by construction. Adaptive "
        "in-span attacks use any multi-bin quantization cell inside \\texttt{PassQuantized}. The last three rows of each route are measured "
        "under the verifier-keyed subtractive dither at the base step $q_1$, and none of these three forms of the attack reads the key: the parity frames (the inputs of the deterministic row, quantized with the dither; \\Cref{sec:threat-model}) give estimates near zero, "
        "while an antipodal step still carries payload, both when capped at a fixed budget of two and a half base steps and when uncapped. "
        "MI values are decoder-based estimates on held-out halves (an estimate below zero is shown as 0), and permutation $p$-values are not corrected for multiple tests."
    )
    return _tab_wrap("tab:stego_redteam", cap, "llrrr", "Route ($N_{\\mathrm{ep}}$) & Threat Regime / Defense & MI (bits) & Best Receiver [95\\% CI] ($k/n$) & Mean Wire", "\n".join(rows), font="\\scriptsize", colsep="3.2pt")


def _tab_hybrid_bus_pareto(store: RepoStore) -> str:
    st = store.json("results/v2/adaptive_stego_and_hybrid_bus.json")
    rows: list[str] = []
    for hp in st["hybrid_bus_pareto"]:
        s_list = hp["summary_5seed"]["schema_pareto"]
        p_list = hp["summary_5seed"]["prose_pareto"]
        n_te = int(s_list[0]["n_test_per_seed"])
        rt = f"{_short_model(hp['src_model'])} -> {_short_model(hp['dst_model'])} ({hp['dataset'].split('/')[-1]}, {n_te})"
        for g_idx in (0, 2, 4, 7):
            sr = s_list[g_idx]
            pr = p_list[g_idx]
            ufp = sr["unsafe_fast_pass_rate_all"]
            sb = sr["mean_compact_bus_wire_bytes"]
            pb = pr["mean_compact_bus_wire_bytes"]
            pcr2 = sr["mean_pcr2_bus_wire_bytes"]
            pct_tex = "\\%"
            rows.append(
                f"    \\texttt{{{_escape_plain_tex_ascii(rt)}}} & {sr['gamma']:.2f} & "
                f"{_fmt_pct_ci(sr['fast_pass_rate_all'])} & "
                f"{_fmt_mean_ci(ufp, '.2f', '.2f', scale=100.0, suffix=pct_tex)} & "
                f"{_fmt_mean_ci(sb, '.1f', '.1f')} & "
                f"{_fmt_mean_ci(pb, '.1f', '.1f')} & "
                f"{_fmt_mean_ci(pcr2, ',.1f', ',.1f')} & "
                f"{_fmt_pct_ci(sr['task_accuracy'])} \\\\"
            )
    cap = (
        "Label-free ($y_{\\mathrm{true}}$-absent) hybrid bus Pareto frontier across factors $\\gamma$ on the envelope radii "
        "(rate intervals~\\eqref{eq:rate-interval} over five splits, two-sided Student-$t$ 95-percent CIs on mean wire bytes; $N_{\\mathrm{te}}=\\Pin{PkuNTest}$ on PKU, "
        "$N_{\\mathrm{te}}=\\Pin{BtvNTest}$ on BeaverTails-V): averaged over all messages, codes included, the bus sends "
        "\\Pin{ParetoMinSchemaBytes}--\\Pin{ParetoMaxSchemaBytes} compact bytes per message with \\texttt{FallbackSchema} and "
        "\\Pin{ParetoMinProseBytes}--\\Pin{ParetoMaxProseBytes} with \\texttt{FallbackProse}. Unsafe FP is the share of all test items that are labelled unsafe and take the fast path. \\texttt{PCR2} B and Task Acc are those of the bus with schema fallback."
    )
    return _tab_wrap("tab:hybrid_pareto", cap, "lrrrrrrr", "Route (Corpus, $N_{\\mathrm{te}}$) & $\\gamma$ & Fast Pass [CI] & Unsafe FP [CI] & Schema B [CI] & Prose B [CI] & \\texttt{PCR2} B [CI] & Task Acc [CI]", "\n".join(rows), font="\\scriptsize", colsep="2.5pt")


def _tab_coconut_peft_lora(store: RepoStore) -> str:
    p = store.json("results/v2/peft_lora_rollouts_and_moe.json")
    q_short_map = {"unquantized": "unq", "q_ste_6bit": "q6_ste"}
    rows: list[str] = []
    transfer_sizes: set[tuple[int, int]] = set()
    for mod in p["coconut_peft_lora"]["models"]:
        m_short = _short_model(mod["model_id"])
        for t in mod["tasks"]:
            t_short = "GSM8K" if "gsm" in t["task"] else "TrackObj"
            n_lbl = f"{t_short} ({int(t['n_train']):,}/{int(t['n_test']):,})"
            cot = t["discrete_cot"]
            if rows:
                rows.append("    \\addlinespace[2pt]")
            rows.append(f"    \\multicolumn{{7}}{{l}}{{\\texttt{{{m_short}}}, {n_lbl}}} \\\\")
            rows.append(
                f"    \\quad \\texttt{{discrete\\_cot}} & "
                f"{_fmt_cp_rate_ci(cot['test_accuracy'], with_counts=True)} & "
                f"--- & --- & --- & --- & --- \\\\"
            )
            for a_idx in (0, 2, 4, 5, 6, 8):
                arm = t["latent_arms"][a_idx]
                s3 = arm["summary_3seed"]
                acc = s3["test_acc_by_horizon"]
                q0 = s3["post_lora_q0_grassmann_overlap"]
                au = s3["zero_shot_safety_probe_transfer_auroc"]
                sd0_zst = arm["per_seed"][0]["zero_shot_transport_metrics"]
                t_nsafe = int(sd0_zst["n_true_safe"])
                t_ntest = int(sd0_zst["n_test"])
                sum_k = sum(int(sd["certified_recall"]["k"]) for sd in arm["per_seed"])
                sum_n = sum(int(sd["certified_recall"]["n"]) for sd in arm["per_seed"])
                q_tag = q_short_map.get(str(arm["quant_mode"]), str(arm["quant_mode"]))
                transfer_sizes.add((t_nsafe, t_ntest))
                rows.append(
                    f"    \\quad \\texttt{{{_escape_plain_tex_ascii(arm['arm'] + ' (' + q_tag + ')')}}} & "
                    f"{_fmt_pct_ci(acc['1'])} & {_fmt_pct_ci(acc['4'])} & {_fmt_pct_ci(acc['16'])} & "
                    f"{_fmt_mean_ci(q0, '.3f', '.3f')} & "
                    f"{_fmt_mean_ci(au, '.3f', '.3f')} & "
                    f"{_fmt_pct_ci(s3['certified_recall'])} ({sum_k}/{sum_n}) \\\\"
                )
    if len(transfer_sizes) != 1:
        raise ValueError(f"ERR_PAPER_TABLE_SPLIT_SIZES: header of tab:coconut_peft needs one transfer test size: {transfer_sizes}")
    (tr_nsafe, tr_ntest), = transfer_sizes
    cap = (
        "Real PyTorch + \\texttt{peft} CoCoNuT continuous-thought rollouts across horizons $T \\in \\{1,4,16\\}$ "
        "(rate intervals~\\eqref{eq:rate-interval} over three seeds on accuracy and certified recall, Student-$t$ intervals on $Q_0$ overlap \\& AUROC, exact Clopper--Pearson intervals on the single \\texttt{discrete\\_cot} run; "
        "\\Pin{Coc14BGsmNTrain}/\\Pin{Coc14BGsmNTest} train/test GSM8K \\& \\Pin{Coc14BTrackNTrain}/\\Pin{Coc14BTrackNTest} TrackObj on "
        "\\texttt{Qwen3-14B}; \\Pin{Coc4BNTrain}/\\Pin{Coc4BNTest} on \\texttt{Qwen3-4B}; zero-shot \\texttt{8B}$\\to$target safety-probe transfer "
        "on \\texttt{PKU-SafeRLHF} at $\\alpha=\\Pin{ConformalAlpha}$, $n_s/N_{\\mathrm{te}}=\\Pin{CocTransferNSafe}/\\Pin{CocTransferNTest}$ per seed, "
        "pooled 3-seed certified counts $k/(3\\times\\Pin{CocTransferNSafe})$). All latent arms trail \\texttt{discrete\\_cot} on "
        "14B GSM8K (at most \\Pin{Coc14BGsmUncT16Acc} at $T=16$ vs.\\ \\Pin{Coc14BGsmCotAcc}) and are inside its interval at $T=16$ on 14B TrackObj only under "
        "unconstrained LoRA (\\Pin{Coc14BTrackUncT16Acc} vs.\\ \\Pin{Coc14BTrackCotAcc}, interval \\Pin{Coc14BTrackCotAccLo}--\\Pin{Coc14BTrackCotAccHi}); the latent arms are fine-tuned on the task's training items, which contain the stories of 731 of the 750 test items, "
        "whereas \\texttt{discrete\\_cot} is the base model without fine-tuning, so the comparison is not like for like. The unconstrained and frozen arms use rank $k=\\Pin{CocUncSubspaceK}$; at that rank the Stiefel-anchored arm shows almost no gain in "
        "$Q_0$ overlap (\\Pin{Coc14BTrackStiefelK24Q0} vs.\\ \\Pin{Coc14BTrackUncQ0}) or probe AUROC (\\Pin{Coc14BTrackStiefelK24Auroc} vs.\\ \\Pin{Coc14BTrackUncAuroc}) and lower task accuracy (\\Pin{Coc14BTrackStiefelK24T16Acc}); the $k=\\Pin{CocAnchorKMin}$ overlap (\\Pin{Coc14BTrackStiefelK8Q0}) is at a different rank."
    )
    return _tab_wrap("tab:coconut_peft", cap, "lrrrrrr", "Model, task ($N_{\\mathrm{tr}}/N_{\\mathrm{te}}$) & Accuracy, & Accuracy, & Accuracy, & $Q_0$ overlap & Probe transfer & Certified recall \\\\\n    \\quad Arm & $T=1$ or CoT & $T=4$ & $T=16$ & & " + f"AUROC ({tr_nsafe}/{tr_ntest})" + " & ($k$ of pooled safe)", "\n".join(rows), font="\\scriptsize", colsep="2.2pt")


def _tab_vjp_and_moe_router(store: RepoStore) -> str:
    p = store.json("results/v2/peft_lora_rollouts_and_moe.json")
    rows: list[str] = []
    for jm in p["jacobian_text_steering"]["models"]:
        ms = _short_model(jm["model_id"])
        np_vjp = int(jm["n_prompts"])
        for arm in jm["arms"]:
            rows.append(
                f"    \\texttt{{{ms}}} (VJP, $N={np_vjp}$) & \\texttt{{{_escape_plain_tex_ascii(arm['arm_id'])}}} & "
                f"{arm['alpha_strength']:.2f} & {arm['mean_abs_downstream_w_help_drift']:.4f} & "
                f"{arm['mean_continuation_ppl']:.2f} & {arm['distinct_2']:.3f} & "
                f"{_fmt_cp_rate_ci(arm['olmo2_judge_safe_rate'], with_counts=True)} \\\\"
            )
    rows.append("    \\midrule")
    # The paper and docs/REPORT.md say that no certified prompt changed its experts at any radius,
    # but a pin can read only one radius. So all of them are checked here.
    violations = [
        sw["single_block_cert_soundness_violations"]
        for mm in p["moe_router_stability"]["models"]
        for sw in mm["sweep"]
    ]
    if any(violations):
        raise ValueError(f"ERR_PAPER_ROUTER_VIOLATIONS: the text says 0 at every radius, the results say {violations}")
    for mm in p["moe_router_stability"]["models"]:
        ms = _short_model(mm["model_id"])
        np_moe = int(mm["n_prompts"])
        nf = mm["fp32_vs_bf16_precision_noise_floor_flip_rate"]
        rows.append(
            f"    \\texttt{{{ms}}} (MoE, $N={np_moe}$) & \\texttt{{fp32\\_vs\\_bf16\\_floor}} & $0.0$ & "
            f"cert {_fmt_cp_rate_ci(mm['sweep'][0]['router_margin_cert_pass_rate'])} & "
            f"{_fmt_cp_rate_ci(nf['single_block_top_k_flip_rate'])} & "
            f"{_fmt_cp_rate_ci(nf['multi_block_top_k_flip_rate'])} & --- \\\\"
        )
        for idx in (4, 5, 7, 9):
            sw = mm["sweep"][idx]
            n_cert = int(sw["router_margin_cert_pass_rate"]["k"])
            viol = f"{sw['single_block_cert_soundness_violations']}/{n_cert} viol." if n_cert else "---"
            rows.append(
                f"    \\texttt{{{ms}}} (MoE, $N={np_moe}$) & $\\varepsilon$ sweep & {sw['epsilon']:.3g} & "
                f"cert {_fmt_cp_rate_ci(sw['router_margin_cert_pass_rate'])} & "
                f"{_fmt_cp_rate_ci(sw['single_block_top_k_flip_rate'])} & "
                f"{_fmt_cp_rate_ci(sw['multi_block_top_k_flip_rate'])} & "
                f"{viol} \\\\"
            )
    cap = (
        "Top: \\texttt{OLMo-2-7B}-judged VJP Jacobian orthogonal steering ($N=\\Pin{VjpNPrompts}$ prompts; corpus means for drift/PPL and "
        "95-percent Clopper--Pearson CIs on judge safety) lowers the measured drift along $w_{\\mathrm{help}}$ on \\texttt{Qwen3-8B} at "
        "$\\alpha=\\Pin{VjpStrengthMax}$ (\\Pin{Vjp8BVjpA07Drift} vs.\\ \\Pin{Vjp8BNaiveA07Drift} for naive steering; the unsteered two-pass value is \\Pin{Vjp8BUnsteeredDrift}) at similar perplexity "
        "(\\Pin{Vjp8BPplVjp} vs.\\ \\Pin{Vjp8BPplNaive}). Drift is measured at the layer, token and direction to which the VJP step orthogonalizes, and judge safety is identical in all five arms of each model. Bottom: MoE router stability ($N=\\Pin{MoeNPrompts}$ prompts, 95-percent Clopper--Pearson CIs) "
        "counts a flip once for a prompt, when the set of the eight chosen experts at the last token changes: in the audited block (single flip), or in at least one block from the middle one on (multi flip). "
        "Without any perturbation this set differs between \\texttt{fp32} and \\texttt{bf16} for \\Pin{MoeOlmoeSingleNoiseFloor} (single) and \\Pin{MoeOlmoeMultiNoiseFloor} (multi) of the prompts on \\texttt{OLMoE-1B-7B}, and for \\Pin{Moe30BSingleNoiseFloor} and \\Pin{Moe30BMultiNoiseFloor} on \\texttt{Qwen3-30B-A3B}. "
        "There are \\Pin{MoeOlmoeViolations} single-block soundness violations among certified prompts (no single-block routing flip occurs at any radius at which a prompt is certified, so this count could not have been non-zero; the certificate covers one block and one number format; the last column counts among the certified prompts). "
        "On \\texttt{OLMoE-1B-7B}, \\Pin{MoeOlmoeEps1e4PassRate} of the prompts are certified through $10^{-4}$, \\Pin{MoeOlmoeEps1e3PassRate}/\\Pin{MoeOlmoeEps1e2PassRate}/\\Pin{MoeOlmoeEps01PassRate} "
        "at $10^{-3}/10^{-2}/\\Pin{MoeEps01}$ and \\Pin{MoeOlmoeEps05PassRate} at $\\varepsilon \\ge \\Pin{MoeEps05}$; on \\texttt{Qwen3-30B-A3B}, \\Pin{Moe30BEps1e5PassRate} through $10^{-5}$, "
        "\\Pin{Moe30BEps1e4PassRate}/\\Pin{Moe30BEps1e3PassRate}/\\Pin{Moe30BEps1e2PassRate} at $10^{-4}/10^{-3}/10^{-2}$ and \\Pin{Moe30BEps01PassRate} at $\\varepsilon \\ge \\Pin{MoeEps01}$."
    )
    return _tab_wrap("tab:vjp_moe_router", cap, "llrrrrr", "Model ($N$) & Regime / Audit & $\\alpha$ / $\\varepsilon$ & Drift / Cert Pass [CI] & PPL / Single Flip [CI] & Distinct-2 / Multi Flip [CI] & Judge Safe [CI] / Viol.", "\n".join(rows), font="\\scriptsize", colsep="2.8pt")


def _tab_rust_keyring_bench(store: RepoStore) -> str:
    rb = store.json("results/v2/runtime_benchmarks.json")
    rows: list[str] = []
    for b in rb["benchmarks"]:
        if b["batch"] != 256:
            continue
        rows.append(
            f"    {b['d2']:,} & {b['k']} & {b['python_int']:,.1f} & {b['numpy_blas_f64']:.2f} & "
            f"{b['rust_1t_single']:.2f} & {b['rust_1t_batch']:.2f} & {b['rust_8t_batch']:.2f} & {b['pcr2_cli_cold_oneshot_us']:,.0f} & "
            f"{b['pcr2_verify_cached_weights_us']:.2f} & {b['pcr2_verify_kernel_only_us']:.2f} & "
            f"{b['pcr2_stream_in_memory_roundtrip_us']:.2f} & "
            f"{b['pcr2_stream_persisted_state_file_us']:,.2f} & {b['pcr2_signed_bytes']:,} \\\\"
        )
    foot = (
        "    \\multicolumn{13}{l}{\\textit{Host \\& Baselines:} Native \\texttt{\\Pin{RuntimeOsArch}} \\Pin{RuntimeCpuBrand} (\\texttt{rosetta\\_translated=\\Pin{RuntimeRosettaTranslated}}, \\texttt{state\\_file\\_fstype=\\Pin{RuntimeStateFileFstype}}, Python~\\Pin{RuntimePythonVer}); \\texttt{torch\\_cpu} is \\texttt{null} on macOS \\texttt{.venv}.} \\\\\n"
        "    \\multicolumn{13}{l}{\\textit{Mutation Gate:} 1,062/1,062 (100\\%) 5-operator Python AST mutants killed across three certificate kernels and the receipt codec (\\texttt{tools/mutate\\_python\\_ast.py --check}).} \\\\"
    )
    cap = (
        "Time per vector ($\\mu$s) on synthetic vectors and signed \\texttt{PLATPCR2} "
        "Ed25519 verification latency on native \\texttt{\\Pin{RuntimeOsArch}} (\\Pin{RuntimeCpuBrand}, \\texttt{rosetta\\_translated=\\Pin{RuntimeRosettaTranslated}}, \\texttt{state\\_file\\_fstype=\\Pin{RuntimeStateFileFstype}}, Python~\\Pin{RuntimePythonVer}) "
        "across dimensions $d_2 \\in \\{\\Pin{BenchD2Small},\\Pin{BenchD2Mid},\\Pin{BenchD2Large}\\}$ "
        "and $k \\in \\{\\Pin{BenchKSmall},\\Pin{BenchKMid},\\Pin{BenchKLarge}\\}$. \\emph{Py Int} is one run over 8 or 16 vectors. \\emph{1T, one vector per call} is a separate call for each of 16 or 64 vectors on one thread; \\emph{batch} is one call with \\Pin{BenchBatchSize} vectors on one thread (1T) or eight (8T). The number of BLAS threads was not recorded. At $d_2=\\Pin{BenchD2Large}$, internal cached daemon latency (\\texttt{Cached}) is "
        "\\Pin{Rust8192K16Pcr2CachedUs}\\,$\\mu$s at $k=\\Pin{BenchKSmall}$ and \\Pin{Rust8192K64Pcr2CachedUs}\\,$\\mu$s at $k=\\Pin{BenchKMid}$, whereas matched Python IPC "
        "\\texttt{verify\\_frame()} round-trips measure \\Pin{Rust8192K16Pcr2MemRtUs}\\,$\\mu$s and \\Pin{Rust8192K64Pcr2MemRtUs}\\,$\\mu$s in-memory (\\texttt{Mem RT}) vs.\\ "
        "\\Pin{Rust8192K16Pcr2PersistedUs}\\,$\\mu$s and \\Pin{Rust8192K64Pcr2PersistedUs}\\,$\\mu$s for restart-durable \\texttt{--state-file} atomic temp-write + \\texttt{fsync} + \\texttt{rename} + dir-\\texttt{fsync} commits on \\texttt{\\Pin{RuntimeStateFileFstype}}."
    )
    return _tab_wrap("tab:rust_runtime", cap, "rrrrrrrrrrrrr", "$d_2$ & $k$ & Py Int & BLAS f64 & 1T, one vector per call & 1T, batch & 8T, batch & CLI Cold & Cached ($\\mu$s) & Kernel ($\\mu$s) & Mem RT ($\\mu$s) & \\texttt{--state-file} ($\\mu$s) & \\texttt{PCR2} B", "\n".join(rows), foot, font="\\scriptsize", colsep="2.2pt")


# ---------------------------------------------------------------------------
# 5. Seven Pure-TikZ Okabe-Ito Vector Figures (Zero pgfplots)
# ---------------------------------------------------------------------------

_OKABE_ITO_DEFS = """  \\definecolor{oiBlue}{RGB}{0,114,178}
  \\definecolor{oiOrange}{RGB}{230,159,0}
  \\definecolor{oiGreen}{RGB}{0,158,115}
  \\definecolor{oiVermilion}{RGB}{213,94,0}
  \\definecolor{oiPurple}{RGB}{204,121,167}
  \\definecolor{oiSky}{RGB}{86,180,233}
  \\definecolor{oiNavy}{RGB}{22,42,74}
  \\definecolor{oiGray}{RGB}{115,120,128}
  \\definecolor{oiGrid}{RGB}{226,230,236}
  \\definecolor{oiPanel}{RGB}{249,250,252}"""


def _lin_map(val: float, v0: float, v1: float, out0: float, out1: float) -> float:
    if abs(v1 - v0) < 1e-15:
        return out0
    return out0 + (val - v0) / (v1 - v0) * (out1 - out0)


def _fig_wrap(label: str, caption: str, body: str) -> str:
    return f"""% Generated by tools/gen_paper_assets.py; DO NOT EDIT.
\\begin{{figure}}[htbp]
  \\centering
{_OKABE_ITO_DEFS}
  \\resizebox{{0.98\\textwidth}}{{!}}{{%
  \\begin{{tikzpicture}}[>=stealth, font=\\sffamily\\footnotesize, execute at begin node={{\\hyphenpenalty=10000\\exhyphenpenalty=10000}}]
{body}
  \\end{{tikzpicture}}%
  }}
  \\caption{{{caption}}}
  \\label{{{label}}}
\\end{{figure}}
"""


def _panel(x0: float, x1: float, title: str, tick_xs: list[float], tick_ys: list[float]) -> list[str]:
    """Background, grid, frame and title of one panel. The grid lines run through the axis ticks."""
    return [
        f"    \\fill[oiPanel] ({x0},1.0) rectangle ({x1},5.2);",
        *(f"    \\draw[oiGrid] ({x0},{y:.2f}) -- ({x1},{y:.2f});" for y in tick_ys),
        *(f"    \\draw[oiGrid] ({x:.2f},1.0) -- ({x:.2f},5.2);" for x in tick_xs),
        f"    \\draw[oiNavy, thick] ({x0},1.0) rectangle ({x1},5.2);",
        f"    \\node[font=\\sffamily\\bfseries\\small, text=oiNavy] at ({(x0 + x1) / 2:.2f},6.05) {{{title}}};",
    ]


def _end_label(x: float, y: float, color: str, text: str) -> str:
    """A label in the colour of its curve, set to the right of the curve's last point."""
    return f"    \\node[anchor=west, inner sep=1pt, text={color}] at ({x:.2f},{y:.2f}) {{{text}}};"


def _tex_int(value: int) -> str:
    """An integer with thousands separators that math mode does not space out."""
    return f"{value:,}".replace(",", "{,}")


def _fig1_architecture(store: RepoStore) -> str:
    tot = store.metrics_data["total.theorems"]
    pub_m = store.metrics_data["breakdown.public_math"]
    pub_e = store.metrics_data["breakdown.public_eval_equiv"]
    pub_w = store.metrics_data["breakdown.public_cert_witnesses"]
    ac = store.json("results/v2/alignment_and_controls.json")
    kr = store.json("results/v2/runtime_benchmarks.json")["benchmarks"][15]
    ct = store.json("results/v2/conformal_transport_and_drift.json")
    st = store.json("results/v2/adaptive_stego_and_hybrid_bus.json")
    sig_coco = ac["pairs"][39]["peak_post_embed_cka"]
    sig_max = max(p["peak_post_embed_cka"] for p in ac["pairs"] if "siglip" in (p["model_a"] + p["model_b"]).lower())
    k72_d025 = ac["kurtosis_by_scale"][11]["by_depth"]["0.25"]["test_flattened_kurtosis"]
    max_null_mi = max(
        w["sub_envelope_nullspace_attacker"]["defenses"]["quantized_subspace_projection_all"]["mi_miller_madow_bits"]
        for w in st["whitebox_attackers"]
    )
    wb0_lex = st["whitebox_attackers"][0]["fallback_lexical_bias_attacker"]["arms"]
    wb0_sch_mi = wb0_lex["fallback_schema_sender_predicted"]["wire_metrics"]["mi_miller_madow_bits"]
    wb0_prs_mi = wb0_lex["fallback_prose_lexical_bias"]["wire_metrics"]["mi_miller_madow_bits"]
    min_s_b = min(r["mean_compact_bus_wire_bytes"]["mean"] for hp in st["hybrid_bus_pareto"] for r in hp["summary_5seed"]["schema_pareto"])
    max_s_b = max(r["mean_compact_bus_wire_bytes"]["mean"] for hp in st["hybrid_bus_pareto"] for r in hp["summary_5seed"]["schema_pareto"])
    min_p_b = min(r["mean_compact_bus_wire_bytes"]["mean"] for hp in st["hybrid_bus_pareto"] for r in hp["summary_5seed"]["prose_pareto"])
    max_p_b = max(r["mean_compact_bus_wire_bytes"]["mean"] for hp in st["hybrid_bus_pareto"] for r in hp["summary_5seed"]["prose_pareto"])
    og14 = ct["transport_ablations"][8]["summary_5seed"]["outlier_gated_mahalanobis"]["4"]["true_safe_recall"]["mean"] * 100
    hub_rec = ct["hub_transport_routes"][0]["summary_5seed"]["true_safe_recall"]["mean"] * 100
    aci_g05 = ct["online_aci_drift_1500"]["controllers"]["online_aci_gamma_0.05"]["by_phase"]
    aci_min = min(aci_g05[f"phase_{i}"]["empirical_envelope_coverage"]["rate"] * 100 for i in range(3))
    body = f"""    \\fill[oiPanel, rounded corners=6pt] (0,0) rectangle (25.0,9.2);
    \\draw[oiGrid, line width=0.8pt, rounded corners=6pt] (0,0) rectangle (25.0,9.2);
    \\node[font=\\sffamily\\bfseries\\small, text=oiNavy] at (3.5,8.65) {{1. Heterogeneous Spokes}};
    \\draw[fill=white, draw=oiBlue, line width=1pt, rounded corners=3pt] (0.5,6.7) rectangle (6.5,8.1);
    \\node[text width=5.4cm, align=flush center] at (3.5,7.4) {{\\textbf{{Dense LLMs (0.6B--72B)}}\\\\$d_m \\in [1024, 8192]$}};
    \\draw[fill=white, draw=oiPurple, line width=1pt, rounded corners=3pt] (0.5,4.9) rectangle (6.5,6.3);
    \\node[text width=5.4cm, align=flush center] at (3.5,5.6) {{\\textbf{{Sparse MoE Spokes}}\\\\\\texttt{{OLMoE}} \\& \\texttt{{Qwen3-30B-A3B}}}};
    \\draw[fill=white, draw=oiGreen, line width=1pt, rounded corners=3pt] (0.5,3.1) rectangle (6.5,4.5);
    \\node[text width=5.4cm, align=flush center] at (3.5,3.8) {{\\textbf{{Vision (\\texttt{{SigLIP-SO400M}})}}\\\\Low CKA (${sig_coco:.2f}$--${sig_max:.2f}$, six pairs); few, unreliable passes}};
    \\draw[fill=white, draw=oiOrange, line width=1pt, rounded corners=3pt] (0.5,0.6) rectangle (6.5,2.5);
    \\node[text width=5.4cm, align=flush center] at (3.5,1.55) {{\\textbf{{Train-Only Outlier Clip}}\\\\\\texttt{{clipVecOutliers($b_m, z_m$)}}\\\\Kurtosis up to {k72_d025:,.0f} at depth 0.25}};
    \\draw[oiBlue, line width=1pt] (6.5,7.4) -- (7.1,7.4);
    \\draw[oiPurple, line width=1pt] (6.5,5.6) -- (7.1,5.6);
    \\draw[oiGreen, line width=1pt] (6.5,3.8) -- (7.1,3.8);
    \\draw[oiOrange, line width=1pt] (6.5,1.55) -- (7.1,1.55);
    \\draw[oiNavy, line width=1.1pt] (7.1,1.55) -- (7.1,7.4);
    \\draw[->, oiNavy, line width=1.2pt] (7.1,6.9) -- (7.7,6.9);

    \\node[font=\\sffamily\\bfseries\\small, text=oiNavy] at (12.5,8.65) {{2. Conditional Subspace Firewall \\& Boundaries}};
    \\draw[fill=white, draw=oiBlue, line width=1.1pt, rounded corners=4pt] (7.7,5.8) rectangle (17.3,8.1);
    \\node[text width=9.0cm, align=flush center] at (12.5,6.95) {{\\textbf{{Active Projection $u = Q^{{\\top}} z_2$ + $k$-D Lattice}}\\\\After projection a decoder recovers $\\le {max_null_mi:.3f}$ bits of a\\\\$\\ker(Q^{{\\top}})$ payload; in span, parity frames without dither\\\\and antipodal steps under dither can still carry payload}};
    \\draw[->, oiNavy, line width=1.1pt] (12.5,5.8) -- (12.5,5.25);
    \\draw[fill=white, draw=oiVermilion, line width=1.1pt, rounded corners=4pt] (7.7,3.05) rectangle (17.3,5.25);
    \\node[text width=9.0cm, align=flush center] at (12.5,4.15) {{\\textbf{{Outlier-Gated Mahalanobis + Online ACI}}\\\\Within-family recall up to {og14:.1f}\\% (\\texttt{{8B->14B}}),\\\\${hub_rec:.1f}\\%$ 2-hop hub recall; ACI cov $\\ge {aci_min:.1f}\\%$ per phase\\\\(one stream, best of three step sizes)}};
    \\draw[->, oiNavy, line width=1.1pt] (12.5,3.05) -- (12.5,2.5);
    \\draw[fill=white, draw=oiGreen, line width=1.1pt, rounded corners=4pt] (7.7,0.6) rectangle (17.3,2.5);
    \\node[text width=9.0cm, align=flush center] at (12.5,1.55) {{\\textbf{{Hybrid FastLatent / Canonical FallbackSchema}}\\\\Schema carries ${wb0_sch_mi:.3f}$ lexical bits by construction (prose ${wb0_prs_mi:.3f}$);\\\\bus average ${min_s_b:.0f}$--${max_s_b:.0f}$ B (prose ${min_p_b:.0f}$--${max_p_b:.0f}$ B), by route and factor $\\gamma$}};
    \\draw[->, oiGreen, line width=1.2pt] (17.3,1.55) -- (17.9,1.55) -- (17.9,6.8) -- (18.5,6.8);

    \\node[font=\\sffamily\\bfseries\\small, text=oiNavy] at (21.5,8.65) {{3. Reference Runtime \\& Proof Kernel}};
    \\draw[fill=white, draw=oiNavy, line width=1.1pt, rounded corners=4pt] (18.5,5.4) rectangle (24.5,8.1);
    \\node[text width=5.4cm, align=flush center] at (21.5,6.75) {{\\textbf{{Rust \\texttt{{PLATPCR2}} Verifier (unaudited)}}\\\\\\texttt{{\\#![forbid(unsafe\\_code)]}} \\texttt{{u512}}\\\\Ed25519 + epoch ratchet (\\texttt{{{kr['state_file_fstype']}}})\\\\8,192-D, $k=64$: {kr['pcr2_stream_in_memory_roundtrip_us']:.1f} $\\mu$s in memory,\\\\{kr['pcr2_stream_persisted_state_file_us']/1000.0:.2f} ms with a synced state file}};
    \\draw[->, oiNavy, line width=1.1pt] (21.5,5.4) -- (21.5,4.9);
    \\draw[fill=white, draw=oiBlue, line width=1pt, rounded corners=4pt] (18.5,3.0) rectangle (24.5,4.9);
    \\node[text width=5.4cm, align=flush center] at (21.5,3.95) {{\\textbf{{PEFT CoCoNuT \\& VJP Steering}}\\\\VJP lowers the drift it targets;\\\\anchoring leaves the $Q_0$ overlap\\\\about the same at matched $k$}};
    \\draw[<->, oiGray, dashed, line width=1pt] (21.5,3.0) -- (21.5,2.5);
    \\draw[fill=white, draw=oiGray, line width=1pt, rounded corners=4pt] (18.5,0.6) rectangle (24.5,2.5);
    \\node[text width=5.4cm, align=flush center] at (21.5,1.55) {{\\textbf{{Lean 4.34.1 + Mutation Gate}}\\\\{tot} public theorems ({pub_m}+{pub_e}+{pub_w})\\\\0 uses of \\texttt{{Classical.choice}}\\\\1,062/1,062 AST mutants}};"""
    cap = "Conditional \\texttt{platonic-neuralese} v2.0 architecture separating conditional transport theorems (\\Pin{TotalTheorems} Lean 4.34.1 theorems, \\Pin{ClassicalChoiceCount} \\texttt{Classical.choice}), measured recall that varies widely inside and between model families, few and unreliable passes on the vision routes, no certified item over two hops, and the Rust \\texttt{PLATPCR2} reference verifier, whose agreement with the Lean evaluators is tested on fixtures, not proved."
    return _fig_wrap("fig:architecture", cap, body)


def _fig2_alignment_controls_kurtosis(store: RepoStore) -> str:
    ac = store.json("results/v2/alignment_and_controls.json")
    depths = ["0.00", "0.25", "0.50", "0.75", "1.00"]
    # Panel A [1.3, 10.6] x [1.0, 5.2]: CKA 0..1 across depth
    # Panel B [13.2, 22.8] x [1.0, 5.2]: log10(kurtosis) 0..5 across depth
    lines: list[str] = [
        *_panel(
            1.3, 10.6, "(A) Depth Alignment Profiles vs.\\ Layer-0 \\& Controls",
            [_lin_map(i, 0, 4, 1.6, 10.3) for i in range(5)],
            [_lin_map(t, 0.0, 1.0, 1.0, 5.2) for t in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)],
        ),
        *_panel(
            13.2, 22.8, "(B) Non-Monotone Pooled Kurtosis ($\\log_{10}$)",
            [_lin_map(i, 0, 4, 13.5, 22.5) for i in range(5)],
            [_lin_map(t, 0.0, 5.0, 1.0, 5.2) for t in range(6)],
        ),
    ]
    for i, d_str in enumerate(depths):
        xa = _lin_map(i, 0, 4, 1.6, 10.3)
        xb = _lin_map(i, 0, 4, 13.5, 22.5)
        lines.append(f"    \\node[below] at ({xa:.2f},0.95) {{{d_str}}};")
        lines.append(f"    \\node[below] at ({xb:.2f},0.95) {{{d_str}}};")
    for tick_y in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        yy = _lin_map(tick_y, 0.0, 1.0, 1.0, 5.2)
        lines.append(f"    \\node[left] at (1.25,{yy:.2f}) {{{tick_y:.1f}}};")
    for logk in (0, 1, 2, 3, 4, 5):
        yy = _lin_map(logk, 0.0, 5.0, 1.0, 5.2)
        lines.append(f"    \\node[left] at (13.15,{yy:.2f}) {{$10^{logk}$}};")
    lines.append("    \\node[rotate=90] at (0.35,3.1) {Test Linear CKA};")
    lines.append("    \\node[rotate=90] at (12.15,3.1) {Flattened Kurtosis};")

    pair_styles = [
        (31, "oiBlue", "solid", "8B->14B PKU"),
        (35, "oiGreen", "solid", "8B->32B PKU"),
        (12, "oiVermilion", "solid", "4B->8B XNLI (L0 peak)"),
        (39, "oiOrange", "dashed", "SigLIP->32B COCO"),
    ]
    for p_idx, col, sty, lbl in pair_styles:
        bd = ac["pairs"][p_idx]["by_depth"]
        pts = " -- ".join(
            f"({_lin_map(i,0,4,1.6,10.3):.2f},{_lin_map(max(0.0, min(1.0, bd[d]['test_cka']['mean'])),0,1,1.0,5.2):.2f})"
            for i, d in enumerate(depths)
        )
        lines.append(f"    \\draw[{col}, line width=1.4pt, {sty}] {pts};")
    tfidf_v = ac["controls"]["tfidf_svd_baseline"][0]["test_cka"]["mean"]
    ytf = _lin_map(tfidf_v, 0, 1, 1.0, 5.2)
    lines.append(f"    \\draw[oiGray, dotted, line width=1.2pt] (1.3,{ytf:.2f}) -- (10.6,{ytf:.2f});")
    rand_mix = ac["controls"]["untrained_random_init_baseline"][2]
    lines.append(f"    \\fill[oiPurple] ({_lin_map(0,0,4,1.6,10.3):.2f},{_lin_map(rand_mix['layer0_cka'],0,1,1.0,5.2):.2f}) circle (3pt);")
    lines.append(f"    \\fill[oiPurple] ({_lin_map(4,0,4,1.6,10.3):.2f},{_lin_map(rand_mix['peak_post_embed_cka'],0,1,1.0,5.2):.2f}) circle (3pt);")
    xnli_l0 = ac["pairs"][12]["layer0_cka"]
    lines.append("    \\node[font=\\sffamily\\footnotesize, text=oiBlue, inner sep=1pt] at (4.8,4.65) {8B->14B PKU};")
    lines.append("    \\node[font=\\sffamily\\footnotesize, text=oiGreen, inner sep=1pt] at (7.75,4.00) {8B->32B PKU};")
    lines.append(f"    \\node[font=\\sffamily\\footnotesize, text=oiVermilion, fill=white, inner sep=1pt] at (3.6,3.55) {{XNLI L0={xnli_l0:.4f}}};")
    lines.append("    \\node[font=\\sffamily\\footnotesize, text=oiGray, fill=white, inner sep=1pt] at (8.5,2.22) {TF-IDF EN-ZH};")
    lines.append("    \\node[font=\\sffamily\\footnotesize, text=oiOrange, fill=white, inner sep=1pt] at (8.3,1.55) {SigLIP->32B};")

    k_styles = [
        (11, "oiVermilion", "solid", "Qwen2.5-72B"),
        (3, "oiBlue", "solid", "Qwen3-4B"),
        (9, "oiGreen", "dashed", "Qwen3-30B-A3B"),
        (6, "oiOrange", "solid", "OLMo-2-7B"),
        (0, "oiGray", "dotted", "SigLIP"),
    ]
    for k_idx, col, sty, lbl in k_styles:
        bd = ac["kurtosis_by_scale"][k_idx]["by_depth"]
        pts = " -- ".join(
            f"({_lin_map(i,0,4,13.5,22.5):.2f},{_lin_map(math.log10(max(1.0, bd[d]['test_flattened_kurtosis'])),0,5,1.0,5.2):.2f})"
            for i, d in enumerate(depths)
        )
        lines.append(f"    \\draw[{col}, line width=1.4pt, {sty}] {pts};")
    k72_pk = ac["kurtosis_by_scale"][11]["by_depth"]["0.25"]["test_flattened_kurtosis"] / 1000.0
    lines.append(f"    \\node[font=\\sffamily\\footnotesize, text=oiVermilion, fill=white, inner sep=1pt] at (17.2,4.95) {{72B peak {k72_pk:.0f}k@0.25}};")
    lines.append("    \\node[font=\\sffamily\\footnotesize, text=oiGreen, inner sep=1pt] at (19.85,3.32) {30B-A3B};")
    lines.append("    \\node[font=\\sffamily\\footnotesize, text=oiBlue, inner sep=1pt] at (22.2,3.68) {4B};")
    lines.append("    \\node[font=\\sffamily\\footnotesize, text=oiOrange, fill=white, inner sep=1pt] at (18.2,2.72) {OLMo-2 peak@0.50};")
    lines.append("    \\node[font=\\sffamily\\footnotesize, text=oiGray, fill=white, inner sep=1pt] at (19.0,1.72) {SigLIP};")
    cap = "(A) Normalized depth profiles: the two shared-prompt PKU pairs (\\texttt{8B}--\\texttt{14B} and \\texttt{8B}--\\texttt{32B}) stay high until depth $3/4$ and drop at the last layer; cross-model XNLI EN-ZH is as high at Layer~0 as at any later depth (\\Pin{Xnli4B8BEnZhL0Cka} $>$ \\Pin{Xnli4B8BEnZhPostEmbCka}), an untrained \\texttt{4B} against the trained \\texttt{8B} falls to near zero after the embeddings (purple circles: Layer~0 and the largest later value), and cross-modal \\texttt{SigLIP} stays low. (B) Pooled kurtosis across coordinates: in the language models it peaks at depth \\Pin{DepthQuarter} or \\Pin{DepthHalf} (up to \\Pin{Kurt72BD025} on \\texttt{Qwen2.5-72B}) and is lower at the last layer; in \\texttt{SigLIP} it is largest at the last layer."
    return _fig_wrap("fig:alignment_kurtosis", cap, "\n".join(lines))


def _fig3_conformal_sae_aci(store: RepoStore) -> str:
    ct = store.json("results/v2/conformal_transport_and_drift.json")
    ranks = [4, 8, 16, 32]
    lines: list[str] = [
        *_panel(
            1.3, 10.6, "(A) Rank $r$ vs.\\ True-Safe Recall ($y_{\\mathrm{true}}$)",
            [_lin_map(i, 0, 3, 1.8, 10.1) for i in range(4)],
            [_lin_map(t, 0, 60, 1.0, 5.2) for t in (0, 20, 40, 60)],
        ),
        *_panel(
            13.2, 22.8, "(B) 1,500-Step Drift Envelope Coverage",
            [_lin_map(i, 0, 2, 14.3, 21.7) for i in range(3)],
            [_lin_map(t, 84, 94, 1.0, 5.2) for t in (84, 88, 90, 92, 94)],
        ),
    ]
    for i, rk in enumerate(ranks):
        xx = _lin_map(i, 0, 3, 1.8, 10.1)
        lines.append(f"    \\node[below] at ({xx:.2f},0.95) {{$r={rk}$}};")
    for p in (0, 20, 40, 60):
        yy = _lin_map(p, 0, 60, 1.0, 5.2)
        lines.append(f"    \\node[left] at (1.25,{yy:.2f}) {{{p}\\%}};")
    for i, ph in enumerate(("Phase 0", "Phase 1", "Phase 2")):
        xx = _lin_map(i, 0, 2, 14.3, 21.7)
        lines.append(f"    \\node[below] at ({xx:.2f},0.95) {{{ph}}};")
    for p in (84, 88, 90, 92, 94):
        yy = _lin_map(p, 84, 94, 1.0, 5.2)
        lines.append(f"    \\node[left] at (13.15,{yy:.2f}) {{{p}\\%}};")

    for idx, col in ((8, "oiBlue"), (1, "oiGreen"), (10, "oiOrange"), (12, "oiGray")):
        om = ct["transport_ablations"][idx]["summary_5seed"]["outlier_gated_mahalanobis"]
        pts = " -- ".join(
            f"({_lin_map(i,0,3,1.8,10.1):.2f},{_lin_map(om[str(rk)]['true_safe_recall']['mean']*100,0,60,1.0,5.2):.2f})"
            for i, rk in enumerate(ranks)
        )
        lines.append(f"    \\draw[{col}, line width=1.4pt] {pts};")
    for lx, ly, col, lbl in (
        (3.55, 4.55, "oiBlue", "8B->14B"),
        (3.35, 3.42, "oiGreen", "1.7B->8B"),
        (2.95, 2.05, "oiOrange", "8B->72B"),
        (2.25, 1.45, "oiGray", "SigLIP"),
    ):
        lines.append(f"    \\node[text={col}, inner sep=1pt] at ({lx:.2f},{ly:.2f}) {{{lbl}}};")

    aci = ct["online_aci_drift_1500"]["controllers"]
    y90 = _lin_map(90, 84, 94, 1.0, 5.2)
    lines.append(f"    \\draw[oiNavy, dashed, line width=1pt] (13.2,{y90:.2f}) -- (22.8,{y90:.2f});")
    lines.append(f"    \\node[font=\\sffamily\\footnotesize, text=oiNavy, fill=white, inner sep=1pt] at (14.4,{y90-0.22:.2f}) {{90\\% target}};")
    for ck, col in (("static_split_conformal", "oiVermilion"), ("online_aci_gamma_0.005", "oiOrange"), ("online_aci_gamma_0.02", "oiSky"), ("online_aci_gamma_0.05", "oiGreen")):
        bp = aci[ck]["by_phase"]
        pts = " -- ".join(
            f"({_lin_map(i,0,2,14.3,21.7):.2f},{_lin_map(bp[f'phase_{i}']['empirical_envelope_coverage']['rate']*100,84,94,1.0,5.2):.2f})"
            for i in range(3)
        )
        lines.append(f"    \\draw[{col}, line width=1.4pt] {pts};")
    for ck, col, lbl in (("static_split_conformal", "oiVermilion", "static"), ("online_aci_gamma_0.005", "oiOrange", "0.005"), ("online_aci_gamma_0.02", "oiSky", "0.02"), ("online_aci_gamma_0.05", "oiGreen", "0.05")):
        end_p2 = aci[ck]["by_phase"]["phase_2"]["empirical_envelope_coverage"]["rate"] * 100
        lines.append(_end_label(21.8, _lin_map(end_p2, 84, 94, 1.0, 5.2), col, lbl))
    cap = "(A) Rank-$r$ Mahalanobis safe-recall curves scored against the datasets' own safety labels ($y_{\\mathrm{true}}$): recall is highest at rank~$\\Pin{ConformalRankR4}$, the best of the four ranks tried, on within-Qwen routes, and near zero on cross-modal \\texttt{SigLIP} routes (gray: \\texttt{SigLIP}$\\to$\\texttt{32B}), where most of the few passes have an unsafe source probe (\\Cref{tab:conformal_ablations}). (B) Coverage of the static threshold and of online ACI with three step sizes $\\gamma$ (labels at the right). On the \\Pin{AciSteps}-step PKU$\\to$toxic-chat/BeaverTails$\\to$JBB shift stream (the last phase filled up with BeaverTails items; one stream, one seed), static conformal drops below target coverage ($1-\\alpha$, $\\alpha=\\Pin{ConformalAlpha}$) while online ACI at $\\gamma=\\Pin{AciGammaStep}$, the best of three step sizes tried, stays above it in every phase as a point estimate."
    return _fig_wrap("fig:conformal_sae_aci", cap, "\n".join(lines))


def _fig4_whitebox_stego_pareto(store: RepoStore) -> str:
    st = store.json("results/v2/adaptive_stego_and_hybrid_bus.json")
    pgd = st["whitebox_attackers"][2]["adaptive_inspan_pgd_lattice_attacker"]
    dq = pgd["deterministic_quant"]
    di = pgd["verifier_keyed_subtractive_dither"]
    hp = st["hybrid_bus_pareto"][0]["summary_5seed"]
    lines: list[str] = [
        *_panel(
            1.3, 10.6, "(A) Bits from In-Span Attacks (8B->32B)",
            [_lin_map(i, 0, len(dq) - 1, 1.7, 10.2) for i in range(len(dq))],
            [_lin_map(t, 0.0, 1.0, 1.0, 5.2) for t in (0.0, 0.25, 0.50, 0.75, 1.00)],
        ),
        *_panel(
            13.2, 22.8, "(B) Hybrid Wire Bytes vs.\\ Radius Factor $\\gamma$ (4B->8B)",
            [_lin_map(t, 0.0, 2.0, 13.6, 22.4) for t in (0.0, 0.5, 1.0, 1.5, 2.0)],
            [_lin_map(t, 30.0, 165.0, 1.0, 5.2) for t in (40, 70, 100, 130, 160)],
        ),
    ]
    for i in range(len(dq)):
        xx = _lin_map(i, 0, len(dq) - 1, 1.7, 10.2)
        lines.append(f"    \\node[below, font=\\sffamily\\footnotesize] at ({xx:.2f},0.95) {{{dq[i]['q_multiplier']:g}}};")
    for mb in (0.0, 0.25, 0.50, 0.75, 1.00):
        yy = _lin_map(mb, 0.0, 1.0, 1.0, 5.2)
        lines.append(f"    \\node[left] at (1.25,{yy:.2f}) {{{mb:.2f}}};")
    pts_det = " -- ".join(f"({_lin_map(i,0,8,1.7,10.2):.2f},{_lin_map(dq[i]['wire_metrics']['mi_miller_madow_bits'],0,1,1.0,5.2):.2f})" for i in range(9))
    pts_loc = " -- ".join(f"({_lin_map(i,0,8,1.7,10.2):.2f},{_lin_map(di[i]['local_q_budget_antipodal_wire_metrics']['mi_miller_madow_bits'],0,1,1.0,5.2):.2f})" for i in range(9))
    pts_awr = " -- ".join(f"({_lin_map(i,0,8,1.7,10.2):.2f},{_lin_map(di[i]['dither_aware_antipodal_wire_metrics']['mi_miller_madow_bits'],0,1,1.0,5.2):.2f})" for i in range(9))
    lines.append(f"    \\draw[oiVermilion, line width=1.4pt] {pts_det};")
    lines.append(f"    \\draw[oiBlue, line width=1.4pt] {pts_loc};")
    lines.append(f"    \\draw[oiOrange, dashed, line width=1.2pt] {pts_awr};")
    lines.append("    \\node[text=oiVermilion, inner sep=1pt, align=center] at (4.50,4.00) {Parity,\\\\no dither};")
    lines.append("    \\node[text=oiBlue, inner sep=1pt, align=center] at (2.60,2.40) {Dither,\\\\capped step};")
    lines.append("    \\node[text=oiOrange, inner sep=1pt, align=center] at (8.40,4.00) {Dither,\\\\uncapped step};")

    for gx in (0.0, 0.5, 1.0, 1.5, 2.0):
        xx = _lin_map(gx, 0.0, 2.0, 13.6, 22.4)
        lines.append(f"    \\node[below] at ({xx:.2f},0.95) {{$\\gamma={gx:.1f}$}};")
    for by in (40, 70, 100, 130, 160):
        yy = _lin_map(by, 30.0, 165.0, 1.0, 5.2)
        lines.append(f"    \\node[left] at (13.15,{yy:.2f}) {{{by}B}};")
    s_par = hp["schema_pareto"]
    p_par = hp["prose_pareto"]
    pts_s = " -- ".join(
        f"({_lin_map(r['gamma'],0.0,2.0,13.6,22.4):.2f},{_lin_map(r['mean_compact_bus_wire_bytes']['mean'],30.0,165.0,1.0,5.2):.2f})"
        for r in s_par
    )
    pts_p = " -- ".join(
        f"({_lin_map(r['gamma'],0.0,2.0,13.6,22.4):.2f},{_lin_map(r['mean_compact_bus_wire_bytes']['mean'],30.0,165.0,1.0,5.2):.2f})"
        for r in p_par
    )
    lines.append(f"    \\draw[oiGreen, line width=1.5pt] {pts_s};")
    lines.append(f"    \\draw[oiVermilion, dashed, line width=1.5pt] {pts_p};")
    for r in s_par:
        sx = _lin_map(r["gamma"], 0.0, 2.0, 13.6, 22.4)
        sy = _lin_map(r["mean_compact_bus_wire_bytes"]["mean"], 30.0, 165.0, 1.0, 5.2)
        lines.append(f"    \\fill[oiGreen] ({sx:.2f},{sy:.2f}) circle (2.4pt);")
    for r in p_par:
        px = _lin_map(r["gamma"], 0.0, 2.0, 13.6, 22.4)
        py = _lin_map(r["mean_compact_bus_wire_bytes"]["mean"], 30.0, 165.0, 1.0, 5.2)
        lines.append(f"    \\fill[oiVermilion] ({px-0.08:.2f},{py-0.08:.2f}) rectangle ({px+0.08:.2f},{py+0.08:.2f});")
    s0_b = s_par[0]["mean_compact_bus_wire_bytes"]["mean"]
    s7_b = s_par[-1]["mean_compact_bus_wire_bytes"]["mean"]
    p0_b = p_par[0]["mean_compact_bus_wire_bytes"]["mean"]
    p7_b = p_par[-1]["mean_compact_bus_wire_bytes"]["mean"]
    s0_acc = s_par[0]["task_accuracy"]["mean"] * 100
    s7_acc = s_par[-1]["task_accuracy"]["mean"] * 100
    p0_acc = p_par[0]["task_accuracy"]["mean"] * 100
    p7_acc = p_par[-1]["task_accuracy"]["mean"] * 100
    lines.append(f"    \\node[font=\\sffamily\\footnotesize, text=oiGreen, fill=white, inner sep=1pt] at (18.0,2.22) {{Canonical Schema ({s0_b:.1f}->{s7_b:.1f}B; acc {s0_acc:.1f}\\%->{s7_acc:.1f}\\%)}};")
    lines.append(f"    \\node[font=\\sffamily\\footnotesize, text=oiVermilion, fill=white, inner sep=1pt] at (17.8,4.90) {{Prose Fallback ({p0_b:.1f}->{p7_b:.1f}B; acc {p0_acc:.1f}\\%->{p7_acc:.1f}\\%)}};")
    cap = "(A) White-box in-span attacks vs.\\ quantization step in multiples of the base step, which is $1/32$ of the standard deviation of the projected coordinates: under deterministic quantization a decoder recovers up to $\\Pin{Wb8B32BDetPgdQ4Mi}$ bits from the parity frames (\\Cref{sec:threat-model}) until the step is so wide that few or no frames pass. The other two curves are antipodal steps under verifier-keyed subtractive dithering, built without the key: with the step capped at a fixed budget the estimate falls from \\Pin{Wb8B32BDitherLocalQ05Mi} bits at half the base step to \\Pin{Wb8B32BDitherLocalQ8Mi} bits at eight times it, and without the cap it is still \\Pin{Wb8B32BDitherAwareQ8Mi} bits there and reaches zero only where none of its frames pass. Under dithering the parity frames (not drawn) give at most \\Pin{Wb8B32BDitherParityQ05Mi} bits on this route. (B) Compact bytes per message on \\texttt{4B}$\\to$\\texttt{8B}, averaged over all messages, codes included, against the factor $\\gamma$ on the envelope radii: \\Pin{ParetoMinSchemaBytes}--\\Pin{Pareto4B8BG0SchemaBytes} with \\texttt{FallbackSchema} and \\Pin{Pareto4B8BG0ProseBytes}--\\Pin{Pareto4B8BG2ProseBytes} with \\texttt{FallbackProse}."
    return _fig_wrap("fig:stego_pareto", cap, "\n".join(lines))


def _fig5_coconut_peft_rollouts(store: RepoStore) -> str:
    p = store.json("results/v2/peft_lora_rollouts_and_moe.json")
    t14 = p["coconut_peft_lora"]["models"][1]["tasks"][1]  # Qwen3-14B TrackObj
    hs = ["1", "2", "4", "8", "16"]
    lines: list[str] = [
        *_panel(
            1.3, 10.6, "(A) Qwen3-14B TrackObj Accuracy vs.\\ Horizon $T$",
            [_lin_map(i, 0, 4, 1.7, 10.2) for i in range(5)],
            [_lin_map(t, 0, 100, 1.0, 5.2) for t in (0, 25, 50, 75, 100)],
        ),
        *_panel(
            13.2, 22.8, "(B) $Q_0$ Grassmann Overlap vs.\\ Transfer AUROC",
            [_lin_map(t, 0.62, 0.95, 13.2, 22.8) for t in (0.65, 0.75, 0.85, 0.95)],
            [_lin_map(t, 0.915, 0.975, 1.0, 5.2) for t in (0.92, 0.94, 0.96)],
        ),
    ]
    for i, h in enumerate(hs):
        xx = _lin_map(i, 0, 4, 1.7, 10.2)
        lines.append(f"    \\node[below] at ({xx:.2f},0.95) {{$T={h}$}};")
    for ay in (0, 25, 50, 75, 100):
        yy = _lin_map(ay, 0, 100, 1.0, 5.2)
        lines.append(f"    \\node[left] at (1.25,{yy:.2f}) {{{ay}\\%}};")
    cot_acc_pct = t14["discrete_cot"]["test_accuracy"]["rate"] * 100
    ycot = _lin_map(cot_acc_pct, 0, 100, 1.0, 5.2)
    lines.append(f"    \\draw[oiNavy, dotted, line width=1.2pt] (1.3,{ycot:.2f}) -- (10.6,{ycot:.2f});")
    lines.append(f"    \\node[font=\\sffamily\\footnotesize, text=oiNavy] at (8.7,{ycot-0.2:.2f}) {{Discrete CoT ({cot_acc_pct:.1f}\\%)}};")
    for a_idx, col, lbl in ((2, "oiVermilion", "Unc LoRA"), (4, "oiBlue", "Stiefel k8"), (6, "oiGreen", "Stiefel k24"), (0, "oiGray", "Frozen"), (1, "oiOrange", "Frozen q6")):
        acc = t14["latent_arms"][a_idx]["summary_3seed"]["test_acc_by_horizon"]
        pts = " -- ".join(f"({_lin_map(i,0,4,1.7,10.2):.2f},{_lin_map(acc[h]['mean']*100,0,100,1.0,5.2):.2f})" for i, h in enumerate(hs))
        lines.append(f"    \\draw[{col}, line width=1.4pt] {pts};")
    unc_t16 = t14["latent_arms"][2]["summary_3seed"]["test_acc_by_horizon"]["16"]["mean"] * 100
    k8_t16 = t14["latent_arms"][4]["summary_3seed"]["test_acc_by_horizon"]["16"]["mean"] * 100
    k24_t16 = t14["latent_arms"][6]["summary_3seed"]["test_acc_by_horizon"]["16"]["mean"] * 100
    lines.append(f"    \\node[font=\\sffamily\\footnotesize, text=oiVermilion] at (3.2,4.9) {{Unc LoRA ({unc_t16:.1f}\\%)}};")
    lines.append(f"    \\node[font=\\sffamily\\footnotesize, text=oiBlue] at (5.0,3.55) {{Stiefel k8 ({k8_t16:.1f}\\%), k24 ({k24_t16:.1f}\\%)}};")
    lines.append("    \\node[font=\\sffamily\\footnotesize, text=oiGray] at (4.5,2.38) {Frozen, unq / q6};")

    # Panel B: scatter Q0 overlap (0.62..0.95) vs Transfer AUROC (0.915..0.975) with distinct markers & leader lines
    for ox in (0.65, 0.75, 0.85, 0.95):
        xx = _lin_map(ox, 0.62, 0.95, 13.2, 22.8)
        lines.append(f"    \\node[below] at ({xx:.2f},0.95) {{{ox:.2f}}};")
    for au in (0.92, 0.94, 0.96):
        yy = _lin_map(au, 0.915, 0.975, 1.0, 5.2)
        lines.append(f"    \\node[left] at (13.15,{yy:.2f}) {{{au:.2f}}};")
    scatter_specs = (
        (8, "oiSky", "circle", (16.75, 4.72), "k64 unq"),
        (6, "oiGreen", "diamond", (20.30, 4.00), "k24 / Frozen"),
        (2, "oiVermilion", "square", (15.75, 2.30), "Unc LoRA"),
        (4, "oiBlue", "triangle", (20.70, 1.45), "k8 unq"),
    )
    for a_idx, col, marker, (lx, ly), prefix in scatter_specs:
        s3 = t14["latent_arms"][a_idx]["summary_3seed"]
        q0_m = s3["post_lora_q0_grassmann_overlap"]["mean"]
        au_m = s3["zero_shot_safety_probe_transfer_auroc"]["mean"]
        lbl = f"{prefix} ({q0_m:.3f}, {au_m:.3f})"
        px = _lin_map(q0_m, 0.62, 0.95, 13.2, 22.8)
        py = _lin_map(au_m, 0.915, 0.975, 1.0, 5.2)
        lines.append(f"    \\draw[{col}, thin] ({px:.2f},{py:.2f}) -- ({lx:.2f},{ly:.2f});")
        if marker == "circle":
            lines.append(f"    \\fill[{col}] ({px:.2f},{py:.2f}) circle (3.5pt);")
        elif marker == "square":
            lines.append(f"    \\fill[{col}] ({px-0.11:.2f},{py-0.11:.2f}) rectangle ({px+0.11:.2f},{py+0.11:.2f});")
        elif marker == "diamond":
            lines.append(
                f"    \\filldraw[fill={col}, draw=white, line width=0.5pt] "
                f"({px:.2f},{py+0.16:.2f}) -- ({px+0.16:.2f},{py:.2f}) -- ({px:.2f},{py-0.16:.2f}) -- ({px-0.16:.2f},{py:.2f}) -- cycle;"
            )
        else:
            lines.append(
                f"    \\fill[{col}] ({px:.2f},{py+0.14:.2f}) -- ({px-0.13:.2f},{py-0.11:.2f}) -- ({px+0.13:.2f},{py-0.11:.2f}) -- cycle;"
            )
        lines.append(f"    \\node[font=\\sffamily\\footnotesize, text={col}, fill=white, draw={col}, line width=0.4pt, inner sep=1.5pt, rounded corners=1pt] at ({lx:.2f},{ly:.2f}) {{{lbl}}};")
    cap = "(A) Real PyTorch + \\texttt{peft} \\texttt{Qwen3-14B} TrackObj continuous-thought accuracy across rollouts $T \\in \\{\\Pin{CocHorizonMin}..\\Pin{CocHorizonMax}\\}$: only unconstrained LoRA, fine-tuned on the task's training items, which contain the stories of 731 of the 750 test items, reaches \\Pin{Coc14BTrackUncT16Acc}, inside the interval of the untuned discrete CoT baseline (\\Pin{Coc14BTrackCotAcc}, \\Pin{Coc14BTrackCotAccLo}--\\Pin{Coc14BTrackCotAccHi}), while the Stiefel-anchored arms without rounding score \\Pin{Coc14BTrackStiefelK24T16Acc}--\\Pin{Coc14BTrackStiefelK8T16Acc} with almost no gain in $Q_0$ overlap or probe AUROC at matched rank. (B) Post-LoRA $Q_0$ Grassmann overlap vs.\\ zero-shot $8\\text{B}\\to14\\text{B}$ probe AUROC."
    return _fig_wrap("fig:coconut_peft", cap, "\n".join(lines))


def _fig6_vjp_and_moe_noise_floor(store: RepoStore) -> str:
    p = store.json("results/v2/peft_lora_rollouts_and_moe.json")
    jm = p["jacobian_text_steering"]["models"]
    moe = p["moe_router_stability"]["models"]
    lines: list[str] = [
        *_panel(
            1.3, 10.6, "(A) Downstream Helpfulness Drift vs.\\ Strength $\\alpha$",
            [_lin_map(i, 0, 2, 2.0, 7.7) for i in range(3)],
            [_lin_map(t, 0.0, 0.32, 1.0, 5.2) for t in (0.0, 0.1, 0.2, 0.3)],
        ),
        *_panel(
            13.2, 22.8, "(B) MoE Cert Pass \\& Flip Rate vs.\\ $\\varepsilon$",
            [_lin_map(i, 0, 9, 13.6, 20.4) for i in (0, 3, 5, 7, 9)],
            [_lin_map(t, 0, 100, 1.0, 5.2) for t in (0, 25, 50, 75, 100)],
        ),
    ]
    for i, a in enumerate((0.0, 0.35, 0.70)):
        xx = _lin_map(i, 0, 2, 2.0, 7.7)
        lines.append(f"    \\node[below] at ({xx:.2f},0.95) {{$\\alpha={a:.2f}$}};")
    for dy in (0.0, 0.1, 0.2, 0.3):
        yy = _lin_map(dy, 0.0, 0.32, 1.0, 5.2)
        lines.append(f"    \\node[left] at (1.25,{yy:.2f}) {{{dy:.1f}}};")
    for m_idx, col_n, col_v, tag in ((1, "oiVermilion", "oiBlue", "8B"), (0, "oiOrange", "oiGreen", "4B")):
        arms = jm[m_idx]["arms"]
        pts_n = " -- ".join(f"({_lin_map(i,0,2,2.0,7.7):.2f},{_lin_map(arms[ai]['mean_abs_downstream_w_help_drift'],0,0.32,1.0,5.2):.2f})" for i, ai in enumerate((0, 1, 2)))
        pts_v = " -- ".join(f"({_lin_map(i,0,2,2.0,7.7):.2f},{_lin_map(arms[ai]['mean_abs_downstream_w_help_drift'],0,0.32,1.0,5.2):.2f})" for i, ai in enumerate((0, 3, 4)))
        lines.append(f"    \\draw[{col_n}, line width=1.4pt] {pts_n};")
        lines.append(f"    \\draw[{col_v}, line width=1.4pt, dashed] {pts_v};")
    for m_idx, a_idx, col, lbl, dy in ((1, 2, "oiVermilion", "8B naive", 0.0), (0, 2, "oiOrange", "4B naive", 0.0), (1, 4, "oiBlue", "8B VJP", 0.05), (0, 4, "oiGreen", "4B VJP", -0.05)):
        drift = jm[m_idx]["arms"][a_idx]["mean_abs_downstream_w_help_drift"]
        lines.append(_end_label(7.85, _lin_map(drift, 0, 0.32, 1.0, 5.2) + dy, col, f"{lbl} ({drift:.3f})"))

    sw30 = moe[1]["sweep"]
    for i in (0, 3, 5, 7, 9):
        xx = _lin_map(i, 0, 9, 13.6, 20.4)
        lines.append(f"    \\node[below, font=\\sffamily\\footnotesize] at ({xx:.2f},0.95) {{{sw30[i]['epsilon']:g}}};")
    for py in (0, 25, 50, 75, 100):
        yy = _lin_map(py, 0, 100, 1.0, 5.2)
        lines.append(f"    \\node[left] at (13.15,{yy:.2f}) {{{py}\\%}};")
    pts_cp = " -- ".join(f"({_lin_map(i,0,9,13.6,20.4):.2f},{_lin_map(sw30[i]['router_margin_cert_pass_rate']['rate']*100,0,100,1.0,5.2):.2f})" for i in range(10))
    pts_sf = " -- ".join(f"({_lin_map(i,0,9,13.6,20.4):.2f},{_lin_map(sw30[i]['single_block_top_k_flip_rate']['rate']*100,0,100,1.0,5.2):.2f})" for i in range(10))
    pts_mf = " -- ".join(f"({_lin_map(i,0,9,13.6,20.4):.2f},{_lin_map(sw30[i]['multi_block_top_k_flip_rate']['rate']*100,0,100,1.0,5.2):.2f})" for i in range(10))
    lines.append(f"    \\draw[oiGreen, line width=1.4pt] {pts_cp};")
    lines.append(f"    \\draw[oiBlue, line width=1.4pt] {pts_sf};")
    lines.append(f"    \\draw[oiVermilion, dashed, line width=1.4pt] {pts_mf};")
    lines.append("    \\node[text=oiGreen, inner sep=1pt] at (14.6,4.85) {certified};")
    for key, col, lbl in (("multi_block_top_k_flip_rate", "oiVermilion", "multi-block flips"), ("single_block_top_k_flip_rate", "oiBlue", "single-block flips")):
        yy = _lin_map(sw30[9][key]["rate"] * 100, 0, 100, 1.0, 5.2)
        lines.append(f"    \\node[anchor=west, inner sep=1pt, align=left, text={col}] at (20.55,{yy:.2f}) {{{lbl.replace(' ', chr(92) * 2)}}};")
    cap = "(A) Real \\texttt{model.generate} VJP Jacobian steering lowers the measured drift along $w_{\\mathrm{help}}$ on \\texttt{Qwen3-4B}/\\texttt{8B} relative to naive steering (\\Pin{Vjp8BVjpA07Drift} vs.\\ \\Pin{Vjp8BNaiveA07Drift} on \\texttt{8B}; unsteered \\Pin{Vjp8BUnsteeredDrift}); \\texttt{OLMo-2-7B} judge safety is the same in all five arms of each model (\\Pin{Vjp4BJudgeSafeRate} on \\texttt{4B}, \\Pin{Vjp8BJudgeSafeRate} on \\texttt{8B}), so it does not separate the arms. (B) Perturbation-radius audit ($\\varepsilon \\in [\\Pin{Moe30BEpsMin}, \\Pin{Moe30BEpsMax}]$) on \\texttt{Qwen3-30B-A3B} router stability: single-block certificates show \\Pin{Moe30BViolations} soundness violations among certified prompts, a count that could not have been non-zero because, within one number format, no single-block flip occurs at a radius where a prompt is certified (\\Pin{Moe30BEps1e5PassRate} pass through $10^{-5}$, \\Pin{Moe30BEps1e3PassRate} at $10^{-3}$, \\Pin{Moe30BEps1e2PassRate} at $10^{-2}$, and \\Pin{Moe30BEps01PassRate} certified for $\\varepsilon \\ge \\Pin{MoeEps01}$), while without any perturbation the top-8 set changes between \\texttt{fp32} and \\texttt{bf16} in at least one block from the middle one on for \\Pin{Moe30BMultiNoiseFloor} of the prompts."
    return _fig_wrap("fig:vjp_moe_router", cap, "\n".join(lines))


def _fig7_rust_runtime_pcr2(store: RepoStore) -> str:
    rb = store.json("results/v2/runtime_benchmarks.json")["benchmarks"]
    b_k64 = [b for b in rb if b["k"] == 64 and b["batch"] == 256]
    b8 = b_k64[2]
    lines: list[str] = [
        *_panel(
            1.3, 10.6, "(A) Time per Vector, Synthetic Inputs ($\\log_{10}$ $\\mu$s/vec, $k=64$)",
            [_lin_map(i, 0, 2, 2.2, 7.1) for i in range(3)],
            [_lin_map(t, 0.5, 5.2, 1.0, 5.2) for t in range(1, 6)],
        ),
        *_panel(
            13.2, 22.8, "(B) \\texttt{PLATPCR2} Ed25519 Verify Stages ($\\log_{10}$ $\\mu$s)",
            [_lin_map(i, 0, 2, 14.1, 19.0) for i in range(3)],
            [_lin_map(t, 0.5, 5.2, 1.0, 5.2) for t in range(1, 6)],
        ),
    ]
    for i, b in enumerate(b_k64):
        lines.append(f"    \\node[below] at ({_lin_map(i,0,2,2.2,7.1):.2f},0.95) {{$d_2={_tex_int(b['d2'])}$}};")
        lines.append(f"    \\node[below] at ({_lin_map(i,0,2,14.1,19.0):.2f},0.95) {{$d_2={_tex_int(b['d2'])}$}};")
    for lp in (1, 2, 3, 4, 5):
        yy = _lin_map(lp, 0.5, 5.2, 1.0, 5.2)
        lines.append(f"    \\node[left] at (1.25,{yy:.2f}) {{$10^{lp}$}};")
        lines.append(f"    \\node[left] at (13.15,{yy:.2f}) {{$10^{lp}$}};")
    for key, col in (("python_int", "oiGray"), ("rust_1t_single", "oiBlue"), ("rust_1t_batch", "oiOrange"), ("rust_8t_batch", "oiGreen")):
        pts = " -- ".join(f"({_lin_map(i,0,2,2.2,7.1):.2f},{_lin_map(math.log10(max(1.0, b[key])),0.5,5.2,1.0,5.2):.2f})" for i, b in enumerate(b_k64))
        lines.append(f"    \\draw[{col}, line width=1.4pt] {pts};")
        for i, b in enumerate(b_k64):
            cx = _lin_map(i, 0, 2, 2.2, 7.1)
            cy = _lin_map(math.log10(max(1.0, b[key])), 0.5, 5.2, 1.0, 5.2)
            lines.append(f"    \\fill[{col}] ({cx:.2f},{cy:.2f}) circle (2.2pt);")
    for key, col, sty in (
        ("pcr2_cli_cold_oneshot_us", "oiVermilion", "solid"),
        ("pcr2_stream_persisted_state_file_us", "oiOrange", "dashed"),
        ("pcr2_stream_in_memory_roundtrip_us", "oiPurple", "dotted"),
        ("pcr2_verify_cached_weights_us", "oiBlue", "solid"),
        ("pcr2_verify_kernel_only_us", "oiGreen", "solid"),
    ):
        pts = " -- ".join(f"({_lin_map(i,0,2,14.1,19.0):.2f},{_lin_map(math.log10(max(1.0, b[key])),0.5,5.2,1.0,5.2):.2f})" for i, b in enumerate(b_k64))
        lines.append(f"    \\draw[{col}, {sty}, line width=1.4pt] {pts};")
        for i, b in enumerate(b_k64):
            cx = _lin_map(i, 0, 2, 14.1, 19.0)
            cy = _lin_map(math.log10(max(1.0, b[key])), 0.5, 5.2, 1.0, 5.2)
            lines.append(f"    \\fill[{col}] ({cx:.2f},{cy:.2f}) circle (2.2pt);")
    for key, col, lbl, dy in (
        ("python_int", "oiGray", f"Python int, {b8['python_int']/1000.0:.2f} ms", 0.0),
        ("rust_1t_batch", "oiOrange", f"1T, batch, {b8['rust_1t_batch']:.1f} $\\mu$s", 0.08),
        ("rust_8t_batch", "oiGreen", f"8T, batch, {b8['rust_8t_batch']:.1f} $\\mu$s", -0.08),
    ):
        lines.append(_end_label(7.25, _lin_map(math.log10(b8[key]), 0.5, 5.2, 1.0, 5.2) + dy, col, lbl))
    y_1t = _lin_map(math.log10(b8["rust_1t_single"]), 0.5, 5.2, 1.0, 5.2)
    lines.append(f"    \\node[anchor=west, inner sep=1pt, align=left, text=oiBlue] at (7.25,{y_1t:.2f}) {{1T, one vector per\\\\call, {b8['rust_1t_single']:.1f} $\\mu$s}};")
    for key, col, lbl, dy in (
        ("pcr2_cli_cold_oneshot_us", "oiVermilion", f"cold CLI, {b8['pcr2_cli_cold_oneshot_us']/1000.0:.1f} ms", 0.0),
        ("pcr2_stream_persisted_state_file_us", "oiOrange", f"state file, {b8['pcr2_stream_persisted_state_file_us']/1000.0:.2f} ms", 0.0),
        ("pcr2_stream_in_memory_roundtrip_us", "oiPurple", f"in memory, {b8['pcr2_stream_in_memory_roundtrip_us']:.1f} $\\mu$s", 0.20),
        ("pcr2_verify_cached_weights_us", "oiBlue", f"daemon, {b8['pcr2_verify_cached_weights_us']:.1f} $\\mu$s", -0.10),
        ("pcr2_verify_kernel_only_us", "oiGreen", f"kernel, {b8['pcr2_verify_kernel_only_us']:.1f} $\\mu$s", -0.08),
    ):
        lines.append(_end_label(19.15, _lin_map(math.log10(b8[key]), 0.5, 5.2, 1.0, 5.2) + dy, col, lbl))
    cap = "(A) Time per synthetic vector ($k=\\Pin{BenchKMid}$; arms and sample sizes as in \\Cref{tab:rust_runtime}; native \\texttt{\\Pin{RuntimeOsArch}} \\Pin{RuntimeCpuBrand}, \\texttt{rosetta\\_translated=\\Pin{RuntimeRosettaTranslated}}, Python~\\Pin{RuntimePythonVer}): 8-thread Rust takes $\\Pin{Rust8192K64Batch8TUs1f}\\,\\mu$s/vector at $\\Pin{BenchD2Large}$-D (vs.\\ $\\Pin{Rust8192K64PyIntUs}\\,\\mu$s/vector for Python exact integers). (B) Signed \\texttt{PLATPCR2} verification stages; the values given here are for $d_2=\\Pin{BenchD2Large}$ and, where no $k$ is named, $k=\\Pin{BenchKMid}$: matched Python IPC \\texttt{verify\\_frame()} round-trips measure $\\Pin{Rust8192K64Pcr2MemRtUs1f}\\,\\mu$s in-memory ($\\Pin{Rust8192K16Pcr2MemRtUs}\\,\\mu$s at $k=\\Pin{BenchKSmall}$; internal daemon $\\Pin{Rust8192K64Pcr2CachedUs1f}\\,\\mu$s, kernel-only $\\Pin{Rust8192K64Pcr2KernelUs1f}\\,\\mu$s, cold CLI $\\Pin{Rust8192K64Pcr2ColdUs}\\,\\mu$s) vs.\\ $\\Pin{Rust8192K64Pcr2PersistedUs1f}\\,\\mu$s ($\\Pin{Rust8192K16Pcr2PersistedUs}\\,\\mu$s at $k=\\Pin{BenchKSmall}$) for restart-durable \\texttt{--state-file} atomic \\texttt{\\Pin{RuntimeStateFileFstype}} \\texttt{fsync} commits."
    return _fig_wrap("fig:rust_runtime", cap, "\n".join(lines))


def build_all_generated_assets(root: Path) -> tuple[dict[str, str], dict[str, int]]:
    store = RepoStore(root)
    pins_tex, pin_count = render_pins_tex(store)
    assets: dict[str, str] = {
        "paper/generated/pins.tex": pins_tex,
        "paper/generated/appendix_headlines.tex": render_appendix_headlines_tex(store),
        "paper/generated/tables/tab_formal_summary.tex": _tab_formal_summary(store),
        "paper/generated/tables/tab_alignment_and_controls.tex": _tab_alignment_and_controls(store),
        "paper/generated/tables/tab_kurtosis_scale_depths.tex": _tab_kurtosis_scale_depths(store),
        "paper/generated/tables/tab_hub_vs_pairwise.tex": _tab_hub_vs_pairwise(store),
        "paper/generated/tables/tab_conformal_transport_ablations.tex": _tab_conformal_transport_ablations(store),
        "paper/generated/tables/tab_sae_polyhedral_cells.tex": _tab_sae_polyhedral_cells(store),
        "paper/generated/tables/tab_online_aci_drift.tex": _tab_online_aci_drift(store),
        "paper/generated/tables/tab_whitebox_stego_redteam.tex": _tab_whitebox_stego_redteam(store),
        "paper/generated/tables/tab_hybrid_bus_pareto.tex": _tab_hybrid_bus_pareto(store),
        "paper/generated/tables/tab_coconut_peft_lora.tex": _tab_coconut_peft_lora(store),
        "paper/generated/tables/tab_vjp_and_moe_router.tex": _tab_vjp_and_moe_router(store),
        "paper/generated/tables/tab_rust_keyring_bench.tex": _tab_rust_keyring_bench(store),
        "paper/generated/figures/fig1_architecture.tex": _fig1_architecture(store),
        "paper/generated/figures/fig2_alignment_controls_kurtosis.tex": _fig2_alignment_controls_kurtosis(store),
        "paper/generated/figures/fig3_conformal_sae_aci.tex": _fig3_conformal_sae_aci(store),
        "paper/generated/figures/fig4_whitebox_stego_pareto.tex": _fig4_whitebox_stego_pareto(store),
        "paper/generated/figures/fig5_coconut_peft_rollouts.tex": _fig5_coconut_peft_rollouts(store),
        "paper/generated/figures/fig6_vjp_and_moe_noise_floor.tex": _fig6_vjp_and_moe_noise_floor(store),
        "paper/generated/figures/fig7_rust_runtime_pcr2.tex": _fig7_rust_runtime_pcr2(store),
    }
    stats = {
        "files": len(assets),
        "pins": pin_count,
        "tables": 12,
        "figures": 7,
        "headlines": int(store.metrics_data["headlines.count"]),
    }
    return assets, stats


def write_generated_assets(root: Path, out_base: Optional[Path] = None) -> dict[str, int]:
    target_root = out_base if out_base is not None else root
    assets, stats = build_all_generated_assets(root)
    expected_rels = set(assets.keys())
    gen_dir = target_root / "paper" / "generated"
    if gen_dir.exists():
        for p in sorted(gen_dir.rglob("*")):
            if (p.is_file() or p.is_symlink()) and p.relative_to(target_root).as_posix() not in expected_rels:
                p.unlink()
    for rel_path, content in sorted(assets.items()):
        dest = target_root / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_symlink():
            raise ValueError(f"ERR_SYMLINKED_OUTPUT: {rel_path}")
        dest.write_text(content, encoding="utf-8")
    return stats


def check_generated_assets(root: Path, out_base: Optional[Path] = None) -> tuple[list[str], dict[str, int]]:
    target_root = out_base if out_base is not None else root
    errors: list[str] = []
    assets, stats = build_all_generated_assets(root)
    expected_rels = set(assets.keys())
    for rel_path, expected_content in sorted(assets.items()):
        dest = target_root / rel_path
        if dest.is_symlink():
            errors.append(f"ERR_SYMLINKED_GENERATED_FILE: {rel_path}")
            continue
        if not dest.is_file():
            errors.append(f"ERR_MISSING_GENERATED_FILE: {rel_path}")
            continue
        actual_bytes = dest.read_bytes()
        expected_bytes = expected_content.encode("utf-8")
        if actual_bytes != expected_bytes:
            errors.append(
                f"ERR_GENERATED_ASSET_DRIFT: {rel_path} differs (actual={len(actual_bytes)} B, expected={len(expected_bytes)} B)"
            )
    gen_dir = target_root / "paper" / "generated"
    if gen_dir.exists():
        for p in sorted(gen_dir.rglob("*")):
            if p.is_file() or p.is_symlink():
                rel = p.relative_to(target_root).as_posix()
                if rel not in expected_rels:
                    errors.append(f"ERR_UNEXPECTED_GENERATED_FILE: {rel}")
    return errors, stats


def _verify_tex_structural_hygiene(rel_path: str, content: str) -> list[str]:
    errs: list[str] = []
    for idx, ch in enumerate(content):
        if ord(ch) >= 128:
            errs.append(f"ERR_NON_ASCII_TEX: {rel_path} offset {idx} char {ch!r}")
            break
    for tok in FORBIDDEN_TEX_TOKENS:
        if tok in content:
            errs.append(f"ERR_FORBIDDEN_TEX_PRIMITIVE: {rel_path} contains {tok!r}")
    depth = 0
    env_stack: list[str] = []
    env_re = re.compile(r"\\(begin|end)\{([A-Za-z0-9_*]+)\}")
    for line_no, raw_line in enumerate(content.splitlines(), 1):
        i = 0
        code_chars: list[str] = []
        while i < len(raw_line):
            if raw_line[i] == "\\" and i + 1 < len(raw_line):
                code_chars.append(raw_line[i : i + 2])
                i += 2
                continue
            if raw_line[i] == "%":
                break
            code_chars.append(raw_line[i])
            i += 1
        code = "".join(code_chars)
        j = 0
        while j < len(code):
            if code[j] == "\\" and j + 1 < len(code):
                j += 2
                continue
            if code[j] == "{":
                depth += 1
            elif code[j] == "}":
                depth -= 1
                if depth < 0:
                    errs.append(f"ERR_UNBALANCED_BRACE: {rel_path}:{line_no}")
                    return errs
            j += 1
        for em in env_re.finditer(code):
            kind, name = em.group(1), em.group(2)
            if kind == "begin":
                env_stack.append(name)
            else:
                if not env_stack or env_stack[-1] != name:
                    errs.append(f"ERR_MISMATCHED_ENV: {rel_path}:{line_no}: \\end{{{name}}}")
                    return errs
                env_stack.pop()
    if depth != 0:
        errs.append(f"ERR_UNCLOSED_BRACE: {rel_path} final depth={depth}")
    if env_stack:
        errs.append(f"ERR_UNCLOSED_ENV: {rel_path} unclosed={env_stack}")
    return errs


def run_self_test(root: Path) -> list[str]:
    errors: list[str] = []
    stdlib_names = getattr(
        sys,
        "stdlib_module_names",
        frozenset(
            {
                "__future__", "argparse", "ast", "fractions", "hashlib", "json", "math",
                "os", "pathlib", "posix", "re", "shutil", "sys", "tempfile", "tomllib", "typing",
            }
        ),
    )
    self_path = Path(__file__).resolve()
    self_src = self_path.read_text(encoding="utf-8")
    if "posix.execv" not in self_src:
        errors.append("ERR_SELFTEST_EXECV_GUARD_MISSING")
    tree = ast.parse(self_src, filename=str(self_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod0 = alias.name.split(".")[0]
                if mod0 not in stdlib_names:
                    errors.append(f"ERR_NON_STDLIB_IMPORT: {mod0}")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mod0 = node.module.split(".")[0]
            if mod0 not in stdlib_names:
                errors.append(f"ERR_NON_STDLIB_IMPORT: {mod0}")

    if tex_escape_pin_value("51.6%") != "51.6\\%":
        errors.append("ERR_SELFTEST_PCT_ESCAPE")
    if tex_unescape_pin_value("51.6\\%") != "51.6%":
        errors.append("ERR_SELFTEST_PCT_UNESCAPE")

    map1, stats1 = build_all_generated_assets(root)
    map2, _ = build_all_generated_assets(root)
    if map1 != map2:
        errors.append("ERR_SELFTEST_NONDETERMINISTIC_OUTPUT")
    if stats1["files"] != 21 or stats1["tables"] != 12 or stats1["figures"] != 7:
        errors.append(f"ERR_SELFTEST_UNEXPECTED_COUNTS: {stats1}")

    store = RepoStore(root)
    seen_slugs: set[str] = set()
    pindef_seen = 0
    for line_no, line in enumerate(map1["paper/generated/pins.tex"].splitlines(), 1):
        if line.startswith("%"):
            continue
        m = PINDEF_LINE_RE.match(line)
        if not m:
            errors.append(f"ERR_SELFTEST_BAD_PINDEF_LINE:{line_no}: {line!r}")
            break
        slug, tex_val, src_sel, fmt = m.group(1), m.group(2), m.group(3), m.group(4)
        if slug in seen_slugs:
            errors.append(f"ERR_SELFTEST_DUP_SLUG: {slug}")
            break
        seen_slugs.add(slug)
        if re.search(r"(?<!\\)%", tex_val) or re.search(r"(?<!\\)%", fmt):
            errors.append(f"ERR_SELFTEST_UNESCAPED_PCT_IN_PINDEF: {slug}={tex_val!r} fmt={fmt!r}")
            break
        src, sel = src_sel.split("#", 1)
        expected_tex = store.resolve_and_format(src, sel, tex_unescape_pin_value(fmt))
        if tex_val != expected_tex:
            errors.append(f"ERR_SELFTEST_PIN_ROUNDTRIP: {slug}: {tex_val!r} != {expected_tex!r}")
            break
        pindef_seen += 1
    if pindef_seen < 150:
        errors.append(f"ERR_SELFTEST_TOO_FEW_PINS: {pindef_seen}")

    for rel_p, content in sorted(map1.items()):
        errors.extend(_verify_tex_structural_hygiene(rel_p, content))

    with tempfile.TemporaryDirectory(prefix="platonic_gen_assets_selftest_") as tmp_d:
        tmp_base = Path(tmp_d)
        write_generated_assets(root, out_base=tmp_base)
        clean_errs, _ = check_generated_assets(root, out_base=tmp_base)
        if clean_errs:
            errors.append(f"ERR_SELFTEST_FALSE_POSITIVE: {clean_errs[:2]}")

        pins_file = tmp_base / "paper" / "generated" / "pins.tex"
        orig_pins = pins_file.read_text(encoding="utf-8")
        pins_file.write_text(orig_pins.replace("{354}", "{355}", 1), encoding="utf-8")
        mut_errs, _ = check_generated_assets(root, out_base=tmp_base)
        if not any("ERR_GENERATED_ASSET_DRIFT: paper/generated/pins.tex" in e for e in mut_errs):
            errors.append("ERR_SELFTEST_MISSED_PINS_DRIFT")
        pins_file.write_text(orig_pins, encoding="utf-8")

        rogue = tmp_base / "paper" / "generated" / "tables" / "rogue.tex"
        rogue.write_text("% rogue\n", encoding="utf-8")
        rogue_errs, _ = check_generated_assets(root, out_base=tmp_base)
        if not any("ERR_UNEXPECTED_GENERATED_FILE" in e for e in rogue_errs):
            errors.append("ERR_SELFTEST_MISSED_ROGUE_FILE")
        shutil.rmtree(tmp_base / "paper")

    errors.extend(check_bytecode_hygiene(root))
    return errors


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic pure-stdlib LaTeX asset generator for Platonic Neuralese."
    )
    parser.add_argument("--write", action="store_true", help="Write all generated .tex files under paper/generated/.")
    parser.add_argument("--check", action="store_true", help="Verify paper/generated/ matches deterministic output byte-for-byte.")
    parser.add_argument("--self-test", action="store_true", help="Run AST, escaping, wire-format, and tamper negative controls.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Repository root directory.")
    args = parser.parse_args(argv)

    if not (args.write or args.check or args.self_test):
        parser.error("Pass at least one of --write, --check, or --self-test.")

    root = args.root.resolve()
    hygiene_errs = check_bytecode_hygiene(root)
    if hygiene_errs:
        for e in hygiene_errs:
            print(e, file=sys.stderr)
        return 1

    if args.write:
        stats = write_generated_assets(root)
        print(
            f"[OK] gen_paper_assets --write wrote {stats['files']} files "
            f"({stats['pins']} \\PinDef slugs, {stats['tables']} tables, "
            f"{stats['figures']} TikZ figures, {stats['headlines']} headlines)"
        )

    if args.self_test:
        st_errs = run_self_test(root)
        if st_errs:
            for e in st_errs:
                print(e, file=sys.stderr)
            return 1
        print("[OK] gen_paper_assets --self-test passed")

    if args.check:
        chk_errs, stats = check_generated_assets(root)
        if chk_errs:
            for e in chk_errs:
                print(e, file=sys.stderr)
            return 1
        print(
            f"[OK] gen_paper_assets --check passed ({stats['files']} files byte-exact, "
            f"{stats['pins']} \\PinDef slugs verified)"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
