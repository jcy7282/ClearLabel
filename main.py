#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
main.py

Build a unique ingredient list from a filtered slice and populate
Open Beauty Facts lookups (cached). This file prepares inputs for the
AI step but does not call the AI.

Why separate from the AI file:
- Clear pipeline stages (extract/enrich vs. evaluate).
- Easier to debug and demonstrate each stage independently.
"""

from __future__ import annotations

import argparse
import ast
import logging
import os
import re
from pathlib import Path
from typing import List, Set

import pandas as pd

# Keep your existing helper imports if you split these out.
# from helpers import parse_ingredient_list, normalize_inci, ...

LOGGER = logging.getLogger("clearlabel.main")

RAW_DIR = "data/raw"
ENR_DIR = "data/enriched"
PRODUCTS_RAW_CSV = os.path.join(RAW_DIR, "product_info.csv")
UNIQUE_CSV = os.path.join(ENR_DIR, "unique_ingredients.csv")
OBF_ING_CSV = os.path.join(ENR_DIR, "obf_ingredients.csv")


def _setup_logging(verbose: bool) -> None:
    """Configure logging once per run.

    Why: predictable, quiet defaults with the option to debug quickly.
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(levelname)s:%(name)s:%(message)s",
    )


def parse_ingredient_list(raw) -> List[str]:
    """Tolerant list/CSV parser; see deepseek_enrichment for rationale."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return []
    s = str(raw).strip()
    try:
        val = ast.literal_eval(s.replace("\\", "\\\\"))
        if isinstance(val, list):
            return [
                str(x).replace("\n", " ").strip()
                for x in val
                if str(x).strip()
            ]
    except Exception:
        pass
    return [p.strip() for p in s.replace("\n", " ").split(",") if p.strip()]


PAREN_RE = re.compile(r"\s*\([^)]*\)")
PCT_RE = re.compile(r"\b\d+\s*%")
ZW_RE = re.compile(r"[\u200b-\u200d]")


def normalize_inci(name: str) -> str:
    """Normalize ingredient strings (see enrichment file for why)."""
    n = PAREN_RE.sub("", str(name))
    n = PCT_RE.sub("", n)
    n = ZW_RE.sub("", n)
    n = re.sub(r"\s+", " ", n).strip().lower()
    return n


# ----------------------------- Core Steps -----------------------------------
def filter_products(
    df: pd.DataFrame,
    primary: str | None,
    secondary: str | None,
    tertiary: str | None,
    brand: str | None,
) -> pd.DataFrame:
    """Apply user filters to reduce scope and runtime."""
    if primary:
        df = df[
            df["primary_category"].str.contains(primary, case=False, na=False)
        ]
    if secondary:
        df = df[
            df["secondary_category"].str.contains(
                secondary, case=False, na=False
            )
        ]
    if tertiary:
        df = df[
            df["tertiary_category"].str.contains(
                tertiary, case=False, na=False
            )
        ]
    if brand:
        df = df[df["brand_name"].str.contains(brand, case=False, na=False)]
    return df


def build_unique_ingredients(df: pd.DataFrame) -> List[str]:
    """Return a de-duplicated list of normalized ingredients."""
    uniq: Set[str] = set()
    for _, r in df.iterrows():
        for ing in parse_ingredient_list(r.get("ingredients")):
            norm = normalize_inci(ing)
            if norm:
                uniq.add(norm)
    return sorted(uniq)


def main() -> None:
    """CLI entry point: create unique ingredient CSV; fill OBF cache."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", type=str, default=None)
    ap.add_argument("--secondary", type=str, default=None)
    ap.add_argument("--tertiary", type=str, default=None)
    ap.add_argument("--brand", type=str, default=None)
    ap.add_argument("--max-products", type=int, default=None)
    ap.add_argument(
        "--per-product-complete",
        action="store_true",
        help="Gather ingredients from the filtered slice only.",
    )
    ap.add_argument(
        "--sleep",
        type=float,
        default=0.2,
        help="Delay between OBF requests (if you call OBF here).",
    )
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    _setup_logging(args.verbose)

    if not os.path.exists(PRODUCTS_RAW_CSV):
        raise FileNotFoundError(f"Missing {PRODUCTS_RAW_CSV}")

    df = pd.read_csv(PRODUCTS_RAW_CSV)
    df = filter_products(
        df, args.primary, args.secondary, args.tertiary, args.brand
    )

    if args.max_products:
        df = df.head(args.max_products).copy()
        LOGGER.info("Limiting to %d products.", len(df))

    Path(ENR_DIR).mkdir(parents=True, exist_ok=True)

    uniq = build_unique_ingredients(df)
    pd.DataFrame({"ingredient": uniq}).to_csv(UNIQUE_CSV, index=False)
    LOGGER.info(
        "Unique normalized ingredients: %d → %s", len(uniq), UNIQUE_CSV
    )

    # NOTE: Your existing OBF population logic can remain here if desired.
    # We keep it out by default because deepseek_enrichment.py can do
    # OBF "on the fly" for the slice, which is faster for demos.


if __name__ == "__main__":
    main()
