"""Taxonomy helpers and distribution summaries.

These helpers derive species labels and audit sampling concentration.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# iNaturalist rank levels (smaller = finer). 10 = species.
RANK_SPECIES = 10.0

# Top-level groups used to describe the whole dataset ("iconic taxa" on iNaturalist).
ICONIC_TAXA = {
    3: "Aves", 47126: "Plantae", 47158: "Insecta", 47170: "Fungi", 26036: "Reptilia",
    20978: "Amphibia", 40151: "Mammalia", 47178: "Actinopterygii", 47115: "Mollusca",
    47119: "Arachnida", 47686: "Protozoa", 48222: "Chromista", 1: "Animalia",
}


# --------------------------------------------------------------------------- taxonomy
def split_ancestry(ancestry: str | float | None) -> list[int]:
    if not isinstance(ancestry, str) or not ancestry:
        return []
    return [int(x) for x in ancestry.split("/") if x]


def descendant_sql(ancestry_col: str, taxon_id: int, id_col: str = "taxon_id") -> str:
    """SQL condition: the row is `taxon_id` itself or one of its descendants."""
    return f"(({id_col} = {taxon_id}) OR (('/' || {ancestry_col} || '/') LIKE '%/{taxon_id}/%'))"


def add_lineage(taxa: pd.DataFrame) -> pd.DataFrame:
    """Add species_id (the species a taxon belongs to) and the iconic group of every taxon.

    - species and finer ranks (subspecies, variety, ...) get the species ancestor;
    - coarser ranks (genus, family, ...) get NaN: those observations are not
      identified to species and cannot be used as species labels.
    """
    t = taxa.copy()
    rank_of = dict(zip(t.taxon_id, t["rank"]))
    lineages = t.ancestry.map(split_ancestry)

    def species_of(tid: int, rank_level: float, lineage: list[int]) -> float:
        # Hybrids share rank_level 10 with species but are not species: they get NaN.
        if rank_of.get(tid) == "species":
            return tid
        if rank_level < RANK_SPECIES:
            for anc in reversed(lineage):
                if rank_of.get(anc) == "species":
                    return anc
        return np.nan

    t["species_id"] = [species_of(a, b, c) for a, b, c in zip(t.taxon_id, t.rank_level, lineages)]

    order = [3, 47126, 47158, 47170, 26036, 20978, 40151, 47178, 47115, 47119, 47686, 48222]

    def iconic_of(tid: int, lineage: list[int]) -> str:
        full = set(lineage) | {tid}
        for k in order:
            if k in full:
                return ICONIC_TAXA[k]
        if 1 in full:
            return "Other animals"
        return "Other / unknown"

    t["iconic_group"] = [iconic_of(a, c) for a, c in zip(t.taxon_id, lineages)]
    t["depth"] = lineages.map(len)
    return t


def lineage_problems(taxa: pd.DataFrame) -> pd.DataFrame:
    """One row per taxon whose ancestry is inconsistent with the rest of the table."""
    ids = set(taxa.taxon_id)
    level = dict(zip(taxa.taxon_id, taxa.rank_level))
    rows = []
    for tid, anc, lvl in zip(taxa.taxon_id, taxa.ancestry, taxa.rank_level):
        lineage = split_ancestry(anc)
        missing = [a for a in lineage if a not in ids]
        if missing:
            rows.append((tid, "ancestor_missing_from_table", len(missing)))
        if lineage and lineage[0] != 48460:  # 48460 = "Life", the root
            rows.append((tid, "root_is_not_life", 1))
        parent = lineage[-1] if lineage else None
        if parent in level and pd.notna(lvl) and pd.notna(level[parent]) and level[parent] <= lvl:
            rows.append((tid, "parent_rank_not_coarser", 1))
        if tid in lineage:
            rows.append((tid, "taxon_in_own_ancestry", 1))
    return pd.DataFrame(rows, columns=["taxon_id", "problem", "n"])


# --------------------------------------------------------------------------- grid cells
def cell_sql(lat: str = "latitude", lon: str = "longitude", deg: float = 1.0) -> tuple[str, str]:
    """SQL expressions for the south-west corner of the grid cell of a point."""
    return (f"CAST(floor({lat} / {deg}) * {deg} AS DOUBLE)", f"CAST(floor({lon} / {deg}) * {deg} AS DOUBLE)")


# --------------------------------------------------------------------------- misc
def concentration(counts: Iterable[float]) -> dict[str, float]:
    """Concentration of a count distribution: Gini, top-1%/10% share, effective number."""
    x = np.sort(np.asarray(list(counts), dtype=float))[::-1]
    x = x[x > 0]
    if x.size == 0:
        return {"n": 0, "gini": np.nan, "top1pct_share": np.nan, "top10pct_share": np.nan, "effective_n": np.nan}
    total = x.sum()
    n = x.size
    asc = x[::-1]
    gini = (2 * np.arange(1, n + 1) - n - 1).dot(asc) / (n * total)
    p = x / total
    return {
        "n": int(n),
        "gini": float(gini),
        "top1pct_share": float(x[: max(1, int(np.ceil(n * 0.01)))].sum() / total),
        "top10pct_share": float(x[: max(1, int(np.ceil(n * 0.10)))].sum() / total),
        "effective_n": float(1.0 / (p ** 2).sum()),  # inverse Simpson index
    }
