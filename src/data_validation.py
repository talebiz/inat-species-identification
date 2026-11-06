"""Structured data-quality checks.

Each check returns the number and percentage of affected rows plus a proposed
decision. Phase 1 only reports: nothing is removed here. Decisions are applied
later, in a separate, documented cleaning step.

Row-level conditions of one table are evaluated in a single scan
(`SELECT count(*), sum(cond1), sum(cond2), ...`) to avoid repeatedly scanning the source tables.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import duckdb
import pandas as pd

from .data_loading import SCHEMAS

VALID_LICENSES = ("CC0", "CC-BY", "CC-BY-NC", "CC-BY-SA", "CC-BY-ND", "CC-BY-NC-SA", "CC-BY-NC-ND")
IMAGE_EXTENSIONS = ("jpg", "jpeg", "png")


@dataclass
class Check:
    check_id: str
    description: str
    condition: str          # SQL boolean over one row of the table
    decision: str           # proposed handling (applied later, not here)
    severity: str = "warn"  # info | warn | error


def _run_row_checks(con: duckdb.DuckDBPyConnection, table: str, checks: list[Check],
                    where: str | None = None) -> pd.DataFrame:
    sums = ",\n  ".join(f"count_if(coalesce({c.condition}, false)) AS c{i}" for i, c in enumerate(checks))
    sql = f"SELECT count(*) AS n_total,\n  {sums}\nFROM {table}" + (f" WHERE {where}" if where else "")
    row = con.execute(sql).fetchone()
    n_total = row[0]
    out = []
    for i, c in enumerate(checks):
        n = row[i + 1] or 0
        out.append({
            "table": table, "check_id": c.check_id, "description": c.description,
            "n_affected": int(n), "n_total": int(n_total),
            "pct": (100.0 * n / n_total) if n_total else float("nan"),
            "severity": c.severity, "proposed_decision": c.decision,
        })
    return pd.DataFrame(out)


def _scalar_check(con, table, check_id, description, sql, n_total, decision, severity="warn") -> dict:
    n = con.execute(sql).fetchone()[0] or 0
    return {"table": table, "check_id": check_id, "description": description, "n_affected": int(n),
            "n_total": int(n_total), "pct": (100.0 * n / n_total) if n_total else float("nan"),
            "severity": severity, "proposed_decision": decision}


def missing_value_checks(table_kind: str, cols: Iterable[str] | None = None) -> list[Check]:
    cols = list(cols or SCHEMAS[table_kind])
    decision = {
        "positional_accuracy": "Keep; treat missing as 'unknown accuracy' and flag it as a feature/filter later.",
        "anomaly_score": "Keep; informational only (an iNaturalist model score), never used as a feature or label.",
        "latitude": "Keep for image-only experiments; exclude from location-based experiments.",
        "longitude": "Keep for image-only experiments; exclude from location-based experiments.",
        "observed_on": "Keep for image-only experiments; exclude from time-based experiments.",
        "taxon_id": "Exclude from labelled data (no species label).",
        "name": "Keep; display name is optional and is never used in analysis.",
    }
    return [Check(f"missing_{c}", f"{c} is missing", f"{c} IS NULL",
                  decision.get(c, "Investigate; report only."), "info" if c in decision else "warn")
            for c in cols]


# --------------------------------------------------------------------------- observations
def observation_row_checks(snapshot_date: str) -> list[Check]:
    d = "TRY_CAST(observed_on AS DATE)"
    return missing_value_checks("observations") + [
        Check("lat_out_of_range", "latitude outside [-90, 90]", "latitude < -90 OR latitude > 90",
              "Treat coordinates as missing.", "error"),
        Check("lon_out_of_range", "longitude outside [-180, 180]", "longitude < -180 OR longitude > 180",
              "Treat coordinates as missing.", "error"),
        Check("null_island", "coordinates exactly (0, 0)", "latitude = 0 AND longitude = 0",
              "Treat coordinates as missing (typical placeholder).", "error"),
        Check("coords_missing_any", "latitude or longitude missing", "latitude IS NULL OR longitude IS NULL",
              "Exclude from location-based experiments only.", "info"),
        Check("accuracy_negative", "positional_accuracy < 0", "positional_accuracy < 0",
              "Treat accuracy as missing.", "error"),
        Check("accuracy_gt_10km", "positional_accuracy > 10 km (coarse location)", "positional_accuracy > 10000",
              "Keep; flag as coarse. Decide a threshold before location experiments.", "info"),
        Check("accuracy_gt_100km", "positional_accuracy > 100 km", "positional_accuracy > 100000",
              "Treat coordinates as unusable for location features.", "warn"),
        Check("date_missing", "observed_on missing", "observed_on IS NULL",
              "Exclude from time-based experiments only.", "info"),
        Check("date_unparseable", "observed_on present but not a valid date",
              f"observed_on IS NOT NULL AND {d} IS NULL", "Treat date as missing.", "error"),
        Check("date_in_future", f"observed_on after the snapshot ({snapshot_date})",
              f"{d} > DATE '{snapshot_date}'", "Treat date as missing.", "error"),
        Check("date_before_1900", "observed_on before 1900-01-01", f"{d} < DATE '1900-01-01'",
              "Treat date as missing (almost certainly an entry error for photographed records).", "warn"),
        Check("date_before_2000", "observed_on before 2000-01-01 (pre-digital-camera era)",
              f"{d} < DATE '2000-01-01'", "Keep; flag (scanned old photos are possible).", "info"),
        Check("grade_research", "quality_grade = research", "quality_grade = 'research'",
              "Use as the label-quality filter for train/test labels.", "info"),
        Check("grade_needs_id", "quality_grade = needs_id", "quality_grade = 'needs_id'",
              "Do not use as labels (identification not confirmed).", "info"),
        Check("grade_casual", "quality_grade = casual", "quality_grade = 'casual'",
              "Do not use as labels (captive/cultivated, missing data, or flagged).", "info"),
        Check("grade_other", "quality_grade not in {research, needs_id, casual}",
              "quality_grade NOT IN ('research', 'needs_id', 'casual')", "Investigate.", "error"),
    ]


def observation_table_checks(con, obs: str, taxa: str | None = None, observers: str | None = None,
                             species_level_col: str | None = None) -> pd.DataFrame:
    """Checks that need distinct counts or joins."""
    n = con.execute(f"SELECT count(*) FROM {obs}").fetchone()[0]
    rows = [
        _scalar_check(con, obs, "dup_observation_uuid", "rows sharing an observation_uuid with another row",
                      f"SELECT coalesce(sum(c), 0) FROM (SELECT count(*) c FROM {obs} GROUP BY observation_uuid HAVING count(*) > 1)",
                      n, "Keep one row per uuid (they are the same observation).", "error"),
        _scalar_check(con, obs, "dup_same_content", "rows identical to another row on observer, taxon, date and coordinates",
                      f"SELECT coalesce(sum(c - 1), 0) FROM (SELECT count(*) c FROM {obs} "
                      f"WHERE latitude IS NOT NULL GROUP BY observer_id, taxon_id, observed_on, latitude, longitude HAVING count(*) > 1)",
                      n, "Keep (can be several individuals), but never split them across train and test.", "warn"),
    ]
    if taxa:
        rows += [
            _scalar_check(con, obs, "taxon_not_in_taxa", "taxon_id not found in the taxa table",
                          f"SELECT count(*) FROM {obs} o LEFT JOIN {taxa} t USING (taxon_id) WHERE o.taxon_id IS NOT NULL AND t.taxon_id IS NULL",
                          n, "Exclude from labelled data.", "error"),
            _scalar_check(con, obs, "taxon_inactive", "taxon_id refers to an inactive (merged/split) taxon",
                          f"SELECT count(*) FROM {obs} o JOIN {taxa} t USING (taxon_id) WHERE NOT t.active",
                          n, "Map to the current species when the mapping is unambiguous; otherwise exclude.", "warn"),
            _scalar_check(con, obs, "taxon_coarser_than_species", "identified only above species level (genus, family, ...)",
                          f"SELECT count(*) FROM {obs} o JOIN {taxa} t USING (taxon_id) WHERE t.rank_level > 10",
                          n, "Exclude from species labels.", "info"),
            _scalar_check(con, obs, "taxon_finer_than_species", "identified below species (subspecies, variety, ...)",
                          f"SELECT count(*) FROM {obs} o JOIN {taxa} t USING (taxon_id) WHERE t.rank_level < 10",
                          n, "Roll up to the parent species.", "info"),
        ]
    if observers:
        rows.append(_scalar_check(
            con, obs, "observer_not_in_observers", "observer_id not found in the observers table",
            f"SELECT count(*) FROM {obs} o LEFT JOIN {observers} u USING (observer_id) WHERE o.observer_id IS NOT NULL AND u.observer_id IS NULL",
            n, "Keep; observer id is still usable as a grouping key.", "warn"))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- photos
def photo_row_checks(min_side: int = 500) -> list[Check]:
    lic = ", ".join(f"'{x}'" for x in VALID_LICENSES)
    ext = ", ".join(f"'{x}'" for x in IMAGE_EXTENSIONS)
    return missing_value_checks("photos") + [
        Check("dims_nonpositive", "width or height <= 0", "width <= 0 OR height <= 0", "Exclude photo.", "error"),
        Check("dims_missing", "width or height missing", "width IS NULL OR height IS NULL",
              "Check the downloaded file; keep only if it decodes.", "warn"),
        Check(f"max_side_lt_{min_side}", f"longest side < {min_side} px (original is smaller than 'medium')",
              f"greatest(width, height) < {min_side}", "Keep; flag (upsampling needed). Revisit if many.", "info"),
        Check("max_side_lt_224", "longest side < 224 px (too small for typical CNN input)",
              "greatest(width, height) < 224", "Exclude from image experiments.", "warn"),
        Check("aspect_gt_3", "aspect ratio > 3:1 (panoramas, strips)",
              "greatest(width, height) > 3 * least(width, height)", "Keep; flag (cropping may cut the subject).", "info"),
        Check("ext_not_image", f"extension not in {IMAGE_EXTENSIONS}", f"lower(extension) NOT IN ({ext})",
              "Exclude photo.", "error"),
        Check("license_unknown", "license missing or not a Creative Commons code", f"license IS NULL OR license NOT IN ({lic})",
              "Exclude photo (no usable license).", "error"),
        Check("license_nd", "license forbids derivatives (CC-BY-ND, CC-BY-NC-ND)", "license LIKE '%ND%'",
              "Usable for analysis/training; never publish resized, cropped or augmented copies.", "warn"),
        Check("license_sa", "license is share-alike (CC-BY-SA, CC-BY-NC-SA)", "license LIKE '%SA%'",
              "If a modified image is published, it must carry the same license.", "info"),
        Check("license_noncommercial", "license is non-commercial (NC)", "license LIKE '%NC%'",
              "Usable for this academic, non-commercial project; must not be used commercially.", "info"),
        Check("license_requires_attribution", "license requires attribution (any CC-BY*)", "license LIKE 'CC-BY%'",
              "Keep attribution (observer + license + photo URL) for every image we show or redistribute.", "info"),
    ]


def photo_table_checks(con, photos: str, obs: str | None = None) -> pd.DataFrame:
    n = con.execute(f"SELECT count(*) FROM {photos}").fetchone()[0]
    rows = [
        _scalar_check(con, photos, "dup_photo_id", "rows sharing a photo_id with another row",
                      f"SELECT coalesce(sum(c), 0) FROM (SELECT count(*) c FROM {photos} GROUP BY photo_id HAVING count(*) > 1)",
                      n, "Investigate: the same photo can be attached to several observations.", "warn"),
        _scalar_check(con, photos, "dup_position_in_obs", "two photos with the same position in one observation",
                      f"SELECT coalesce(sum(c), 0) FROM (SELECT count(*) c FROM {photos} GROUP BY observation_uuid, position HAVING count(*) > 1)",
                      n, "Keep; position is only used to pick a 'first' photo.", "info"),
    ]
    if obs:
        rows += [
            _scalar_check(con, photos, "photo_without_observation", "photo whose observation_uuid is not in the observation table",
                          f"SELECT count(*) FROM {photos} p ANTI JOIN {obs} o USING (observation_uuid)",
                          n, "Exclude (no label, place or date).", "warn"),
            _scalar_check(con, photos, "observer_mismatch", "photo observer_id differs from its observation's observer_id",
                          f"SELECT count(*) FROM {photos} p JOIN {obs} o USING (observation_uuid) WHERE p.observer_id <> o.observer_id",
                          n, "Use the observation's observer for grouping.", "warn"),
        ]
    return pd.DataFrame(rows)


def observations_without_photos(con, obs: str, photos: str) -> dict:
    n = con.execute(f"SELECT count(*) FROM {obs}").fetchone()[0]
    return _scalar_check(con, obs, "observation_without_photo", "observation with no row in the photo table",
                         f"SELECT count(*) FROM {obs} o ANTI JOIN {photos} p USING (observation_uuid)",
                         n, "Exclude from image experiments; keep for metadata-only analysis.", "warn")


# --------------------------------------------------------------------------- small tables
def taxa_checks(con, taxa: str) -> pd.DataFrame:
    n = con.execute(f"SELECT count(*) FROM {taxa}").fetchone()[0]
    row = _run_row_checks(con, taxa, missing_value_checks("taxa") + [
        Check("inactive", "inactive taxon (merged, split or deprecated)", "NOT active",
              "Keep the table; map observations of inactive taxa where possible.", "info"),
        Check("rank_level_missing", "rank_level missing", "rank_level IS NULL", "Investigate.", "warn"),
    ])
    rows = [
        _scalar_check(con, taxa, "dup_taxon_id", "rows sharing a taxon_id", f"SELECT coalesce(sum(c), 0) FROM (SELECT count(*) c FROM {taxa} GROUP BY taxon_id HAVING count(*) > 1)",
                      n, "Investigate.", "error"),
        _scalar_check(con, taxa, "dup_active_species_name", "active species sharing a scientific name with another active species",
                      f"SELECT coalesce(sum(c), 0) FROM (SELECT count(*) c FROM {taxa} WHERE active AND rank = 'species' GROUP BY name HAVING count(*) > 1)",
                      n, "Always identify species by taxon_id, never by name.", "warn"),
    ]
    return pd.concat([row, pd.DataFrame(rows)], ignore_index=True)


def observer_checks(con, observers: str) -> pd.DataFrame:
    n = con.execute(f"SELECT count(*) FROM {observers}").fetchone()[0]
    row = _run_row_checks(con, observers, missing_value_checks("observers"))
    dup = _scalar_check(con, observers, "dup_observer_id", "rows sharing an observer_id",
                        f"SELECT coalesce(sum(c), 0) FROM (SELECT count(*) c FROM {observers} GROUP BY observer_id HAVING count(*) > 1)",
                        n, "Investigate.", "error")
    return pd.concat([row, pd.DataFrame([dup])], ignore_index=True)


def run_row_checks(con, table: str, checks: list[Check], where: str | None = None) -> pd.DataFrame:
    return _run_row_checks(con, table, checks, where)


# --------------------------------------------------------------------------- image files
def check_image_file(path) -> dict:
    """Open an image and report whether it decodes, its real size and format."""
    from PIL import Image, UnidentifiedImageError

    out = {"path": str(path), "ok": False, "format": None, "width": None, "height": None, "mode": None, "error": None}
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
            out.update(ok=True, format=im.format, width=im.width, height=im.height, mode=im.mode)
    except (UnidentifiedImageError, OSError, SyntaxError) as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out
