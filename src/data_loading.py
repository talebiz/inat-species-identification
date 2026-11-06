"""Bounded downloads of a frozen public export; no API or full snapshot scan."""
from pathlib import Path
import gzip
import hashlib
import json
import zlib
import duckdb
import requests

SCHEMAS: dict[str, dict[str, str]] = {
    "observations": {
        "observation_uuid": "VARCHAR",
        "observer_id": "BIGINT",
        "latitude": "DOUBLE",
        "longitude": "DOUBLE",
        "positional_accuracy": "DOUBLE",
        "taxon_id": "BIGINT",
        "quality_grade": "VARCHAR",
        # Kept as text so that malformed dates can be counted instead of silently dropped.
        "observed_on": "VARCHAR",
        "anomaly_score": "DOUBLE",
    },
    "photos": {
        "photo_uuid": "VARCHAR",
        "photo_id": "BIGINT",
        "observation_uuid": "VARCHAR",
        "observer_id": "BIGINT",
        "extension": "VARCHAR",
        "license": "VARCHAR",
        "width": "INTEGER",
        "height": "INTEGER",
        "position": "INTEGER",
    },
    "taxa": {
        "taxon_id": "BIGINT",
        "ancestry": "VARCHAR",
        "rank_level": "DOUBLE",
        "rank": "VARCHAR",
        "name": "VARCHAR",
        "active": "BOOLEAN",
    },
    "observers": {
        "observer_id": "BIGINT",
        "login": "VARCHAR",
        "name": "VARCHAR",
    },
}


def file_sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def decode_prefix(body):
    """Keep complete TSV rows from an intentionally truncated gzip stream."""
    text = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(body)
    end = text.rfind(b"\n")
    if end < 0:
        raise ValueError("No complete TSV header in prefix")
    return text[:end + 1]


def download_source(cfg, table, raw_dir):
    spec = cfg["source"]["tables"][table]
    dest = Path(raw_dir) / (table + ".tsv.gz")
    if dest.exists():
        with gzip.open(dest, "rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != spec["tsv_sha256"]:
            raise ValueError(f"Source checksum mismatch: {dest}")
        return dest
    limit = spec.get("prefix_bytes", spec["size_bytes"])
    headers = {"If-Match": '"' + spec["etag"] + '"'}
    if "prefix_bytes" in spec:
        headers["Range"] = f"bytes=0-{limit-1}"
    url = cfg["source"]["bucket_url"] + "/" + spec["key"]
    with requests.get(url, headers=headers, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        expected_status = 206 if "prefix_bytes" in spec else 200
        if response.status_code != expected_status:
            raise ValueError("Server did not honour the bounded request")
        if response.headers.get("ETag", "").strip('"') != spec["etag"]:
            raise ValueError("Snapshot changed; do not substitute another export")
        body = response.raw.read(limit + 1, decode_content=False)
    if len(body) != limit:
        raise ValueError("Unexpected source length")
    text = decode_prefix(body) if "prefix_bytes" in spec else gzip.decompress(body)
    if hashlib.sha256(text).hexdigest() != spec["tsv_sha256"]:
        raise ValueError("Downloaded data checksum mismatch")
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(".part")
    partial.write_bytes(gzip.compress(text, mtime=0))
    partial.replace(dest)
    return dest


def read_tsv_sql(path: str | Path, table: str, rejects_prefix: str | None = None) -> str:
    """SQL expression that reads one table with its fixed schema.

    Quoting is disabled because the export is plain TSV (names may contain quotes).
    With `rejects_prefix`, rows that do not fit the schema are stored in
    `<prefix>_errors` instead of failing the whole read.
    """
    cols = ", ".join(f"'{k}': '{v}'" for k, v in SCHEMAS[table].items())
    opts = [f"'{Path(path).as_posix()}'", "delim='\\t'", "header=true", "quote=''", "escape=''",
            f"columns={{{cols}}}", "auto_detect=false"]
    if rejects_prefix:
        opts += ["ignore_errors=true", "store_rejects=true",
                 f"rejects_table='{rejects_prefix}_errors'", f"rejects_scan='{rejects_prefix}_scans'"]
    return f"read_csv({', '.join(opts)})"


def load_table(con: duckdb.DuckDBPyConnection, path: str | Path, table: str, name: str | None = None,
               materialize: bool = True) -> str:
    """Create a DuckDB table (or view) from a raw TSV file and return its name."""
    name = name or table
    kind = "TABLE" if materialize else "VIEW"
    con.execute(f"CREATE OR REPLACE {kind} {name} AS SELECT * FROM {read_tsv_sql(path, table, rejects_prefix=name)}")
    return name


def rejected_rows(con: duckdb.DuckDBPyConnection, name: str) -> int:
    try:
        return con.execute(f"SELECT count(DISTINCT line) FROM {name}_errors").fetchone()[0]
    except duckdb.Error:
        return 0
