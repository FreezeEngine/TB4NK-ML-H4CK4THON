#!/usr/bin/env python3
"""Benchmark a projected ZIP-to-month/category ETL on Linux; emit aggregates only."""

import argparse
import hashlib
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from zipfile import ZipFile

if __package__:
    from .profile_data import Archive
else:
    from profile_data import Archive


TX_DTYPES = {
    "user_id": "int64", "ts": "string[python]", "category_id": "int64",
    "amount_rub": "float64", "cashback_rub": "float64", "error": "string[python]",
}
KEYS = ["user_id", "month", "category_id"]
START, END = date(2024, 1, 1), date(2025, 10, 1)
DAYS = frozenset((START + timedelta(days=i)).isoformat() for i in range((END - START).days))


def read_csv(stream, **kwargs):
    import pandas as pd

    return pd.read_csv(stream, sep=";", keep_default_na=False, **kwargs)


def dimensions(archive):
    with archive.text("categories.csv") as stream:
        categories = read_csv(stream, usecols=["category_id", "eligible"])
    with archive.text("offers_log.csv") as stream:
        offers = read_csv(stream, usecols=KEYS, dtype={"month": "string[python]"})
    if categories.category_id.duplicated().any() or offers.duplicated(KEYS).any():
        raise ValueError("Duplicate category or offer key")
    if not categories.eligible.isin([0, 1]).all():
        raise ValueError("Expected binary category eligibility")
    return categories.set_index("category_id").eligible, offers.assign(logged_offer=True)


def cents(series):
    import numpy as np

    raw = series.fillna(0).to_numpy() * 100
    rounded = np.rint(raw)
    if not np.all(np.isfinite(raw) & (np.abs(raw - rounded) <= 1e-5) & (np.abs(raw) <= 1e12)):
        raise ValueError("Expected finite amounts representable in kopecks (<= 10 billion RUB per row)")
    return rounded.astype("int64")


def clean(tx, eligibility, offers):
    import pandas as pd

    amount_missing, cashback_missing = tx.amount_rub.isna(), tx.cashback_rub.isna()
    amount, cashback = cents(tx.amount_rub), cents(tx.cashback_rub)
    positive, refund, zero = amount > 0, amount < 0, (amount == 0) & ~amount_missing
    flagged, paid = tx.error.str.strip().ne(""), cashback != 0
    valid_time = tx.ts.str.slice(0, 10).isin(DAYS) & tx.ts.str.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2} (?:[01][0-9]|2[0-3]):[0-5][0-9]"
    )
    category = tx.category_id.map(eligibility)
    known, eligible = category.notna(), category.eq(1)
    usable = valid_time & known
    month = tx.ts.str.slice(0, 7)
    rows = pd.DataFrame({
        "user_id": tx.user_id, "month": month, "category_id": tx.category_id,
        "rows": 1, "positive_rows": positive, "refund_rows": refund, "zero_rows": zero,
        "amount_missing": amount_missing, "cashback_missing": cashback_missing,
        "flagged_rows": flagged, "flagged_positive_rows": positive & flagged,
        "clean_positive_rows": positive & ~flagged,
        "positive_cents": amount.clip(min=0),
        "clean_positive_cents": amount.clip(min=0) * ~flagged,
        "refund_cents": -amount.clip(max=0), "cashback_cents": cashback,
        "nonzero_cashback_rows": paid, "flagged_nonzero_cashback_rows": flagged & paid,
        "refund_nonzero_cashback_rows": refund & paid,
        "eligible_positive_2024_rows": eligible & positive & month.lt("2025-01"),
        "eligible_positive_2024_cents": amount.clip(min=0) * eligible * month.lt("2025-01"),
    })
    # Left lookup only: logged offers are assignments, not evidence of spending or cashback.
    rows = rows.loc[usable].merge(offers, how="left", on=KEYS, sort=False, validate="many_to_one")
    logged = rows.pop("logged_offer").notna()
    rows["logged_offer_rows"] = logged
    rows["nonzero_cashback_2024_rows"] = rows.nonzero_cashback_rows & rows.month.lt("2025-01")
    rows["nonzero_cashback_2025_logged_rows"] = rows.nonzero_cashback_rows & rows.month.ge("2025-01") & logged
    rows["nonzero_cashback_2025_unlogged_rows"] = rows.nonzero_cashback_rows & rows.month.ge("2025-01") & ~logged
    quality = Counter({
        "source_rows": len(tx), "timestamp_in_window_rows": int(valid_time.sum()),
        "known_category_rows": int(known.sum()), "aggregate_input_rows": int(usable.sum()),
        "invalid_timestamp_and_unknown_category_rows": int((~valid_time & ~known).sum()),
        "eligible_aggregate_input_rows": int((usable & eligible).sum()),
    })
    return rows.drop(columns="user_id"), quality


def scan(path, chunk_size):
    import pandas  # Preload before starting the ETL clock; RSS still includes imports.

    groups, quality, phases = {}, Counter(), Counter()
    started, cpu_start = time.perf_counter(), time.process_time()
    with ZipFile(path) as zip_file:
        archive = Archive(zip_file)
        (info,) = archive.members["transactions.csv"]
        eligibility, offers = dimensions(archive)
        source = {
            "transactions_compressed_bytes": info.compress_size,
            "transactions_uncompressed_bytes": info.file_size,
            "categories_rows": len(eligibility), "eligible_categories": int(eligibility.sum()),
            "offers_log_rows": len(offers),
        }
        phases["open_and_dimensions"] = time.perf_counter() - started
        with archive.text("transactions.csv") as stream, read_csv(
            stream, usecols=list(TX_DTYPES), dtype=TX_DTYPES, chunksize=chunk_size,
            na_values={"amount_rub": [""], "cashback_rub": [""]},
        ) as reader:
            chunks = 0
            while True:
                mark = time.perf_counter()
                tx = next(reader, None)
                phases["read_decompress_parse"] += time.perf_counter() - mark
                if tx is None:
                    break
                chunks += 1
                mark = time.perf_counter()
                rows, counts = clean(tx, eligibility, offers)
                quality.update(counts)
                phases["clean_and_lookup"] += time.perf_counter() - mark
                mark = time.perf_counter()
                batch = rows.groupby(["month", "category_id"], sort=False).sum()
                for (month, cat), *values in batch.itertuples(index=True, name=None):
                    groups.setdefault((month, int(cat)), Counter()).update(
                        {name: int(value) for name, value in zip(batch.columns, values)}
                    )
                phases["group_and_reduce"] += time.perf_counter() - mark
                del tx, rows, batch
    # Canonical checksum of every aggregate cell, not just grand totals.
    totals = Counter()
    for counts in groups.values():
        totals.update(counts)
    cells = [[month, category, counts] for (month, category), counts in sorted(groups.items())]
    digest = hashlib.sha256(json.dumps(cells, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    totals["net_cents"] = totals["positive_cents"] - totals["refund_cents"]
    return {
        "result": {"quality": dict(quality), "source": source, "totals": dict(totals),
                   "month_category_groups": len(groups), "group_output_sha256": digest},
        "sample": {"wall_s": time.perf_counter() - started, "cpu_s": time.process_time() - cpu_start,
                   "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   "chunks": chunks, "phase_wall_s": dict(phases)},
    }


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def benchmark(path, sizes, repeats):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", ARROW_NUM_THREADS="1")
    runs = []
    reference = None
    checksum = None
    schedule = [(sizes[0], "first_uncontrolled")] + [
        (size, "primed_warm") for i in range(repeats) for size in (sizes if i % 2 == 0 else sizes[::-1])
    ]
    for size, cache in schedule:
        if cache == "primed_warm":
            digest = file_hash(path)  # Sequential read of compressed ZIP, outside timed worker.
            if checksum is not None and digest != checksum:
                raise ValueError("Archive changed during benchmark")
            checksum = digest
        run = subprocess.run(
            [sys.executable, __file__, str(path), "--worker", str(size)],
            env=env, check=True, capture_output=True, text=True,
        )
        data = json.loads(run.stdout)
        if reference is None:
            reference = data["result"]
        elif data["result"] != reference:
            raise ValueError("Aggregate output changed between runs")
        runs.append({"chunk_size": size, "cache": cache, **data["sample"],
                     "group_output_sha256": data["result"]["group_output_sha256"]})
    warm_summary = {}
    for size in sizes:
        relevant = [r for r in runs if r["cache"] == "primed_warm" and r["chunk_size"] == size]
        warm_summary[str(size)] = {
            key: {"min": min(values), "median": statistics.median(values), "max": max(values)}
            for key in ("wall_s", "cpu_s", "peak_rss_kib") if (values := [r[key] for r in relevant])
        }
    import numpy as np
    import pandas as pd

    return {"archive_sha256": checksum, "archive_bytes": path.stat().st_size,
            "environment": {"python": platform.python_version(), "numpy": np.__version__,
                            "pandas": pd.__version__, "os": platform.freedesktop_os_release()["PRETTY_NAME"],
                            "kernel": platform.release(), "arch": platform.machine(),
                            "logical_cpus_allowed": len(os.sched_getaffinity(0))},
            "result": reference, "runs": runs, "warm_summary": warm_summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[100_000, 500_000])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Linux required for ru_maxrss units and environment metadata")
    if args.worker is not None:
        if args.worker < 1:
            parser.error("Worker chunk size must be positive")
        print(json.dumps(scan(args.archive, args.worker)))
        return
    if args.repeats < 1 or len(set(args.chunk_sizes)) < 2 or min(args.chunk_sizes) < 1:
        parser.error("Provide at least two distinct positive chunk sizes and one warm repeat")
    payload = json.dumps(benchmark(args.archive, args.chunk_sizes, args.repeats), indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
