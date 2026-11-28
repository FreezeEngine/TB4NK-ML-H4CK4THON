#!/usr/bin/env python3
"""Profile the cashback archive without emitting customer-level records."""

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import date
from functools import lru_cache
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


class Archive:
    def __init__(self, zip_file):
        self.zip_file = zip_file
        self.members = defaultdict(list)
        for item in zip_file.infolist():
            path = PurePosixPath(item.filename)
            if not item.is_dir() and "__MACOSX" not in path.parts and not path.name.startswith("._"):
                self.members[path.name].append(item)

    @contextmanager
    def text(self, name):
        members = self.members[name]
        if len(members) != 1:
            raise ValueError(f"Expected exactly one archive member named {name}")
        with self.zip_file.open(members[0]) as member, io.TextIOWrapper(member, encoding="utf-8-sig", newline="") as stream:
            yield stream


def read_small_tables(archive):
    tables = {}
    for name in ("users", "cards", "categories", "mcc_catalog", "offers_log", "submission_template"):
        with archive.text(f"{name}.csv") as stream:
            reader = csv.DictReader(stream, delimiter=";")
            rows = list(reader)
            columns = reader.fieldnames or []
        if any(None in row or None in row.values() for row in rows):
            raise ValueError(f"Rows do not match the {name}.csv header")
        missing = {column: sum(not row[column].strip() for row in rows) for column in columns}
        tables[name] = (columns, rows, missing)
    return tables


def month_range(start, end):
    y, m = (int(part) for part in start.split("-"))
    result = []
    while (month := f"{y:04}-{m:02}") <= end:
        result.append(month)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return result


@lru_cache(maxsize=1024)
def valid_day(value):
    try:
        return len(value) == 10 and date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def audit_transactions(archive, users, cards, categories, catalog, eligible, bounds, offer_keys):
    ids = set()
    monthly = defaultdict(Counter)
    people = defaultdict(set)
    mixes = defaultdict(Counter)
    baseline_users = set()
    organic = Counter()
    matched = Counter()
    quality = Counter()
    previous_card = previous_ts = None
    cashback_scope = Counter()
    with archive.text("transactions.csv") as stream:
        reader = csv.reader(stream, delimiter=";")
        columns = next(reader)
        indices = [columns.index(key) for key in (
            "tx_id", "user_id", "card_index", "ts", "amount_rub", "cashback_rub", "mcc", "category_id", "error"
        )]
        missing = Counter()
        for row in reader:
            if len(row) != len(columns):
                raise ValueError("A transaction row does not match its header")
            for i, cell in enumerate(row):
                if not cell.strip():
                    missing[i] += 1
            tx_id, user, card_index, ts, raw_amount, raw_cashback, mcc, cat, error = (row[i] for i in indices)
            if tx_id and tx_id in ids:
                quality["duplicates"] += 1
            if tx_id:
                ids.add(tx_id)
            card = (user, card_index)
            if card == previous_card and ts < previous_ts:
                quality["backward"] += 1
            previous_card, previous_ts = card, ts
            month = ts[:7]
            if not (valid_day(ts[:10]) and len(ts) == 16 and ts[10] == " " and ts[13] == ":"
                    and "00" <= ts[11:13] <= "23" and "00" <= ts[14:16] <= "59"
                    and ts[11:13].isdigit() and ts[14:16].isdigit()):
                quality["bad_time"] += 1
                month = "Invalid timestamp"
            amount = round(float(raw_amount) * 100) if raw_amount.strip() else None
            cashback = round(float(raw_cashback) * 100) if raw_cashback.strip() else None
            stats = monthly[month]
            stats["rows"] += 1
            if user:
                people[month].add(user)
            if amount is not None:
                stats["positive"] += max(amount, 0)
                stats["refund"] += max(-amount, 0)
                stats["negative_rows"] += amount < 0
                stats["zero_rows"] += amount == 0
                stats["error_positive"] += bool(error.strip()) and amount > 0
                if amount > 0:
                    mixes[month][cat] += amount
            if error.strip():
                stats["error"] += 1
            if cashback:
                stats["cashback_nonzero"] += 1
            quality["unknown_user"] += user not in users
            quality["unknown_card"] += card not in cards
            quality["unknown_mcc"] += mcc not in catalog
            quality["unknown_category"] += cat not in categories
            quality["mcc_disagreement"] += mcc in catalog and catalog[mcc] != cat
            quality["before_card_open"] += bool(cards.get(card)) and month != "Invalid timestamp" and month < cards[card]
            offer_key = (user, month, cat)
            if offer_key in offer_keys:
                matched[offer_key] |= 1 | (2 if amount is not None and amount > 0 else 0)
            if month in bounds["history_free"]:
                baseline_users.add(user)
            # Mirror the checker, including positive rows with nonblank error and its literal timestamp filter.
            if ts and ts < "2025-01-01" and cat in eligible and amount is not None and amount > 0:
                organic[(user, cat)] += amount
            if cashback:
                scope = ("Organic months" if month in bounds["history_free"] else
                         "Campaign months, logged pair" if offer_key in offer_keys else
                         "Campaign months, unlogged pair" if month in bounds["campaigns"] else "Other months")
                cashback_scope[scope] += 1
    return columns, missing, monthly, people, mixes, baseline_users, organic, matched, quality, cashback_scope


def fmt(value):
    return f"{value:,}"


def pct(numerator, denominator):
    return f"{100 * numerator / denominator:.2f}%" if denominator else "—"


def rub(cents):
    return f"{cents / 100:,.2f}"


def table(out, headers, rows):
    out.extend(("| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"))
    out.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    out.append("")


def tv_distance(left, right):
    """Total variation distance between ruble share distributions."""
    a, b = sum(left.values()), sum(right.values())
    if not a or not b:
        return "—"
    return f"{50 * sum(abs(left[k] / a - right[k] / b) for k in left.keys() | right.keys()):.2f} pp"


def report(archive, digest):
    tables = read_small_tables(archive)
    with archive.text("offer_rules.json") as stream:
        rules = json.load(stream)
    bounds = {key: month_range(*limits) for key, limits in rules["months"].items()}
    users = {r["user_id"]: r for r in tables["users"][1]}
    cards = {(r["user_id"], r["card_index"]): r["open_ym"] for r in tables["cards"][1]}
    categories = {r["category_id"]: r for r in tables["categories"][1]}
    catalog = {r["mcc"]: r["category_id"] for r in tables["mcc_catalog"][1]}
    eligible = {key: int(row["r_max_pct"]) for key, row in categories.items() if row["eligible"] == "1"}
    offers = tables["offers_log"][1]
    offer_keys = {(r["user_id"], r["month"], r["category_id"]) for r in offers}
    (columns, missing, monthly, people, mixes, baseline_users, organic, matched, quality, cashback_scope) = (
        audit_transactions(archive, users, cards, categories, catalog, eligible, bounds, offer_keys)
    )
    out = ["# Cashback data profile", "", f"Archive SHA-256: `{digest}`. Full scan, no sampling; aggregate results only.",
           "", "Reproduce with `python3 scripts/profile_data.py /path/to/hackathon_cashback.zip -o analysis/profile.md`.",
           "The standard-library script reads ZIP members without extracting the dataset.", "", "## Schema and missing fields", "",
           "UTF-8, semicolon-delimited. Missing counts use blank/whitespace fields; textual typos or sentinel values are not blanks.", ""]
    schema = [(name, len(rows), cols, blanks) for name, (cols, rows, blanks) in tables.items()]
    schema.append(("transactions", sum(s["rows"] for s in monthly.values()), columns,
                   {col: missing[i] for i, col in enumerate(columns)}))
    table(out, ("CSV", "Rows", "Columns in archive order", "Blank fields (other columns: 0)"), (
        (f"`{name}.csv`", fmt(count), ", ".join(f"`{c}`" for c in cols),
         ", ".join(f"`{c}` {fmt(n)} ({pct(n, count)})" for c, n in blanks.items() if n) or "None")
        for name, count, cols, blanks in schema))
    domains = {
        "gender": {"Female", "Male"},
        "education_level": {"secondary", "vocational", "bachelor", "master_plus"},
        "marital_status": {"single", "married", "divorced", "widowed"},
    }
    out.append("Nonblank values outside dictionary labels in `users.csv`: " + ", ".join(
        f"`{field}` {fmt(sum(row[field].strip() != '' and row[field] not in allowed for row in tables['users'][1]))}"
        for field, allowed in domains.items()) + ".")
    out.extend(("", "The included `DATA_DICTIONARY.md` describes fields/files not present in this ZIP: "
                "`client_month_category.csv`, `users.retirement_age`, `users.household_size`, `categories.partner_share` "
                "and `offers_log.month_index` (the log has `month` instead). The actual files additionally carry "
                "`users.real_estate_count` and `transactions.cashback_rub`. Use observed headers, not the dictionary, for parsing.",
                "An empty `transactions.error` conventionally means no logged error. Credit-limit blanks by card type and "
                "positive amounts on error rows are profiled separately below.", "", "## Keys and joins", ""))
    card_counts = Counter(user for user, _ in cards)
    limits = defaultdict(Counter)
    for r in tables["cards"][1]:
        limits[r["card_type"]]["rows"] += 1
        limits[r["card_type"]]["blank"] += not r["credit_limit_rub"].strip()
    table(out, ("Audit", "Count"), (
        ("Duplicate `users.user_id`", fmt(len(tables["users"][1]) - len(users))),
        ("Duplicate `cards.(user_id, card_index)`", fmt(len(tables["cards"][1]) - len(cards))),
        ("Duplicate `categories.category_id` / `mcc_catalog.mcc`", f"{len(tables['categories'][1])-len(categories)} / {len(tables['mcc_catalog'][1])-len(catalog)}"),
        ("Duplicate nonblank `transactions.tx_id` (excess rows)", fmt(quality["duplicates"])),
        ("Duplicate `offers_log.(user_id, month, category_id)`", fmt(len(offers) - len(offer_keys))),
        ("Cards with unknown user", fmt(sum(r["user_id"] not in users for r in tables["cards"][1]))),
        ("Users whose `num_cards` does not match the cards table", fmt(sum(int(r["num_cards"]) != card_counts[u] for u, r in users.items() if r["num_cards"]))),
        ("MCC mapping rows with unknown category", fmt(sum(r["category_id"] not in categories for r in tables["mcc_catalog"][1]))),
        ("Transactions without matching user / card tuple", f"{fmt(quality['unknown_user'])} / {fmt(quality['unknown_card'])}"),
        ("Transactions without matching MCC / category", f"{fmt(quality['unknown_mcc'])} / {fmt(quality['unknown_category'])}"),
        ("Transactions whose category disagrees with matching MCC", fmt(quality["mcc_disagreement"])),
        ("Transactions before listed card open month", fmt(quality["before_card_open"])),
        ("Malformed timestamps / within-card adjacent backward timestamp steps", f"{fmt(quality['bad_time'])} / {fmt(quality['backward'])}"),
        ("Offer rows with unknown user / category", f"{sum(r['user_id'] not in users for r in offers)} / {sum(r['category_id'] not in categories for r in offers)}"),
        *( (f"Blank credit limit: `{kind}`", f"{fmt(n['blank'])} / {fmt(n['rows'])}") for kind, n in sorted(limits.items()) ),
    ))
    out.extend(("Join transactions to cards on `(user_id, card_index)`, not `card_index` alone; join offers after aggregating transactions "
                "by `(user_id, month, category_id)`. Preserve the full user/eligible-category universe with left joins where zero support "
                "matters. An inner transaction–offer join discards logged exposures without recorded spend. Treat reported `num_cards` "
                "separately from observed card inventory; as-of card counts can be built from `open_ym`.", "",
                "## Periods, spend and drift", ""))
    period = {month: key for key, months in bounds.items() for month in months}
    months = sorted(monthly.keys() | period.keys())
    table(out, ("Month", "Split", "Tx rows", "Active users", "Positive RUB", "Refund RUB (absolute)", "Error rows", "Nonzero cashback rows", "Mix drift YoY"), (
        (m, period.get(m, "Outside rules"), fmt(s["rows"]), fmt(len(people[m])), rub(s["positive"]), rub(s["refund"]),
         fmt(s["error"]), fmt(s["cashback_nonzero"]), tv_distance(mixes[m], mixes[f"2024-{m[5:]}"]) if m.startswith("2025-") else "—")
        for m in months for s in [monthly[m]]))
    totals = sum(monthly.values(), Counter())
    comparison_months = bounds["campaigns"]
    prior_months = [f"{int(m[:4]) - 1}-{m[5:]}" for m in comparison_months]
    period_mix = sum((mixes[m] for m in comparison_months), Counter())
    prior_mix = sum((mixes[m] for m in prior_months), Counter())
    current_spend, previous_spend = sum(period_mix.values()), sum(prior_mix.values())
    current_users = set().union(*(people[m] for m in comparison_months))
    previous_users = set().union(*(people[m] for m in prior_months))
    out.extend((f"Campaign months vs the same months one year earlier: {rub(current_spend)} vs {rub(previous_spend)} RUB in positive spend "
                f"({pct(current_spend - previous_spend, previous_spend)} change); {fmt(len(current_users))} vs {fmt(len(previous_users))} "
                f"distinct active users; category mix drift {tv_distance(period_mix, prior_mix)}.", ""))
    organic_total = sum(organic.values())
    budget = rules["budget_share_of_organic_spend"] * rules["evaluation_horizon_months"] * organic_total / 12
    out.extend((f"Positive spend ignores refunds but does not exclude errors, matching the organizer checker for budget purposes. "
                f"Across the file: {fmt(totals['negative_rows'])} negative rows, {fmt(totals['zero_rows'])} zero rows, and "
                f"{fmt(totals['error_positive'])} positive rows with an error. Net spend would subtract the absolute refunds.",
                f"Checker-style 2024 positive eligible spend: **{rub(organic_total)} RUB**; "
                f"nominal three-month cap: **{rub(budget)} RUB**. The baseline divides each pair's total by 12, not by active months. "
                "The checker validates format, eligibility and nominal cost, not realized payout, incremental response or the leaderboard objective.",
                "Mix drift is total variation (half the sum of absolute changes in positive-spend category shares) against the same calendar "
                "month of 2024. It describes observed seasonal/cohort/campaign differences, not an untreated trend or a treatment effect.", "",
                "## Offer logging and support", ""))
    write_offer_report(out, offers, offer_keys, users, categories, eligible, organic, matched, bounds, rules)
    out.extend(("## Cold start and leakage guardrails", ""))
    all_active = set().union(*people.values())
    positive_users = {u for u, _ in organic}
    ever_offered = {u for u, _, _ in offer_keys}
    supported_pairs = sum(u in users for u, _ in organic)
    table(out, ("Population/support audit", "Count"), (
        ("Listed users without any released transaction", fmt(len(users.keys() - all_active))),
        ("Listed users without any organic-period transaction", fmt(len(users.keys() - baseline_users))),
        ("Listed users without positive eligible organic spend", fmt(len(users.keys() - positive_users))),
        ("Logged users without any organic-period transaction", fmt(len(ever_offered - baseline_users))),
        ("Eligible user–category pairs with zero checker baseline", f"{fmt(len(users)*len(eligible)-supported_pairs)} / {fmt(len(users)*len(eligible))}"),
    ))
    out.append("Nonzero cashback rows by period/log status: " + "; ".join(f"{k}: {fmt(v)}" for k, v in sorted(cashback_scope.items())) + ".")
    out.extend(("", "- A zero nominal baseline is not zero expected payout or evidence of profitable uplift. Shrink sparse and cold pairs "
                "toward pre-period category/cohort priors; report cold-start and warm-start results separately.",
                "- Use chronological cutoffs. For month `t`, compute features from data strictly before `t`; reserve late campaign months "
                "for rolling/forward validation. Campaign-period spend in logged cells can contain treatment response. Do not train on "
                "the held-out month’s spend, refunds, cashback, errors, or acceptance proxies. Treat `cashback_rub` as post-outcome, "
                "not a same-month predictor or a substitute for the assignment log.",
                "- The profile has snapshot attributes, not an as-of history. `age_at_window_end` is explicitly end-of-2025; derive age at "
                "each cutoff if needed and verify as-of provenance before using dynamic profile attributes or card inventory. "
                "Do not derive a feature from future card openings or outlet activity. Rebuild all aggregates inside each time fold.",
                "- October–December 2025 is the rules-defined evaluation window, not training data. No private outcome, simulator or "
                "known counterfactual is provided in the archive. Forward metrics on released campaign data are proxies, not estimates "
                "of the organizer score.", ""))
    return "\n".join(out)


def write_offer_report(out, offers, offer_keys, users, categories, eligible, organic, matched, bounds, rules):
    raw_month = defaultdict(list)
    for r in offers:
        raw_month[r["month"]].append(r)
    unique_month = defaultdict(set)
    for user, month, cat in offer_keys:
        unique_month[month].add((user, month, cat))
    slate_sizes = Counter((user, month) for user, month, _ in offer_keys)
    slate_mix = Counter(slate_sizes.values())
    campaign = set(bounds["campaigns"])
    population = len(users) * len(campaign)
    in_campaign = sum(month in campaign and user in users for user, month in slate_sizes)
    table(out, ("Month", "Offer rows", "Users with a log", "% of listed users", "Logged pairs with a tx", "Logged pairs with positive spend", "Logged pairs with zero organic baseline"), (
        (month, fmt(len(raw_month[month])), fmt(n_users), pct(n_users, len(users)),
         pct(sum(bool(matched[key] & 1) for key in keys), len(keys)),
         pct(sum(bool(matched[key] & 2) for key in keys), len(keys)),
         pct(sum(not organic[(u, cat)] for u, _, cat in keys), len(keys)))
        for month in sorted(campaign | raw_month.keys()) for keys in [unique_month[month]]
        for n_users in [len({u for u, _, _ in keys})]))
    rates = defaultdict(Counter)
    for r in offers:
        rates[r["category_id"]][int(r["rate_pct"])] += 1
    all_cells = population * len(eligible)
    months_per_user = Counter(u for u, m in slate_sizes if m in campaign and u in users)
    comparisons = {(u, m, c) for u, m, c in offer_keys if u in users and m in campaign and c in eligible}
    treated_sum = sum(organic[u, c] for u, _, c in comparisons)
    all_sum = len(campaign) * sum(value for (u, c), value in organic.items() if u in users and c in eligible)
    treated_supported = sum(bool(organic[u, c]) for u, _, c in comparisons)
    all_supported = len(campaign) * sum(u in users and c in eligible for u, c in organic)
    n_treated = len(comparisons)
    n_unlogged = all_cells - n_treated
    grid = rules["rate_grid_pct"]
    out.extend((f"The dictionary defines no-offer as a user-month without log rows. Here {fmt(in_campaign)} / {fmt(population)} "
                f"user-months ({pct(in_campaign, population)}) have a logged offer in the campaign window; {fmt(len(months_per_user))} "
                f"of {fmt(len(users))} users ever received one and {fmt(sum(n >= 2 for n in months_per_user.values()))} received one in at least two months. "
                "Slate-size counts across logged user-months: " + ", ".join(f"{k} categories: {fmt(v)}" for k, v in sorted(slate_mix.items())) + ".",
                f"At the eligible category level, {fmt(n_treated)} / {fmt(all_cells)} cells ({pct(n_treated, all_cells)}) are logged; "
                f"{pct(sum(bool(matched[k] & 2) for k in comparisons), n_treated)} of those contain positive spend. "
                "Keep the other logged pairs when evaluating assigned offers; spend presence is not activation.",
                f"Log rows outside campaign months: {sum(r['month'] not in campaign for r in offers)}; ineligible category rows: "
                f"{sum(r['category_id'] not in eligible for r in offers)}; off-grid rows: {sum(int(r['rate_pct']) not in grid for r in offers)}; "
                f"above category cap: {sum(int(r['rate_pct']) > eligible.get(r['category_id'], 0) for r in offers)}.", ""))
    table(out, ("Eligible category", "Cap %", *(f"{r}%" for r in grid)), (
        (f"{cat}: {categories[cat]['slug']}", cap, *(fmt(rates[cat][r]) if r <= cap else "—" for r in grid))
        for cat, cap in sorted(eligible.items(), key=lambda item: int(item[0]))))
    table(out, ("Eligible user × category × campaign month", "Cells", "Nonzero organic support", "Mean 2024 monthly positive spend (RUB)"), (
        ("Logged eligible pair", fmt(n_treated), pct(treated_supported, n_treated), rub(treated_sum / (12 * n_treated)) if n_treated else "—"),
        ("No offer in this category", fmt(n_unlogged), pct(all_supported - treated_supported, n_unlogged),
         rub((all_sum - treated_sum) / (12 * n_unlogged)) if n_unlogged else "—"),
    ))
    out.extend(("The log records assigned user/month/category/rate combinations, not a full candidate slate, assignment propensities, "
                "exposure/activation or randomized-arm flags. Baseline differences above are descriptive of the logged mix, not proof of a "
                "specific targeting rule. Category-level dose counts are marginal, not conditional overlap in covariate strata. The unlogged "
                "comparison includes users offered another category that month; substitution or spillovers are possible. Without documented "
                "randomization or credible exchangeability/overlap assumptions, differences in spend are not causal lift. Propensity "
                "models and adjusted estimates are sensitivity analyses, not a verified off-policy evaluation; restrict or shrink estimates "
                "for sparse rate/category cells and test stability across months.", ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="path to hackathon_cashback.zip")
    parser.add_argument("-o", "--output", type=Path, help="write Markdown to this path instead of stdout")
    args = parser.parse_args()
    with args.archive.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        stream.seek(0)
        with ZipFile(stream) as source:
            markdown = report(Archive(source), digest.hexdigest())
    if args.output:
        args.output.write_text(markdown, encoding="utf-8")
    else:
        print(markdown, end="")


if __name__ == "__main__":
    main()
