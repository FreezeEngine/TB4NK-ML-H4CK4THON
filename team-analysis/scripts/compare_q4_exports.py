"""Compare locked exports on the same saved Q4 forecast; prints aggregate data only."""

import argparse
import json
from pathlib import Path

import pandas as pd

KEY = ['user_id', 'category_id', 'rate_pct']


def locked_beauty(zip_path: Path) -> pd.DataFrame:
    from zipfile import ZipFile
    if __package__:
        from .profile_data import Archive
    else:
        from profile_data import Archive
    periods = set()
    clothing = set()
    with ZipFile(zip_path) as z, Archive(z).text('transactions.csv') as stream:
        for chunk in pd.read_csv(stream, sep=';', usecols=['user_id', 'category_id', 'ts', 'amount_rub'], chunksize=250000):
            keep = chunk.ts.str.startswith('2024-') & chunk.amount_rub.gt(0)
            beauty = chunk.loc[keep & chunk.category_id.eq(18), ['user_id', 'ts']]
            periods.update(zip(beauty.user_id, beauty.ts.str[:7]))
            clothing.update(chunk.loc[keep & chunk.category_id.eq(17), 'user_id'])
    from collections import Counter
    months = Counter(user for user, _ in periods)
    ids = sorted(u for u, count in months.items() if count <= 8 and u in clothing)
    return pd.DataFrame({'user_id': ids, 'category_id': 18, 'rate_pct': 2})


def compare(root: Path, beauty: pd.DataFrame) -> dict:
    v = pd.read_parquet(root / 'outputs/q4_value_cost.parquet')
    cats = pd.read_csv(root / 'hackathon_cashback/categories.csv', sep=';').set_index('category_id')
    assert not v.duplicated(KEY).any()
    result = {}
    for label, export in [('peer', pd.read_csv(root / 'submission.csv', sep=';')), ('beauty', beauty)]:
        s = export.merge(v, on=KEY, validate='one_to_one')
        assert len(s) == len(export) and len(s) > 0
        mar = s.category_id.map(cats.m_c) * s.delta_spend
        assert mar.notna().all() and s[['expected_cb', 'V_mean', 'C_bud']].notna().all().all()
        assert (mar - .7 * s.expected_cb - s.V_mean).abs().max() < 1e-5
        result[label] = {'users': s.user_id.nunique(), 'rows': len(s), 'nominal_rub': round(s.C_bud.sum(), 2),
                         'margin_rub': round(mar.sum(), 2), 'payout_rub': round(s.expected_cb.sum(), 2),
                         'slide_rub': round(s.V_mean.sum(), 2), 'bank_rub': round((mar - s.expected_cb).sum(), 2)}
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('audit_root', type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('beauty_export', nargs='?', type=Path, help='Existing locked CSV (semicolon delimiter)')
    g.add_argument('--archive', type=Path, help='Reconstruct the locked offer from the original case ZIP')
    args = p.parse_args()
    beauty = locked_beauty(args.archive) if args.archive else pd.read_csv(args.beauty_export, sep=';')
    print(json.dumps(compare(args.audit_root, beauty), indent=2))
