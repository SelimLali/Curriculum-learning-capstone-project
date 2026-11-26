r"""Step 4. Build the curricula: easy-to-hard, hard-to-easy and random orders.

The difficulty score is the fast score (--score_source fast), the judge score (judge) or the
sum of their z-scores (combined). Each curriculum lists training-set indices in order, one
JSON object per line ({"idx": ...}). Ties are broken by a seeded shuffle, which also defines
the random order.

Outputs, in --out_dir:
    easy_to_hard.jsonl, hard_to_easy.jsonl, random.jsonl
    bucket_<k>.jsonl (--num_buckets), stats.json (--write_stats),
    scatter and histogram PNGs (--make_scatter, --make_hists),
    top_easy_hard.csv and top_easy_hard.txt (the easiest and hardest pairs)

Example (combined fast + judge score):
    python 04_build_curricula.py --data_dir data/en-ja \
        --features_path data/en-ja/difficulty_features_v2.parquet --features_score_col difficulty_v2 \
        --judge_path data/en-ja/judge_scores.parquet --judge_score_col judge_difficulty_1to5 \
        --score_source combined --out_dir data/en-ja/curricula --drop_nan --write_stats
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from datasets import load_from_disk

from capstone.utils import ensure_dir


def save_order(path: str, indices):
    with open(path, "w", encoding="utf-8") as f:
        for idx in indices:
            f.write(json.dumps({"idx": int(idx)}) + "\n")


def zscore(x: pd.Series) -> pd.Series:
    x = x.astype(float)
    mu = float(x.mean())
    sd = float(x.std(ddof=0))
    return (x - mu) / (sd + 1e-8)


def quantiles_dict(x: pd.Series, qs=(0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)):
    x = x.dropna().astype(float)
    if len(x) == 0:
        return {}
    qv = x.quantile(list(qs)).to_dict()
    return {str(k): float(v) for k, v in qv.items()}


def maybe_make_hist(series: pd.Series, out_path: str, title: str, bins: int = 60):
    import matplotlib.pyplot as plt

    x = series.dropna().astype(float).values
    if x.size == 0:
        return
    plt.figure()
    plt.hist(x, bins=bins)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def run_sanity_check(
    features_path: str,
    judge_path: str,
    features_col: str,
    judge_col: str,
    out_dir: str,
    drop_nan: bool = True,
):
    """Recompute the combined score directly from the two parquet files and save it per index,
    as a cross-check of the score used to build the curricula."""
    fdf = pd.read_parquet(features_path)
    jdf = pd.read_parquet(judge_path)

    N = min(len(fdf), len(jdf))
    f = fdf.iloc[:N].copy()
    j = jdf.iloc[:N].copy()

    fast = f[features_col].astype(float)
    judge = j[judge_col].astype(float)

    valid = (~fast.isna()) & (~judge.isna())
    if drop_nan:
        kept_indices = np.where(valid.values)[0]
        fast_v = fast[valid].reset_index(drop=True)
        judge_v = judge[valid].reset_index(drop=True)
    else:
        kept_indices = np.arange(N)
        # fill NaNs
        fast_v = fast.fillna(float(fast.median()))
        judge_v = judge.fillna(float(judge.median()))

    zf = (fast_v - fast_v.mean()) / (fast_v.std(ddof=0) + 1e-8)
    zj = (judge_v - judge_v.mean()) / (judge_v.std(ddof=0) + 1e-8)
    combined_all = zf + zj

    combined_by_idx = pd.Series(combined_all.values, index=kept_indices)

    # write a small sanity artifact
    ensure_dir(out_dir)
    combined_by_idx.to_frame("combined_score").reset_index().rename(columns={"index": "idx"}).to_csv(
        os.path.join(out_dir, "sanity_combined_by_idx.csv"),
        index=False,
        encoding="utf-8",
    )
    print(f"[OK] sanity: wrote {os.path.join(out_dir, 'sanity_combined_by_idx.csv')}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, required=True)

    # features
    p.add_argument("--features_path", type=str, required=True)
    p.add_argument(
        "--features_score_col",
        type=str,
        default="difficulty_v2",
        help="Which column from features to use as score (e.g. difficulty_v2 or difficulty_fast)",
    )

    # judge
    p.add_argument("--judge_path", type=str, default=None)
    p.add_argument(
        "--judge_score_col",
        type=str,
        default="judge_difficulty_1to5",
        help="Which column from judge to use (e.g. judge_difficulty_1to5 or overall_clean or overall)",
    )

    p.add_argument("--score_source", choices=["fast", "judge", "combined"], default="fast")
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--num_buckets", type=int, default=0, help="0 disables bucketing")
    p.add_argument("--tie_break_seed", type=int, default=0)

    # NaN handling
    p.add_argument(
        "--drop_nan",
        action="store_true",
        help="Drop examples where the chosen score is NaN (recommended for judge/combined).",
    )
    p.add_argument(
        "--nan_fill",
        choices=["median", "mean"],
        default="median",
        help="If not dropping NaNs, fill them with median/mean of the score column.",
    )

    # Diagnostics / analysis
    p.add_argument("--write_stats", action="store_true", help="Write stats.json with correlations and counts.")
    p.add_argument("--make_scatter", action="store_true", help="Save a scatter plot fast vs judge if both exist.")
    p.add_argument("--make_hists", action="store_true", help="Save histogram PNGs for fast/judge/combined.")
    p.add_argument("--top_k", type=int, default=30, help="How many easiest/hardest examples to dump.")

    # Optional cross-check of the combined score
    p.add_argument("--run_sanity_check", action="store_true", help="Write sanity_combined_by_idx.csv (optional).")

    args = p.parse_args()
    ensure_dir(args.out_dir)

    # Load dataset
    ds_full = load_from_disk(f"{args.data_dir}/train_sample")
    n_ds_full = len(ds_full)

    # Load features
    fdf_full = pd.read_parquet(args.features_path)
    if len(fdf_full) != n_ds_full:
        raise ValueError(f"features rows ({len(fdf_full)}) != dataset rows ({n_ds_full}). Ensure same sample.")
    if args.features_score_col not in fdf_full.columns:
        raise ValueError(
            f"features_score_col='{args.features_score_col}' not in features columns: {list(fdf_full.columns)}"
        )

    # Optional judge
    jdf_full = None
    if args.score_source in ("judge", "combined"):
        if not args.judge_path:
            raise ValueError("--judge_path required for score_source=judge/combined")
        jdf_full = pd.read_parquet(args.judge_path)
        if args.judge_score_col not in jdf_full.columns:
            raise ValueError(
                f"judge_score_col='{args.judge_score_col}' not in judge columns: {list(jdf_full.columns)}"
            )

    # --- align lengths automatically ---
    if jdf_full is not None:
        N = min(n_ds_full, len(fdf_full), len(jdf_full))
        reason = f"judge present => truncating to N={N} (ds={n_ds_full}, features={len(fdf_full)}, judge={len(jdf_full)})"
    else:
        N = min(n_ds_full, len(fdf_full))
        reason = f"no judge => using N={N} (ds={n_ds_full}, features={len(fdf_full)})"

    ds = ds_full.select(range(N))
    fdf = fdf_full.iloc[:N].reset_index(drop=True)
    jdf = jdf_full.iloc[:N].reset_index(drop=True) if jdf_full is not None else None

    # Base scores
    fast_score = fdf[args.features_score_col].astype(float)
    judge_score = jdf[args.judge_score_col].astype(float) if jdf is not None else None

    # Choose score
    if args.score_source == "fast":
        score = fast_score.copy()
    elif args.score_source == "judge":
        score = judge_score.copy()
    else:
        score = zscore(fast_score) + zscore(judge_score)

    # Handle NaNs (on chosen score)
    nan_mask = score.isna()
    nan_count = int(nan_mask.sum())

    if nan_count > 0:
        if args.drop_nan:
            keep = ~nan_mask
            score = score[keep].reset_index(drop=True)
            fast_score_keep = fast_score[keep].reset_index(drop=True)
            judge_score_keep = judge_score[keep].reset_index(drop=True) if judge_score is not None else None
            kept_indices = np.where(keep.values)[0]  # indices within 0..N-1
        else:
            fill_value = float(score.median()) if args.nan_fill == "median" else float(score.mean())
            score = score.fillna(fill_value)
            kept_indices = np.arange(N)
            fast_score_keep = fast_score
            judge_score_keep = judge_score
    else:
        kept_indices = np.arange(N)
        fast_score_keep = fast_score
        judge_score_keep = judge_score

    # Build ordering DF (NOTE: keep score stable; shuffle only to break ties in ordering)
    df2 = pd.DataFrame({"idx": kept_indices.astype(int), "score": score.astype(float)})

    # Tie-break only affects ordering when scores equal: shuffle a copy for ordering, not for stored scores
    df2_shuf = df2.sample(frac=1.0, random_state=args.tie_break_seed).reset_index(drop=True)

    easy_to_hard = df2_shuf.sort_values("score", ascending=True)["idx"].tolist()
    hard_to_easy = df2_shuf.sort_values("score", ascending=False)["idx"].tolist()
    random_order = df2_shuf["idx"].tolist()

    save_order(f"{args.out_dir}/easy_to_hard.jsonl", easy_to_hard)
    save_order(f"{args.out_dir}/hard_to_easy.jsonl", hard_to_easy)
    save_order(f"{args.out_dir}/random.jsonl", random_order)

    # Buckets
    if args.num_buckets and args.num_buckets > 1:
        dfq = df2_shuf.sort_values("score", ascending=True).reset_index(drop=True)
        n = len(dfq)
        for b in range(args.num_buckets):
            lo = int(n * b / args.num_buckets)
            hi = int(n * (b + 1) / args.num_buckets)
            bucket = dfq.iloc[lo:hi]["idx"].tolist()
            save_order(f"{args.out_dir}/bucket_{b}.jsonl", bucket)

    # Stats
    stats = {
        "note": reason,
        "score_source": args.score_source,
        "features_path": args.features_path,
        "features_score_col": args.features_score_col,
        "judge_path": args.judge_path,
        "judge_score_col": args.judge_score_col if args.judge_path else None,
        "tie_break_seed": int(args.tie_break_seed),
        "n_dataset_full": int(n_ds_full),
        "n_aligned_N": int(N),
        "n_used_after_nan": int(len(df2)),
        "nan_count_on_chosen_score": int(nan_count),
        "nan_strategy": "drop" if args.drop_nan else f"fill_{args.nan_fill}",
        "combined_score_mean": float(df2["score"].mean()),
        "combined_score_std": float(df2["score"].std(ddof=0)),
        "quantiles_combined": quantiles_dict(df2["score"]),
        "quantiles_fast": quantiles_dict(fast_score_keep),
    }

    if judge_score_keep is not None:
        stats["quantiles_judge"] = quantiles_dict(judge_score_keep)

        valid_pairs = (~pd.isna(fast_score_keep)) & (~pd.isna(judge_score_keep))
        stats["n_corr_pairs"] = int(valid_pairs.sum())
        if int(valid_pairs.sum()) > 10:
            stats["corr_fast_judge_pearson"] = float(
                np.corrcoef(fast_score_keep[valid_pairs], judge_score_keep[valid_pairs])[0, 1]
            )
            stats["corr_fast_judge_spearman"] = float(
                pd.Series(fast_score_keep[valid_pairs]).corr(pd.Series(judge_score_keep[valid_pairs]), method="spearman")
            )
        else:
            stats["corr_fast_judge_pearson"] = None
            stats["corr_fast_judge_spearman"] = None

    if args.write_stats:
        with open(os.path.join(args.out_dir, "stats.json"), "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)

    # scatter + hists
    if judge_score_keep is not None and args.make_scatter:
        import matplotlib.pyplot as plt

        valid = (~pd.isna(fast_score_keep)) & (~pd.isna(judge_score_keep))
        plt.figure()
        plt.scatter(fast_score_keep[valid].values, judge_score_keep[valid].values, s=5)
        plt.xlabel(args.features_score_col)
        plt.ylabel(args.judge_score_col)
        plt.title("Fast vs Judge difficulty (valid pairs)")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "scatter_fast_vs_judge.png"), dpi=200)
        plt.close()

    if args.make_hists:
        maybe_make_hist(
            fast_score_keep,
            os.path.join(args.out_dir, "hist_fast.png"),
            title=f"Histogram fast: {args.features_score_col}",
        )
        if judge_score_keep is not None:
            maybe_make_hist(
                judge_score_keep,
                os.path.join(args.out_dir, "hist_judge.png"),
                title=f"Histogram judge: {args.judge_score_col}",
            )
        maybe_make_hist(df2["score"], os.path.join(args.out_dir, "hist_combined.png"), title=f"Histogram combined ({args.score_source})")

    # --- Top easiest/hardest ---
    top_k = max(1, int(args.top_k))
    df_sorted = df2.sort_values("score", ascending=True).reset_index(drop=True)  # stable scores
    easiest = df_sorted.head(top_k).copy()
    hardest = df_sorted.tail(top_k).copy()

    def enrich(df_part: pd.DataFrame, tag: str) -> pd.DataFrame:
        rows = []
        for _, r in df_part.iterrows():
            idx = int(r["idx"])
            ex = ds[idx]
            row = {
                "tag": tag,
                "idx": idx,
                "combined_score": float(r["score"]),
                "fast_score": float(fast_score.iloc[idx]) if idx < len(fast_score) else np.nan,
                "judge_score": float(judge_score.iloc[idx]) if (judge_score is not None and idx < len(judge_score)) else np.nan,
                "src": ex.get("src", ""),
                "tgt": ex.get("tgt", ""),
                "src_lang": ex.get("src_lang", ""),
                "tgt_lang": ex.get("tgt_lang", ""),
            }
            rows.append(row)
        return pd.DataFrame(rows)

    df_top = pd.concat([enrich(easiest, "easiest"), enrich(hardest, "hardest")], ignore_index=True)
    df_top.to_csv(os.path.join(args.out_dir, "top_easy_hard.csv"), index=False, encoding="utf-8")

    txt_path = os.path.join(args.out_dir, "top_easy_hard.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        for tag in ["easiest", "hardest"]:
            f.write(f"\n=== {tag.upper()} (top {top_k}) ===\n")
            part = df_top[df_top["tag"] == tag].copy()
            for _, r in part.iterrows():
                f.write(
                    f"\n[idx={int(r['idx'])}] combined={r['combined_score']:.4f} fast={r['fast_score']:.4f} judge={r['judge_score']}\n"
                )
                f.write(f"SRC: {r['src']}\n")
                f.write(f"TGT: {r['tgt']}\n")

    if args.run_sanity_check and args.score_source == "combined":
        run_sanity_check(
            features_path=args.features_path,
            judge_path=args.judge_path,
            features_col=args.features_score_col,
            judge_col=args.judge_score_col,
            out_dir=args.out_dir,
            drop_nan=args.drop_nan,
        )

    print(f"[OK] wrote curricula in {args.out_dir} (N_aligned={N}, n_used={len(df2)}, nan_count={nan_count})")
    print(f"[OK] note: {reason}")


if __name__ == "__main__":
    main()