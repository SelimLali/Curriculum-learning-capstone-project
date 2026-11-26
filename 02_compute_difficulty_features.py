r"""Step 2. Compute fast, model-free difficulty features for each training pair.

Per pair: source length in words, punctuation and digit density, type-token ratio, average
Zipf word frequency (wordfreq) and the cosine similarity between the source and target
sentence embeddings (e.g. LaBSE). The features are standardized and combined into difficulty
scores (higher = harder).

Outputs, in the folder of --out_path:
    difficulty_features.parquet      features + difficulty_fast (sum of z-scores, weights --weight_*)
    difficulty_features_v2.parquet  adds character lengths and difficulty_v2, the weighted
                                     score used to build the curricula (step 4)
    Stats_difficulty_features.csv, difficulty_features.csv, diff_features_correl.csv,
    diff_features_correl_heatmap.png, difficulty_easy_hard_examples.csv

Example:
    python 02_compute_difficulty_features.py --data_dir data/en-ja \
        --out_path data/en-ja/difficulty_features.parquet \
        --embed_model sentence-transformers/LaBSE --embed_fp16 --max_seq_len 256 --embed_batch_size 256
"""
from __future__ import annotations

import argparse
import os
import re
from typing import List

import pandas as pd
from tqdm import tqdm
from datasets import load_from_disk

from capstone.utils import ensure_dir

_RE_NUM = re.compile(r"\d")
_RE_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def ratio(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def punct_density(x: str) -> float:
    if not x:
        return 0.0
    return len(_RE_PUNCT.findall(x)) / max(1, len(x))


def digit_density(x: str) -> float:
    if not x:
        return 0.0
    return len(_RE_NUM.findall(x)) / max(1, len(x))


def type_token_ratio(x: str) -> float:
    toks = x.split()
    if not toks:
        return 0.0
    return len(set(toks)) / len(toks)


def avg_zipf_frequency(x: str, lang: str) -> float:
    """
    Average Zipf frequency from `wordfreq` (higher = more common = easier).
    For languages not supported, returns NaN.
    """
    try:
        from wordfreq import zipf_frequency
    except Exception:
        return float("nan")

    toks = [t for t in re.split(r"\s+", x.strip()) if t]
    if not toks:
        return float("nan")
    vals = []
    for t in toks[:200]:  # cap cost
        vals.append(zipf_frequency(t, lang))
    return float(sum(vals) / len(vals)) if vals else float("nan")


def sentence_embedding_similarity(
    st,  # SentenceTransformer
    src_list: List[str],
    tgt_list: List[str],
    batch_size: int,
):
    """Cross-lingual embedding cosine similarity.

    IMPORTANT: we pass an already-initialized SentenceTransformer to avoid re-loading the model
    hundreds of times (which will quickly OOM any GPU).
    """
    import torch

    with torch.inference_mode():
        # Keep tensors on the model device, compute similarity, then move only the result to CPU.
        src_emb = st.encode(
            src_list,
            batch_size=batch_size,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        tgt_emb = st.encode(
            tgt_list,
            batch_size=batch_size,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        sims = (src_emb * tgt_emb).sum(dim=1)
        sims = sims.detach().float().cpu().numpy()

    # Help the caching allocator a bit on long runs.
    if torch.cuda.is_available() and str(st.device).startswith("cuda"):
        del src_emb, tgt_emb
        torch.cuda.empty_cache()

    return sims.tolist()


def zscore(series: pd.Series) -> pd.Series:
    mu = series.mean(skipna=True)
    sigma = series.std(skipna=True)
    if sigma == 0 or pd.isna(sigma):
        return series * 0.0
    return (series - mu) / sigma


# -----------------------------------------------------------------------------
# Post-processing (runs after the features are written, unless --skip_post)
# -----------------------------------------------------------------------------
def _describe_features(path: str, out_dir: str):
    """Print a summary of the features and export summary statistics and a CSV copy."""
    df = pd.read_parquet(path)
    print("shape:", df.shape)
    print("columns:", list(df.columns))

    print("\nHEAD:")
    print(df.head(5).to_string(index=False))

    print("\nNaN ratio top:")
    print(df.isna().mean().sort_values(ascending=False).head(15))

    print("\nDescribe (numeric):")
    desc25 = df.select_dtypes("number").describe().T.head(25)
    print(desc25)

    ensure_dir(out_dir)
    stats_csv = os.path.join(out_dir, "Stats_difficulty_features.csv")
    desc25.to_csv(stats_csv)
    print(f"wrote {stats_csv}")

    # CSV copy of the full feature table
    df = pd.read_parquet(path)
    out_csv = os.path.join(out_dir, "difficulty_features.csv")
    df.to_csv(out_csv, index=False)
    print(f"wrote {out_csv}")


def _check_features(path: str):
    """Check the range of the similarity columns and print the strongest feature correlations."""
    df = pd.read_parquet(path)

    # 1) Cosine similarities must lie in [-1, 1]
    cos_cols = [c for c in df.columns if "cos" in c.lower() or "sim" in c.lower()]
    print("cos/sim columns:", cos_cols)

    for c in cos_cols:
        x = df[c].dropna()
        print(c, "min/max:", float(x.min()), float(x.max()))

    # 2) Strongest pairwise correlations between numeric columns
    num = df.select_dtypes("number")
    if num.shape[1] > 1:
        corr = num.corr(numeric_only=True)
        print("\nTop absolute correlations (first 10):")
        s = corr.abs().unstack().sort_values(ascending=False)
        s = s[s.index.get_level_values(0) != s.index.get_level_values(1)]
        print(s.head(10))


def _add_difficulty_v2(in_path: str, out_path: str):
    """Add character lengths and difficulty_v2, the weighted fast score used for the curricula."""
    df = pd.read_parquet(in_path)

    # Character lengths (robust for Japanese, which is written without spaces)
    df["src_char_len"] = df["src"].astype(str).str.len()
    df["tgt_char_len"] = df["tgt"].astype(str).str.len()
    df["len_ratio_char"] = df["tgt_char_len"] / (df["src_char_len"] + 1e-6)

    # zscore helper
    def z(x):
        x = x.astype(float)
        return (x - x.mean()) / (x.std() + 1e-8)

    # difficulty_v2 combines the most reliable signals: source length in words and characters,
    # lexical rarity, and the embedding divergence between source and target.
    df["z_src_char_len"] = z(df["src_char_len"])

    df["difficulty_v2"] = (
        0.25 * df["z_len"] +          # length in words (English source)
        0.15 * df["z_src_char_len"] + # length in characters
        0.30 * df["z_rarity"] +
        0.30 * df["z_emb_div"]
    )

    ensure_dir(os.path.dirname(out_path) or ".")
    df.to_parquet(out_path, index=False)
    print("[OK] wrote", out_path, "shape=", df.shape)
    print(
        "difficulty_v2 quantiles:",
        df["difficulty_v2"].quantile([0, 0.01, 0.05, 0.5, 0.95, 0.99, 1]).to_dict(),
    )


def _correlations_and_examples(
    v1_path: str,
    v2_path: str,
    out_dir: str,
):
    """Save the correlation heatmap of the base features and the easiest and hardest pairs."""
    # --- Part A: correlations + heatmap on v1 ---
    df = pd.read_parquet(v1_path)

    base = df[
        [
            "src_ws_len",
            "punct_density_src",
            "digit_density_src",
            "ttr_src",
            "avg_zipf_src",
            "emb_sim",
        ]
    ]

    corr = base.corr(numeric_only=True).round(3)
    print(corr)

    ensure_dir(out_dir)
    correl_csv = os.path.join(out_dir, "diff_features_correl.csv")
    corr.to_csv(correl_csv)
    print(f"wrote {correl_csv}")

    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 6))
    plt.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
    plt.colorbar(label="correlation")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr.index)), corr.index)
    plt.title("Correlation heatmap (rounded to 3)")
    plt.tight_layout()
    heatmap_png = os.path.join(out_dir, "diff_features_correl_heatmap.png")
    plt.savefig(heatmap_png, dpi=200)
    plt.close()
    print(f"wrote {heatmap_png}")

    # --- Part B: easiest/hardest/lowest emb on v2 + save csv ---
    df = pd.read_parquet(v2_path)

    easiest = df.nsmallest(5, "difficulty_v2")[
        ["src", "tgt", "emb_sim", "avg_zipf_src", "src_ws_len", "difficulty_v2"]
    ]
    hardest = df.nlargest(5, "difficulty_v2")[
        ["src", "tgt", "emb_sim", "avg_zipf_src", "src_ws_len", "difficulty_v2"]
    ]
    lowest_emb = df.nsmallest(5, "emb_sim")[["src", "tgt", "emb_sim", "difficulty_v2"]]

    print("\n=== EASIEST (low difficulty_v2) ===")
    print(easiest.to_string(index=False))

    print("\n=== HARDEST (high difficulty_v2) ===")
    print(hardest.to_string(index=False))

    print("\n=== LOWEST emb_sim (possible noise/misalignment) ===")
    print(lowest_emb.to_string(index=False))

    # save clean readable CSV (one row per example)
    def _sanitize_newlines(df_, cols=("src", "tgt")):
        df_ = df_.copy()
        for c in cols:
            if c in df_.columns:
                df_[c] = df_[c].astype(str).str.replace(r"[\r\n]+", r"\\n", regex=True)
        return df_

    easiest_c = _sanitize_newlines(easiest).assign(
        bucket="EASIEST", rank=range(1, len(easiest) + 1)
    )
    hardest_c = _sanitize_newlines(hardest).assign(
        bucket="HARDEST", rank=range(1, len(hardest) + 1)
    )

    # add missing columns so everything fits nicely in one CSV
    lowest_emb_c = _sanitize_newlines(lowest_emb).assign(
        bucket="LOWEST_EMB_SIM",
        rank=range(1, len(lowest_emb) + 1),
        avg_zipf_src=pd.NA,
        src_ws_len=pd.NA,
    )

    out = pd.concat([easiest_c, hardest_c, lowest_emb_c], ignore_index=True)

    # nice column order
    out = out[
        [
            "bucket",
            "rank",
            "src",
            "tgt",
            "emb_sim",
            "avg_zipf_src",
            "src_ws_len",
            "difficulty_v2",
        ]
    ]

    out_csv = os.path.join(out_dir, "difficulty_easy_hard_examples.csv")
    out.to_csv(out_csv, index=False)
    print(f"wrote {out_csv}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, required=True, help="directory with train_sample saved_to_disk")
    p.add_argument("--out_path", type=str, required=True, help="parquet output path")

    p.add_argument("--src_lang", type=str, default=None, help="optional override for wordfreq language code")
    p.add_argument("--skip_embeddings", action="store_true", help="Skip embedding-divergence features (fast, no GPU needed)")
    p.add_argument("--embed_model", type=str, default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    p.add_argument("--embed_batch_size", type=int, default=64)
    p.add_argument("--max_seq_len", type=int, default=256, help="Truncate texts for embedding model (reduces memory)")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--embed_fp16", action="store_true", help="Use fp16 for the embedding model on GPU")
    p.add_argument("--weight_len", type=float, default=1.0)
    p.add_argument("--weight_rarity", type=float, default=1.0)
    p.add_argument("--weight_embed_div", type=float, default=1.0)

    p.add_argument("--skip_post", action="store_true",
                   help="Skip the post-processing (summary, checks, difficulty_v2, correlations).")
    args = p.parse_args()

    ds = load_from_disk(f"{args.data_dir}/train_sample")
    src_lang = args.src_lang or ds[0]["src_lang"]

    rows = []
    for ex in tqdm(ds, desc="features"):
        src = ex["src"]
        tgt = ex["tgt"]
        src_ws = len(src.split())
        tgt_ws = len(tgt.split())

        rows.append(
            {
                "src": src,
                "tgt": tgt,
                "src_lang": ex.get("src_lang", src_lang),
                "tgt_lang": ex.get("tgt_lang", ""),
                "src_ws_len": src_ws,
                "tgt_ws_len": tgt_ws,
                "len_ratio_ws": ratio(tgt_ws, src_ws),
                "punct_density_src": punct_density(src),
                "digit_density_src": digit_density(src),
                "ttr_src": type_token_ratio(src),
                "avg_zipf_src": avg_zipf_frequency(src, src_lang),
            }
        )

    df = pd.DataFrame(rows)

    # Embedding similarity
    if args.skip_embeddings:
        df["emb_sim"] = float("nan")
        df["emb_div"] = float("nan")
    else:
        try:
            from sentence_transformers import SentenceTransformer
            import torch
        except Exception:
            df["emb_sim"] = float("nan")
            df["emb_div"] = float("nan")
        else:
            st = SentenceTransformer(args.embed_model, device=args.device)
            st.max_seq_length = int(args.max_seq_len)
            if args.embed_fp16 and torch.cuda.is_available() and str(st.device).startswith("cuda"):
                # fp16 reduces activation memory significantly
                st = st.half()

            sims: List[float] = []
            batch = int(args.embed_batch_size)
            for i in tqdm(range(0, len(df), batch), desc="embeddings"):
                sims.extend(
                    sentence_embedding_similarity(
                        st,
                        df["src"].iloc[i : i + batch].tolist(),
                        df["tgt"].iloc[i : i + batch].tolist(),
                        batch_size=batch,
                    )
                )
            df["emb_sim"] = sims
            df["emb_div"] = 1.0 - df["emb_sim"]

    # Build a single "difficulty" score (higher = harder)
    df["z_len"] = zscore(df["src_ws_len"].astype(float))
    df["z_rarity"] = zscore((-df["avg_zipf_src"]).astype(float))  # lower Zipf = rarer = harder
    df["z_emb_div"] = zscore(df["emb_div"].astype(float))         # more divergence = harder-ish

    df["difficulty_fast"] = (
        args.weight_len * df["z_len"]
        + args.weight_rarity * df["z_rarity"]
        + args.weight_embed_div * df["z_emb_div"]
    )

    ensure_dir(os.path.dirname(args.out_path) or ".")
    df.to_parquet(args.out_path, index=False)
    print(f"[OK] wrote: {args.out_path}  rows={len(df)}")

    # Post-processing
    if args.skip_post:
        return

    out_dir = os.path.dirname(args.out_path) or "."
    v1_path = args.out_path

    # 1) summary statistics + CSV export
    _describe_features(v1_path, out_dir)

    # 2) sanity checks (cos sim min/max + corr top)
    _check_features(v1_path)

    # 3) difficulty_v2 -> difficulty_features_v2.parquet
    v2_path = os.path.join(out_dir, "difficulty_features_v2.parquet")
    _add_difficulty_v2(v1_path, v2_path)

    # 4) corr heatmap + easiest/hardest/lowest emb + examples csv
    _correlations_and_examples(
        v1_path=v1_path,
        v2_path=v2_path,
        out_dir=out_dir,
    )


if __name__ == "__main__":
    main()