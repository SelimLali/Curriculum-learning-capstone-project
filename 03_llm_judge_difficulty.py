r"""Step 3. Score translation difficulty with an LLM judge.

The judge (default Qwen/Qwen2.5-7B-Instruct, loaded in 4-bit on GPU) rates each of the first
--max_examples training pairs from 1 (very easy) to 5 (very hard): an overall score and seven
factors (lexical, syntax, ambiguity, terminology/domain, named entities/numbers, reordering,
non-literalness). The ratings are combined into judge_difficulty_1to5 (weighted mean, with
weight 0.35 on the overall score) and judge_difficulty_0to1.

Outputs:
    <out_path> (parquet) and the same table as CSV
    Judge_score_Stats/ next to <out_path>: summary statistics and plots

Example:
    python 03_llm_judge_difficulty.py --data_dir data/en-ja --max_examples 10000 --seed 0 \
        --judge_model Qwen/Qwen2.5-7B-Instruct --batch_size 16 --max_new_tokens 256 \
        --temperature 0.0 --out_path data/en-ja/judge_scores.parquet
"""
from __future__ import annotations

import argparse
from typing import List, Optional
import os
import re
import json

import pandas as pd
from tqdm import tqdm
from datasets import load_from_disk

from capstone.utils import ensure_dir, set_seed


# Judge prompt
JSON_SCHEMA_HINT = """
Return ONLY a valid JSON object with EXACT keys:
overall (integer 1-5),
lexical (integer 1-5),
syntax (integer 1-5),
ambiguity (integer 1-5),
terminology_domain (integer 1-5),
named_entities_numbers (integer 1-5),
reordering (integer 1-5),
non_literalness (integer 1-5).

Rules:
- Output ONLY JSON (no markdown, no code fences, no extra text).
- Use double quotes for all keys and strings.
- Do not add any other keys.
- Use integers only (no decimals).
"""


def build_prompt(src: str, tgt: str, src_lang: str, tgt_lang: str) -> str:
    return f"""You are a translation difficulty judge.

Task: estimate how DIFFICULT it would be for a skilled human translator to translate the SOURCE into the TARGET language.
Score each factor from 1 (very easy) to 5 (very hard). Reserve 5 for clearly hard cases.

{JSON_SCHEMA_HINT}

SOURCE_LANG={src_lang}
TARGET_LANG={tgt_lang}

SOURCE:
{src}

REFERENCE_TRANSLATION (for judging divergence / non-literalness, not for quality):
{tgt}
"""


# Robust JSON object extractor
def extract_json_object(text: str) -> dict:
    """
    Extract the first balanced {...} JSON object from a model output, and parse it.
    Handles extra text before/after and ```json fences.
    """
    if text is None:
        raise ValueError("empty output")

    t = text.strip()

    # Remove common markdown fences
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*```$", "", t)

    # Fast path: whole text is JSON
    try:
        return json.loads(t)
    except Exception:
        pass

    # Find first balanced object
    start = t.find("{")
    if start == -1:
        raise ValueError("no '{' found")

    depth = 0
    end = None
    for i in range(start, len(t)):
        c = t[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                end = i
                break

    if end is None:
        raise ValueError("no balanced '}' found")

    candidate = t[start : end + 1]

    # Small cleanups: trailing commas
    candidate = re.sub(r",\s*}", "}", candidate)
    candidate = re.sub(r",\s*]", "]", candidate)

    return json.loads(candidate)


def parse_json(text: str) -> Optional[dict]:
    try:
        obj = extract_json_object(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        return None
    return None


# LLM loader
def load_llm(model_name: str, device: str, max_new_tokens: int, temperature: float):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    # decoder-only => left padding
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    quant = None
    dtype = None
    if device.startswith("cuda"):
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        dtype = torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto" if device.startswith("cuda") else None,
        quantization_config=quant,
        torch_dtype=dtype,
    )
    model.eval()

    do_sample = temperature is not None and temperature > 0.0

    def generate(prompts: List[str], batch_size: int) -> List[str]:
        outs: List[str] = []
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]

            enc = tok(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048,  # keep safe
            )
            enc = {k: v.to(model.device) for k, v in enc.items()}

            gen_kwargs = dict(
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=float(temperature) if do_sample else 0.0,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )

            with torch.no_grad():
                gen = model.generate(**enc, **gen_kwargs)

            # decode only new tokens
            input_len = enc["input_ids"].shape[1]
            gen_new = gen[:, input_len:]
            txt_new = tok.batch_decode(gen_new, skip_special_tokens=True)

            outs.extend([t.strip() for t in txt_new])

        return outs

    return generate


# Post-processing: clip the ratings and compute the judge difficulty scores
RATING_COLS = [
    "overall",
    "lexical",
    "syntax",
    "ambiguity",
    "terminology_domain",
    "named_entities_numbers",
    "reordering",
    "non_literalness",
]

BOUNDS = {c: (1, 5) for c in RATING_COLS}


def to_num(s):
    return pd.to_numeric(s, errors="coerce")


def compute_judge_difficulty(df: pd.DataFrame) -> pd.DataFrame:
    # numeric casting
    for c in RATING_COLS:
        if c in df.columns:
            df[c] = to_num(df[c])

    # clip into bounds
    for c, (lo, hi) in BOUNDS.items():
        if c in df.columns:
            df[c] = df[c].clip(lo, hi)

    # overall_clean
    df["overall_clean"] = df["overall"]

    # weighted sum
    w = {
        "overall": 0.35,
        "lexical": 0.10,
        "syntax": 0.10,
        "ambiguity": 0.10,
        "terminology_domain": 0.10,
        "named_entities_numbers": 0.05,
        "reordering": 0.10,
        "non_literalness": 0.10,
    }
    score = 0.0
    wsum = 0.0
    for k, wk in w.items():
        if k in df.columns:
            score += wk * df[k]
            wsum += wk
    df["judge_difficulty_1to5"] = score / max(1e-9, wsum)
    df["judge_difficulty_0to1"] = (df["judge_difficulty_1to5"] - 1.0) / 4.0

    return df


# Summary statistics and plots
def write_stats_and_plots(df: pd.DataFrame, out_dir: str, out_path: str):
    import numpy as np
    import matplotlib.pyplot as plt

    ensure_dir(out_dir)

    print("shape:", df.shape)
    print("columns:", list(df.columns))

    print("\nHEAD:")
    print(df.head(5).to_string(index=False))

    print("\nNaN ratio top:")
    print(df.isna().mean().sort_values(ascending=False).head(15))

    print("\nDescribe (numeric):")
    desc_num = df.select_dtypes("number").describe().T
    print(desc_num.head(25))

    # write full describe
    desc_csv_path = os.path.join(out_dir, "describe_numeric.csv")
    desc_num.to_csv(desc_csv_path, index=True)
    print(f"wrote {desc_csv_path}")

    # export CSV of the final parquet
    final_csv = os.path.splitext(out_path)[0] + ".csv"
    df.to_csv(final_csv, index=False)
    print(f"wrote {final_csv}")

    # parse_failed proxy: overall NaN
    parse_failed = int(df["overall"].isna().sum()) if "overall" in df.columns else 0
    print("\nparse_failed:", parse_failed, "/", len(df))

    # overall counts
    if "overall" in df.columns:
        print("\nOverall value counts:")
        overall_counts = df["overall"].value_counts(dropna=False).sort_index()
        print(overall_counts)

        labels = [("NaN" if pd.isna(x) else str(x)) for x in overall_counts.index]
        values = overall_counts.values

        overall_nonan = df["overall"].dropna()
        if len(overall_nonan) > 0:
            mu_o = overall_nonan.mean()
            sd_o = overall_nonan.std()
            q25_o, q50_o, q75_o = overall_nonan.quantile([0.25, 0.50, 0.75]).tolist()
        else:
            mu_o = sd_o = q25_o = q50_o = q75_o = np.nan

        fig, ax = plt.subplots()
        bars = ax.bar(labels, values)
        ax.set_xlabel("overall")
        ax.set_ylabel("count")
        ax.set_title("Overall value counts")

        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{int(h)}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        stats_txt = (
            f"n={len(df)}  NaN={parse_failed}\n"
            f"mean={mu_o:.3f}  std={sd_o:.3f}\n"
            f"q25={q25_o:.3f}  med={q50_o:.3f}  q75={q75_o:.3f}"
        )
        ax.text(
            0.98,
            0.98,
            stats_txt,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="0.8"),
        )

        fig.tight_layout()
        bar_path = os.path.join(out_dir, "overall_value_counts_bar.png")
        fig.savefig(bar_path, dpi=200)
        plt.close(fig)
        print(f"wrote {bar_path}")

    # histogram judge_difficulty_1to5
    if "judge_difficulty_1to5" in df.columns:
        jd = df["judge_difficulty_1to5"].dropna()
        if len(jd) > 0:
            mu = jd.mean()
            sd = jd.std()
            q25, q50, q75 = jd.quantile([0.25, 0.50, 0.75]).tolist()
        else:
            mu = sd = q25 = q50 = q75 = np.nan

        fig, ax = plt.subplots()
        ax.hist(jd.values, bins=30)
        ax.set_xlabel("judge_difficulty_1to5")
        ax.set_ylabel("count")
        ax.set_title("Histogram judge_difficulty_1to5")

        stats_txt = (
            f"n={len(jd)}\n"
            f"mean={mu:.3f}  std={sd:.3f}\n"
            f"q25={q25:.3f}  med={q50:.3f}  q75={q75:.3f}"
        )
        ax.text(
            0.98,
            0.98,
            stats_txt,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="0.8"),
        )

        fig.tight_layout()
        hist_path = os.path.join(out_dir, "judge_difficulty_1to5_hist.png")
        fig.savefig(hist_path, dpi=200)
        plt.close(fig)
        print(f"wrote {hist_path}")


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--max_examples", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--judge_model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--max_new_tokens", type=int, default=120)  # reduced default (faster)
    p.add_argument("--temperature", type=float, default=0.0)

    p.add_argument("--out_path", type=str, required=True, help="final parquet output path (e.g. data/en-ja/judge_scores.parquet)")

    p.add_argument("--skip_stats", action="store_true", help="Skip printing/exporting stats and plots.")
    args = p.parse_args()

    set_seed(args.seed)

    ds = load_from_disk(f"{args.data_dir}/train_sample")
    n = min(args.max_examples, len(ds))
    ds = ds.select(range(n))

    generate = load_llm(args.judge_model, args.device, args.max_new_tokens, args.temperature)

    prompts: List[str] = []
    meta: List[dict] = []

    for ex in ds:
        prompts.append(build_prompt(ex["src"], ex["tgt"], ex["src_lang"], ex["tgt_lang"]))
        meta.append({"src_lang": ex["src_lang"], "tgt_lang": ex["tgt_lang"]})

    outputs: List[str] = []
    for i in tqdm(range(0, len(prompts), args.batch_size), desc="judge"):
        batch_prompts = prompts[i : i + args.batch_size]
        outputs.extend(generate(batch_prompts, args.batch_size))

    rows = []
    bad = 0
    for out, m in zip(outputs, meta):
        obj = parse_json(out)
        if obj is None:
            bad += 1
            obj = {k: None for k in RATING_COLS}

        # build row (minimal + raw)
        row = {**m, "raw": out}
        for k in RATING_COLS:
            row[k] = obj.get(k)
        rows.append(row)

    df = pd.DataFrame(rows)

    # postprocess directly (clip + judge_difficulty fields)
    df = compute_judge_difficulty(df)

    ensure_dir(os.path.dirname(args.out_path) or ".")
    df.to_parquet(args.out_path, index=False)

    print(f"[OK] wrote: {args.out_path}  rows={len(df)}  parse_failed={bad}")

    # stats + plots dir
    if not args.skip_stats:
        out_dir = os.path.join(os.path.dirname(args.out_path) or ".", "Judge_score_Stats")
        write_stats_and_plots(df, out_dir=out_dir, out_path=args.out_path)


if __name__ == "__main__":
    main()