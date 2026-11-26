r"""Step 1. Sample EN->JA training pairs and export the test split.

Streams the DragonLLM/capstone-curriculum dataset from the Hugging Face Hub, draws a seeded
sample of --train_size training pairs (reservoir sampling by default, or a faster
shuffle-and-take with --use_shuffle_take) and exports the test split for the language pair.

Outputs (datasets saved with save_to_disk):
    <out_dir>/train_sample/
    <out_dir>/test/

Example:
    python 01_sample_dataset.py --src_lang en --tgt_lang ja --train_size 10000 \
        --out_dir data/en-ja --use_shuffle_take --buffer_size 3000000 --no_filter
"""
from __future__ import annotations

import argparse
from tqdm import tqdm

from datasets import load_dataset, Dataset
from capstone.utils import set_seed, ensure_dir

def reservoir_sample(stream, k: int, seed: int):
    # Uniform sampling from a stream without loading it all.
    import random
    rnd = random.Random(seed)
    sample = []
    for i, ex in enumerate(tqdm(stream, desc="stream")):
        if i < k:
            sample.append(ex)
        else:
            j = rnd.randint(0, i)
            if j < k:
                sample[j] = ex
    return sample

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src_lang", type=str, required=True, help="e.g. en")
    p.add_argument("--tgt_lang", type=str, required=True, help="e.g. ja")
    p.add_argument("--train_size", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--buffer_size", type=int, default=200_000,
                   help="Shuffle buffer size used with --use_shuffle_take.")
    p.add_argument("--use_shuffle_take", action="store_true",
                   help="Faster but approximate sampling: shuffle(buffer_size).take(k)")
    p.add_argument("--skip_test", action="store_true", help="Do not export test split (avoids any extra downloads)")
    p.add_argument("--test_max", type=int, default=None, help="Optional cap on test size (debug)")
    p.add_argument("--no_filter", action="store_true", help="Skip language filtering (faster if dataset is already mono-pair)")
    args = p.parse_args()

    set_seed(args.seed)
    ensure_dir(args.out_dir)

    # Stream train split
    train = load_dataset("DragonLLM/capstone-curriculum", split="train", streaming=True)

    # Filter by language pair (streaming-safe). If the dataset is mono-pair, we can skip with --no_filter.
    if not args.no_filter:
        train = train.filter(lambda x: x["src_lang"] == args.src_lang and x["tgt_lang"] == args.tgt_lang)

    if args.use_shuffle_take:
        train = train.shuffle(seed=args.seed, buffer_size=args.buffer_size)
        rows = [ex for ex in tqdm(train.take(args.train_size), total=args.train_size, desc="take")]
    else:
        rows = reservoir_sample(train, args.train_size, args.seed)

    ds_train = Dataset.from_list(rows)
    train_path = f"{args.out_dir}/train_sample"
    ds_train.save_to_disk(train_path)
    print(f"[OK] saved train sample: {train_path}  n={len(ds_train)}")

    # IMPORTANT: do NOT call load_dataset(non-streaming) here.
    # On many datasets, datasets.download_and_prepare will generate *all* splits (including train),
    # which can download tens of GB even if you only ask for split="test".
    if not args.skip_test:
        test_stream = load_dataset("DragonLLM/capstone-curriculum", split="test", streaming=True)
        if not args.no_filter:
            test_stream = test_stream.filter(lambda x: x["src_lang"] == args.src_lang and x["tgt_lang"] == args.tgt_lang)

        # Materialize the (small) test split.
        test_rows = []
        for ex in tqdm(test_stream, desc="test_stream"):
            test_rows.append(ex)
            if args.test_max is not None and len(test_rows) >= args.test_max:
                break

        ds_test = Dataset.from_list(test_rows)
        test_path = f"{args.out_dir}/test"
        ds_test.save_to_disk(test_path)
        print(f"[OK] saved test: {test_path}  n={len(ds_test)}")

if __name__ == "__main__":
    main()
