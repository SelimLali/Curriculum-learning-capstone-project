r"""Step 6, phase 1. LoRA fine-tuning of an encoder-decoder MT model on a curriculum.

Loads train_sample reordered by --curriculum_path, fine-tunes the model with LoRA (teacher
forcing, fixed budget of --max_steps updates), saves the adapter and, with --save_merged, the
merged model, then evaluates the fine-tuned model with the metrics of 05_evaluate_seq2seq.py.

Outputs, in --output_dir: lora_adapter/, merged_model/, train_log_history.csv,
trainer_state.json, ft_metrics.csv.

Example:
    python 06_finetune_lora_seq2seq.py --data_dir data/en-ja \
        --model_name facebook/nllb-200-distilled-600M \
        --curriculum_path data/en-ja/curricula/easy_to_hard.jsonl --seed 0 --max_steps 4000 \
        --per_device_train_batch_size 32 --gradient_accumulation_steps 2 --learning_rate 1e-4 \
        --warmup_ratio 0.05 --output_dir runs/en-ja/nllb600m_easy_to_hard --save_merged \
        --eval_test --max_test_examples -1 --use_comet --use_cometkiwi
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from datasets import load_from_disk, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed as hf_set_seed,
)

from peft import LoraConfig, get_peft_model, PeftModel
from capstone.utils import ensure_dir

# Quieter logs from Hugging Face and from Lightning (used by COMET)
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

for name in ["pytorch_lightning", "lightning", "lightning.pytorch"]:
    logging.getLogger(name).setLevel(logging.WARNING)

# ============================================================
# 0) Reproducibility and quieter logs
# ============================================================
def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    hf_set_seed(seed)


def maybe_set_matmul_precision():
    # helpful on A100; safe if unavailable
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def quiet_hf_and_lightning():
    # Reduce spam from HF downloads + Lightning prints (COMET uses PL)
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    # Lightning
    os.environ.setdefault("PYTHONWARNINGS", "ignore")


# ============================================================
# 1) Curriculum loading + dataset reorder
# ============================================================
def load_order_jsonl(path: str) -> List[int]:
    idxs: List[int] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            idxs.append(int(obj["idx"]))
    return idxs


def build_ordered_train_dataset(data_dir: str, curriculum_path: str) -> Dataset:
    ds = load_from_disk(f"{data_dir}/train_sample")
    order = load_order_jsonl(curriculum_path)

    # Keep only indices that are within dataset range
    n = len(ds)
    order = [i for i in order if 0 <= i < n]

    # Reorder the training set by the curriculum indices
    ds_ord = ds.select(order)
    return ds_ord


# ============================================================
# 2) Language config
# ============================================================
@dataclass
class MTLangConfig:
    src_lang: str
    tgt_lang: str
    forced_bos_token_id: Optional[int] = None
    set_tokenizer_lang: bool = False
    prefix: str = ""  # for MADLAD (<2xx>)


def _map_nllb_code(x: str) -> str:
    return {"en": "eng_Latn", "ja": "jpn_Jpan"}.get(x, x)


def infer_lang_config(model_name: str, src: str, tgt: str, tok) -> MTLangConfig:
    name = model_name.lower()

    # MADLAD: prefix <2xx> in input to set target language
    if "madlad400" in name:
        prefix = f"<2{tgt}> "  # expects tgt like "en"/"ja"
        return MTLangConfig(src_lang=src, tgt_lang=tgt, forced_bos_token_id=None, set_tokenizer_lang=False, prefix=prefix)

    # NLLB: forced_bos_token_id is target language token id (when available)
    if "nllb" in name:
        src_code = _map_nllb_code(src)
        tgt_code = _map_nllb_code(tgt)
        forced = None
        if hasattr(tok, "lang_code_to_id") and isinstance(getattr(tok, "lang_code_to_id"), dict):
            forced = tok.lang_code_to_id.get(tgt_code, None)
        if forced is None and hasattr(tok, "convert_tokens_to_ids"):
            forced = tok.convert_tokens_to_ids(tgt_code)
            if hasattr(tok, "unk_token_id") and forced == tok.unk_token_id:
                forced = None
        return MTLangConfig(src_lang=src_code, tgt_lang=tgt_code, forced_bos_token_id=forced, set_tokenizer_lang=True)

    # default: no forced BOS
    return MTLangConfig(src_lang=src, tgt_lang=tgt, forced_bos_token_id=None, set_tokenizer_lang=False)


# ============================================================
# 3) Tokenization for SFT (teacher forcing)
# ============================================================
def make_preprocess_fn(
    tok,
    model_name: str,
    src_lang: str,
    tgt_lang: str,
    max_source_length: int,
    max_target_length: int,
):
    cfg = infer_lang_config(model_name, src=src_lang, tgt=tgt_lang, tok=tok)

    # Set tokenizer language for NLLB (important for correct lang tokens)
    if cfg.set_tokenizer_lang:
        if hasattr(tok, "src_lang"):
            tok.src_lang = cfg.src_lang
        if hasattr(tok, "tgt_lang"):
            tok.tgt_lang = cfg.tgt_lang

    def preprocess(ex):
        src_text = ex["src"]
        tgt_text = ex["tgt"]

        # MADLAD uses prefix in input
        src_text = cfg.prefix + src_text

        model_inputs = tok(
            src_text,
            truncation=True,
            max_length=max_source_length,
        )

        with tok.as_target_tokenizer():
            labels = tok(
                tgt_text,
                truncation=True,
                max_length=max_target_length,
            )["input_ids"]

        model_inputs["labels"] = labels
        return model_inputs

    return preprocess


# ============================================================
# 4) LoRA config (robust defaults per architecture)
# ============================================================
def choose_lora_target_modules(model) -> List[str]:
    # Heuristic by model_type
    mt = getattr(model.config, "model_type", "").lower()

    # NLLB uses MBART-like modules: q_proj/v_proj
    if "mbart" in mt or "nllb" in mt:
        return ["q_proj", "v_proj"]

    # T5-like (MADLAD is T5-ish): q/v
    if "t5" in mt:
        return ["q", "v"]

    # Fallback: common names
    return ["q_proj", "v_proj"]


# ============================================================
# 5) Evaluation functions
# ============================================================
def bleu_chrf_ter(hyp: List[str], ref: List[str], bleu_tokenizer: str) -> Tuple[float, float, float, str]:
    import sacrebleu

    used_tok = bleu_tokenizer
    try:
        bleu = sacrebleu.corpus_bleu(hyp, [ref], tokenize=bleu_tokenizer).score
    except Exception:
        used_tok = "flores101"
        bleu = sacrebleu.corpus_bleu(hyp, [ref], tokenize=used_tok).score

    chrf2 = sacrebleu.corpus_chrf(hyp, [ref], word_order=2).score
    ter = sacrebleu.corpus_ter(hyp, [ref]).score
    return float(bleu), float(chrf2), float(ter), used_tok


def _comet_predict_system_score(model, data: List[dict], batch_size: int, device: str) -> float:
    kwargs_list = []
    if device.startswith("cuda"):
        kwargs_list.append({"gpus": 1})
        kwargs_list.append({"devices": 1})
    else:
        kwargs_list.append({"gpus": 0})
        kwargs_list.append({"devices": 0})
    kwargs_list.append({})

    last_err: Optional[Exception] = None
    for extra in kwargs_list:
        try:
            out = model.predict(data, batch_size=batch_size, **extra)
            if hasattr(out, "system_score") and out.system_score is not None:
                return float(out.system_score)
            if hasattr(out, "scores") and out.scores is not None:
                scores = out.scores
                return float(sum(scores) / max(1, len(scores)))
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"COMET predict failed across tried APIs. Last error: {last_err}")


def load_comet_model(model_name: str, device: str):
    """
    Uses 'comet' module (unbabel-comet). Works once you have access to gated Kiwi repos.
    """
    from comet import download_model, load_from_checkpoint

    ckpt = download_model(model_name)
    model = load_from_checkpoint(ckpt)
    model.to(device)
    model.eval()
    return model


def comet_score(model, src: List[str], mt: List[str], ref: List[str], batch_size: int, device: str) -> float:
    data = [{"src": s, "mt": m, "ref": r} for s, m, r in zip(src, mt, ref)]
    return _comet_predict_system_score(model, data, batch_size=batch_size, device=device)


def cometkiwi_score(model, src: List[str], mt: List[str], batch_size: int, device: str) -> float:
    data = [{"src": s, "mt": m} for s, m in zip(src, mt)]
    return _comet_predict_system_score(model, data, batch_size=batch_size, device=device)


@torch.inference_mode()
def generate_translations_for_eval(
    model_name: str,
    model,
    tok,
    src_texts: List[str],
    batch_size: int,
    max_source_length: int,
    max_gen_len: int,
    num_beams: int,
    length_penalty: float,
    src_lang: str,
    tgt_lang: str,
) -> List[str]:
    outs: List[str] = []

    cfg = infer_lang_config(model_name, src=src_lang, tgt=tgt_lang, tok=tok)

    if cfg.set_tokenizer_lang:
        if hasattr(tok, "src_lang"):
            tok.src_lang = cfg.src_lang
        if hasattr(tok, "tgt_lang"):
            tok.tgt_lang = cfg.tgt_lang

    for i in tqdm(range(0, len(src_texts), batch_size), desc="generate"):
        batch = src_texts[i : i + batch_size]
        batch = [cfg.prefix + x for x in batch]  # MADLAD

        enc = tok(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_source_length,
        )
        enc = {k: v.to(model.device) for k, v in enc.items()}

        gen_kwargs = dict(
            max_new_tokens=max_gen_len,
            num_beams=num_beams,
            length_penalty=length_penalty,
            early_stopping=True,
        )
        if cfg.forced_bos_token_id is not None:
            gen_kwargs["forced_bos_token_id"] = int(cfg.forced_bos_token_id)

        gen = model.generate(**enc, **gen_kwargs)
        outs.extend([t.strip() for t in tok.batch_decode(gen, skip_special_tokens=True)])

    return outs


def eval_model_dir_on_split(
    base_model_name: str,
    model_dir: str,
    data_dir: str,
    split: str,
    device: str,
    batch_size: int,
    metric_batch_size: int,
    max_source_length: int,
    max_gen_len: int,
    num_beams: int,
    length_penalty: float,
    bleu_tokenizer: str,
    src_lang: str,
    tgt_lang: str,
    max_examples: Optional[int],
    use_comet: bool,
    use_cometkiwi: bool,
    comet_model_obj,
    cometkiwi_model_obj,
) -> Dict:
    ds = load_from_disk(f"{data_dir}/{split}")
    if max_examples is not None:
        ds = ds.select(range(min(int(max_examples), len(ds))))

    src = list(ds["src"])
    ref = list(ds["tgt"])

    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16 if (device.startswith("cuda") and torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else (torch.float16 if device.startswith("cuda") else None),
    )
    model.to(device)
    model.eval()

    hyp = generate_translations_for_eval(
        model_name=base_model_name,  # language handling by base family
        model=model,
        tok=tok,
        src_texts=src,
        batch_size=batch_size,
        max_source_length=max_source_length,
        max_gen_len=max_gen_len,
        num_beams=num_beams,
        length_penalty=length_penalty,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
    )

    bleu, chrf2, ter, used_tok = bleu_chrf_ter(hyp, ref, bleu_tokenizer)

    res: Dict = {
        "model": base_model_name,
        "model_dir": model_dir,
        "split": split,
        "n": int(len(src)),
        "bleu": bleu,
        "chrf2": chrf2,
        "ter": ter,
        "bleu_tokenizer_requested": bleu_tokenizer,
        "bleu_tokenizer_used": used_tok,
        "gen_num_beams": int(num_beams),
        "gen_length_penalty": float(length_penalty),
        "gen_max_source_length": int(max_source_length),
        "gen_max_new_tokens": int(max_gen_len),
    }

    if use_comet and comet_model_obj is not None:
        try:
            res["comet"] = comet_score(comet_model_obj, src, hyp, ref, batch_size=metric_batch_size, device=device)
        except Exception as e:
            res["comet"] = None
            res["comet_error"] = str(e)

    if use_cometkiwi and cometkiwi_model_obj is not None:
        try:
            res["cometkiwi"] = cometkiwi_score(cometkiwi_model_obj, src, hyp, batch_size=metric_batch_size, device=device)
        except Exception as e:
            res["cometkiwi"] = None
            res["cometkiwi_error"] = str(e)

    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return res


# ============================================================
# 6) Training main
# ============================================================
def main():
    quiet_hf_and_lightning()
    maybe_set_matmul_precision()

    p = argparse.ArgumentParser()

    # core
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--model_name", type=str, default="facebook/nllb-200-distilled-600M",
                   help="Baseline to fine-tune (e.g. facebook/nllb-200-distilled-600M, facebook/nllb-200-1.3B, google/madlad400-3b-mt)")
    p.add_argument("--curriculum_path", type=str, required=True,
                   help="Path to curriculum order jsonl (e.g. data/en-ja/curricula/easy_to_hard.jsonl)")

    # language pair
    p.add_argument("--src_lang", type=str, default="en")
    p.add_argument("--tgt_lang", type=str, default="ja")

    # budget (fixed steps)
    p.add_argument("--max_steps", type=int, default=3000, help="TOTAL_UPDATES (fixed budget).")
    p.add_argument("--seed", type=int, default=0)

    # batching / lengths (train)
    p.add_argument("--per_device_train_batch_size", type=int, default=16)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--max_source_length", type=int, default=256)
    p.add_argument("--max_target_length", type=int, default=128)

    # optimization
    p.add_argument("--learning_rate", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--lr_scheduler_type", type=str, default="linear")
    p.add_argument("--max_grad_norm", type=float, default=1.0)

    # LoRA
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)

    # output
    p.add_argument("--output_dir", type=str, required=True,
                   help="Run directory (e.g. runs/en-ja/ft_nllb600m_e2h_seed0)")
    p.add_argument("--save_merged", action="store_true", help="Also save a merged model for easy eval/reuse.")
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--logging_steps", type=int, default=50)

    # eval
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--eval_train", action="store_true")
    p.add_argument("--eval_test", action="store_true")
    p.add_argument("--max_train_examples", type=int, default=-1)
    p.add_argument("--max_test_examples", type=int, default=-1)

    # generation for eval
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--eval_max_source_length", type=int, default=256)
    p.add_argument("--eval_max_gen_len", type=int, default=128)
    p.add_argument("--num_beams", type=int, default=4)
    p.add_argument("--length_penalty", type=float, default=1.0)

    # metrics
    p.add_argument("--bleu_tokenizer", type=str, default="ja-mecab")
    p.add_argument("--use_comet", action="store_true")
    p.add_argument("--comet_model", type=str, default="Unbabel/wmt22-comet-da")
    p.add_argument("--use_cometkiwi", action="store_true")
    p.add_argument("--cometkiwi_model", type=str, default="Unbabel/wmt23-cometkiwi-da-xl")
    p.add_argument("--metric_batch_size", type=int, default=32)

    args = p.parse_args()

    ensure_dir(args.output_dir)
    set_all_seeds(args.seed)

    # --------------------
    # Load + order dataset
    # --------------------
    train_ds = build_ordered_train_dataset(args.data_dir, args.curriculum_path)

    # --------------------
    # Tokenizer + preprocess
    # --------------------
    tok = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)

    preprocess_fn = make_preprocess_fn(
        tok=tok,
        model_name=args.model_name,
        src_lang=args.src_lang,
        tgt_lang=args.tgt_lang,
        max_source_length=args.max_source_length,
        max_target_length=args.max_target_length,
    )

    # map without changing order
    train_tok = train_ds.map(preprocess_fn, remove_columns=train_ds.column_names)

    # --------------------
    # Model + LoRA
    # --------------------
    # dtype
    use_bf16 = args.device.startswith("cuda") and torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if args.device.startswith("cuda") else None)

    base_model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name, torch_dtype=dtype)
    base_model.to(args.device)
    base_model.train()

    target_modules = choose_lora_target_modules(base_model)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="SEQ_2_SEQ_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(base_model, lora_cfg)

    # --------------------
    # Trainer
    # --------------------
    data_collator = DataCollatorForSeq2Seq(
        tok,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8 if args.device.startswith("cuda") else None,
    )

    train_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        do_train=True,
        do_eval=False,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        max_steps=args.max_steps,                 # fixed budget
        num_train_epochs=999999,                  # irrelevant because max_steps stops training
        max_grad_norm=args.max_grad_norm,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=bool(use_bf16),
        fp16=bool((not use_bf16) and args.device.startswith("cuda")),
        dataloader_num_workers=2,
        report_to=[],                             # no wandb
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_tok,
        tokenizer=tok,
        data_collator=data_collator,
    )

    # --------------------
    # Train
    # --------------------
    trainer.train()
    trainer.save_state()

    # Save adapter
    adapter_dir = os.path.join(args.output_dir, "lora_adapter")
    ensure_dir(adapter_dir)
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)

    # Save training logs
    hist = trainer.state.log_history
    df_log = pd.DataFrame(hist)
    log_csv = os.path.join(args.output_dir, "train_log_history.csv")
    df_log.to_csv(log_csv, index=False)
    print(f"[OK] wrote {log_csv}")
    print(f"[OK] saved LoRA adapter: {adapter_dir}")

    # Optionally save merged model
    merged_dir = None
    if args.save_merged:
        merged_dir = os.path.join(args.output_dir, "merged_model")
        ensure_dir(merged_dir)
        merged = model.merge_and_unload()
        merged.save_pretrained(merged_dir)
        tok.save_pretrained(merged_dir)
        print(f"[OK] saved merged model: {merged_dir}")

    # --------------------
    # Evaluate (same protocol as baseline eval)
    # --------------------
    splits = []
    if args.eval_train or (not args.eval_train and not args.eval_test):
        splits.append("train_sample")
    if args.eval_test or (not args.eval_train and not args.eval_test):
        splits.append("test")

    max_train = None if args.max_train_examples is None else int(args.max_train_examples)
    max_test = None if args.max_test_examples is None else int(args.max_test_examples)
    if max_train is not None and max_train < 0:
        max_train = None
    if max_test is not None and max_test < 0:
        max_test = None

    comet_model_obj = None
    cometkiwi_model_obj = None
    if args.use_comet:
        try:
            comet_model_obj = load_comet_model(args.comet_model, device=args.device)
        except Exception as e:
            print(f"[WARN] Could not load COMET model '{args.comet_model}': {e}")
            comet_model_obj = None
            args.use_comet = False

    if args.use_cometkiwi:
        try:
            cometkiwi_model_obj = load_comet_model(args.cometkiwi_model, device=args.device)
        except Exception as e:
            print(f"[WARN] Could not load COMET-Kiwi model '{args.cometkiwi_model}': {e}")
            cometkiwi_model_obj = None
            args.use_cometkiwi = False

    # Evaluate the merged model. Without --save_merged, the adapter is first merged into a
    # temporary copy of the base model (kept in <output_dir>/_tmp_eval_merged).
    eval_dir = merged_dir
    tmp_eval_dir = None
    if eval_dir is None:
        tmp_eval_dir = os.path.join(args.output_dir, "_tmp_eval_merged")
        ensure_dir(tmp_eval_dir)

        tok2 = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
        base2 = AutoModelForSeq2SeqLM.from_pretrained(args.model_name, torch_dtype=dtype)
        base2.to(args.device)
        peft2 = PeftModel.from_pretrained(base2, adapter_dir)
        peft2 = peft2.merge_and_unload()
        peft2.save_pretrained(tmp_eval_dir)
        tok2.save_pretrained(tmp_eval_dir)
        eval_dir = tmp_eval_dir
        del peft2, base2
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    rows = []
    for split in splits:
        max_ex = max_train if split == "train_sample" else max_test

        r = eval_model_dir_on_split(
            base_model_name=args.model_name,
            model_dir=eval_dir,
            data_dir=args.data_dir,
            split=split,
            device=args.device,
            batch_size=args.eval_batch_size,
            metric_batch_size=args.metric_batch_size,
            max_source_length=args.eval_max_source_length,
            max_gen_len=args.eval_max_gen_len,
            num_beams=args.num_beams,
            length_penalty=args.length_penalty,
            bleu_tokenizer=args.bleu_tokenizer,
            src_lang=args.src_lang,
            tgt_lang=args.tgt_lang,
            max_examples=max_ex,
            use_comet=args.use_comet,
            use_cometkiwi=args.use_cometkiwi,
            comet_model_obj=comet_model_obj,
            cometkiwi_model_obj=cometkiwi_model_obj,
        )
        # attach metadata
        r["seed"] = int(args.seed)
        r["curriculum_path"] = args.curriculum_path
        r["ft_output_dir"] = args.output_dir
        r["lora_adapter_dir"] = adapter_dir
        r["merged_model_dir"] = merged_dir
        rows.append(r)

    print("========== fine-tuned model Eval Metrics on train/test split ==========")
    df = pd.DataFrame(rows)
    cols_show = ["model", "split", "n", "bleu", "chrf2", "ter"]
    if "comet" in df.columns:
        cols_show.append("comet")
    if "cometkiwi" in df.columns:
        cols_show.append("cometkiwi")
    print(df[cols_show].to_string(index=False))

    out_csv = os.path.join(args.output_dir, "ft_metrics.csv")
    df.to_csv(out_csv, index=False)
    print(f"[OK] wrote {out_csv}")


if __name__ == "__main__":
    main()