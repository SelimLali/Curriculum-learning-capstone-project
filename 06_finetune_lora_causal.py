r"""Step 6, phase 2. LoRA fine-tuning of a causal base LM on a curriculum.

Loads train_sample reordered by --curriculum_path and fine-tunes the model with LoRA on
prompt + translation sequences, with the loss on the translation tokens only. Training batches
are read sequentially, so the training order is the curriculum order, and the budget is fixed
by --max_steps. The script saves the adapter and the merged model, then evaluates the merged
model with the protocol of 05_evaluate_causal.py (imported from that file).

Outputs, in --output_dir: lora_adapter/, merged_model/, run_config.json, train_log_history.csv,
trainer_state.json, ft_metrics.csv, eval_preds/ and qualitative_inspection.csv.

Example:
    python 06_finetune_lora_causal.py --data_dir data/en-ja --model_name Qwen/Qwen3-0.6B-Base \
        --curriculum_path data/en-ja/curricula/easy_to_hard.jsonl \
        --output_dir runs/en-ja/qwen06b_easy_to_hard --load_in_4bit --gradient_checkpointing \
        --max_steps 5000 --per_device_train_batch_size 32 --gradient_accumulation_steps 2 \
        --learning_rate 2e-4 --warmup_ratio 0.03 --eval_test --use_comet --use_cometkiwi --use_bertscore
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import sys
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, load_from_disk
from torch.utils.data import DataLoader, SequentialSampler
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed as hf_set_seed,
)

from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

try:
    from capstone.utils import ensure_dir
except Exception:
    def ensure_dir(path: str) -> None:
        if path:
            os.makedirs(path, exist_ok=True)


# -----------------------------------------------------------------------------
# Quiet logs / env
# -----------------------------------------------------------------------------
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

logging.getLogger("pytorch_lightning").setLevel(logging.WARNING)
for _name in ["pytorch_lightning", "lightning", "lightning.pytorch"]:
    logging.getLogger(_name).setLevel(logging.WARNING)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
@dataclass
class RunPaths:
    output_dir: str
    adapter_dir: str
    merged_dir: str
    metrics_csv: str
    preds_dir: str
    qual_csv: str
    train_log_csv: str
    run_config_json: str
    tmp_merged_dir: str


def make_run_paths(output_dir: str) -> RunPaths:
    return RunPaths(
        output_dir=output_dir,
        adapter_dir=os.path.join(output_dir, "lora_adapter"),
        merged_dir=os.path.join(output_dir, "merged_model"),
        metrics_csv=os.path.join(output_dir, "ft_metrics.csv"),
        preds_dir=os.path.join(output_dir, "eval_preds"),
        qual_csv=os.path.join(output_dir, "qualitative_inspection.csv"),
        train_log_csv=os.path.join(output_dir, "train_log_history.csv"),
        run_config_json=os.path.join(output_dir, "run_config.json"),
        tmp_merged_dir=os.path.join(output_dir, "_tmp_eval_merged"),
    )


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    hf_set_seed(seed)


def maybe_set_matmul_precision() -> None:
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def import_module_from_path(module_name: str, path: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import module from path: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


def resolve_eval_script_path(path: Optional[str]) -> str:
    candidates = []
    if path:
        candidates.append(path)
    candidates.extend([
        "05_evaluate_causal.py",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "05_evaluate_causal.py"),
    ])
    for cand in candidates:
        if cand and os.path.exists(cand):
            return cand
    raise FileNotFoundError(
        "Could not find 05_evaluate_causal.py. Pass --eval_script_path explicitly."
    )


def _pick_torch_dtype(device: str):
    if not str(device).startswith("cuda"):
        return None
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def load_curriculum_order(curriculum_path: str) -> List[int]:
    path = Path(curriculum_path)
    if not path.exists():
        raise FileNotFoundError(f"Curriculum file not found: {curriculum_path}")

    suffix = path.suffix.lower()
    order: List[int] = []

    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                for key in ["idx", "index", "id", "example_idx", "sample_idx"]:
                    if key in obj:
                        order.append(int(obj[key]))
                        break
                else:
                    raise ValueError(
                        f"No supported index field found in curriculum jsonl row: {obj}"
                    )
        return order

    if suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            if len(obj) == 0:
                return []
            if isinstance(obj[0], int):
                return [int(x) for x in obj]
            if isinstance(obj[0], dict):
                for row in obj:
                    for key in ["idx", "index", "id", "example_idx", "sample_idx"]:
                        if key in row:
                            order.append(int(row[key]))
                            break
                    else:
                        raise ValueError(f"No supported index field found in row: {row}")
                return order
        if isinstance(obj, dict):
            for key in ["order", "indices", "idx", "index"]:
                if key in obj:
                    vals = obj[key]
                    return [int(x) for x in vals]
        raise ValueError(f"Unsupported curriculum json format: {curriculum_path}")

    if suffix in {".csv", ".tsv"}:
        sep = "\t" if suffix == ".tsv" else ","
        df = pd.read_csv(path, sep=sep)
        for key in ["idx", "index", "id", "example_idx", "sample_idx"]:
            if key in df.columns:
                return [int(x) for x in df[key].tolist()]
        raise ValueError(f"No supported index column found in {curriculum_path}")

    if suffix == ".parquet":
        df = pd.read_parquet(path)
        for key in ["idx", "index", "id", "example_idx", "sample_idx"]:
            if key in df.columns:
                return [int(x) for x in df[key].tolist()]
        raise ValueError(f"No supported index column found in {curriculum_path}")

    raise ValueError(f"Unsupported curriculum format: {curriculum_path}")


def build_ordered_train_dataset(data_dir: str, curriculum_path: str) -> Dataset:
    ds = load_from_disk(f"{data_dir}/train_sample")
    order = load_curriculum_order(curriculum_path)
    n = len(ds)
    filtered = [i for i in order if 0 <= int(i) < n]
    if len(filtered) == 0:
        raise ValueError("Curriculum order is empty after filtering invalid indices.")
    return ds.select(filtered)


def choose_lora_target_modules(model) -> List[str]:
    linear_names = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            short = name.split(".")[-1]
            linear_names.append(short)
    linear_set = set(linear_names)

    preferred_groups = [
        ["q_proj", "k_proj", "v_proj", "o_proj"],
        ["q_proj", "v_proj"],
        ["q", "k", "v", "o"],
        ["query_key_value"],
        ["c_attn", "c_proj"],
    ]
    for group in preferred_groups:
        present = [x for x in group if x in linear_set]
        if present:
            return present

    fallback = [
        x for x in sorted(linear_set)
        if x not in {"lm_head", "embed_out", "score", "classifier", "output_layer"}
    ]
    if not fallback:
        raise RuntimeError("Could not infer LoRA target modules from model.")
    return fallback[:8]


def make_quantization_config(load_in_4bit: bool, load_in_8bit: bool, device: str):
    if not str(device).startswith("cuda"):
        return None
    if load_in_4bit and load_in_8bit:
        raise ValueError("Choose only one of --load_in_4bit or --load_in_8bit")
    if not load_in_4bit and not load_in_8bit:
        return None
    if load_in_8bit:
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16,
    )


def load_base_causal_model(
    model_name: str,
    device: str,
    trust_remote_code: bool,
    load_in_4bit: bool,
    load_in_8bit: bool,
):
    torch_dtype = _pick_torch_dtype(device)
    quant_config = make_quantization_config(load_in_4bit, load_in_8bit, device)

    kwargs: Dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if quant_config is not None:
        kwargs["quantization_config"] = quant_config
        kwargs["device_map"] = "auto"
    elif torch_dtype is not None:
        kwargs["torch_dtype"] = torch_dtype

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if quant_config is None:
        model.to(device)

    if load_in_4bit or load_in_8bit:
        model = prepare_model_for_kbit_training(model)

    model.config.use_cache = False
    return model


def build_causal_sft_example(
    eval_mod,
    tokenizer,
    model_name: str,
    src_text: str,
    tgt_text: str,
    src_lang: str,
    tgt_lang: str,
    prompt_style: str,
    max_source_length: int,
    max_target_length: int,
) -> Dict[str, List[int]]:
    prompt, _ = eval_mod.build_translation_prompt(
        src_text=src_text,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        tokenizer=tokenizer,
        model_name=model_name,
        prompt_style=prompt_style,
    )

    target_text = f"<translation>{tgt_text}</translation>"
    prompt_ids = tokenizer(
        prompt,
        add_special_tokens=False,
        truncation=True,
        max_length=max_source_length,
    )["input_ids"]
    target_ids = tokenizer(
        target_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_target_length,
    )["input_ids"]

    if tokenizer.eos_token_id is not None:
        if not target_ids or target_ids[-1] != tokenizer.eos_token_id:
            target_ids = target_ids + [tokenizer.eos_token_id]

    input_ids = prompt_ids + target_ids
    attention_mask = [1] * len(input_ids)
    labels = [-100] * len(prompt_ids) + target_ids

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


class CausalSFTCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                self.tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
        self.pad_token_id = self.tokenizer.pad_token_id

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in features)
        input_ids = []
        attention_mask = []
        labels = []
        for feat in features:
            pad_len = max_len - len(feat["input_ids"])
            input_ids.append(feat["input_ids"] + [self.pad_token_id] * pad_len)
            attention_mask.append(feat["attention_mask"] + [0] * pad_len)
            labels.append(feat["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class SequentialTrainer(Trainer):
    def get_train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")
        train_dataset = self.train_dataset
        data_collator = self.data_collator
        return DataLoader(
            train_dataset,
            batch_size=self._train_batch_size,
            sampler=SequentialSampler(train_dataset),
            collate_fn=data_collator,
            drop_last=self.args.dataloader_drop_last,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            persistent_workers=(self.args.dataloader_num_workers > 0),
        )


def build_tokenized_train_dataset(
    eval_mod,
    dataset: Dataset,
    tokenizer,
    model_name: str,
    src_lang: str,
    tgt_lang: str,
    prompt_style: str,
    max_source_length: int,
    max_target_length: int,
) -> Dataset:
    def _map_fn(ex):
        return build_causal_sft_example(
            eval_mod=eval_mod,
            tokenizer=tokenizer,
            model_name=model_name,
            src_text=ex["src"],
            tgt_text=ex["tgt"],
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            prompt_style=prompt_style,
            max_source_length=max_source_length,
            max_target_length=max_target_length,
        )

    return dataset.map(_map_fn, remove_columns=dataset.column_names)


def save_run_config(args, model_name: str, paths: RunPaths, curriculum_size: int, lora_targets: List[str]) -> None:
    payload = vars(args).copy()
    payload["resolved_model_name"] = model_name
    payload["curriculum_size"] = int(curriculum_size)
    payload["lora_target_modules"] = list(lora_targets)
    ensure_dir(os.path.dirname(paths.run_config_json) or ".")
    with open(paths.run_config_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def save_training_log(trainer: Trainer, out_csv: str) -> None:
    hist = trainer.state.log_history
    df = pd.DataFrame(hist)
    df.to_csv(out_csv, index=False)


def save_merged_model(
    base_model_name: str,
    adapter_dir: str,
    merged_dir: str,
    device: str,
    trust_remote_code: bool,
) -> None:
    ensure_dir(merged_dir)
    tok = AutoTokenizer.from_pretrained(adapter_dir, use_fast=True, trust_remote_code=trust_remote_code)
    base = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=_pick_torch_dtype(device),
        trust_remote_code=trust_remote_code,
    )
    if str(device).startswith("cuda"):
        base.to(device)
    peft_model = PeftModel.from_pretrained(base, adapter_dir)
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(merged_dir)
    tok.save_pretrained(merged_dir)
    del merged, peft_model, base
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def evaluate_model_dir(
    eval_mod,
    base_model_name: str,
    model_dir: str,
    data_dir: str,
    split: str,
    device: str,
    batch_size: int,
    metric_batch_size: int,
    max_source_length: int,
    max_gen_len: int,
    min_gen_len: int,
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
    use_bertscore: bool,
    bertscore_model_type: Optional[str],
    preds_path: Optional[str],
    prompt_style: str,
    causal_repetition_penalty: float,
    trust_remote_code: bool,
    retry_on_bad: bool,
    no_repeat_ngram_size: int,
) -> Dict[str, Any]:
    ds = load_from_disk(f"{data_dir}/{split}")
    if max_examples is not None:
        ds = ds.select(range(min(int(max_examples), len(ds))))

    src = list(ds["src"])
    ref = list(ds["tgt"])

    loaded = None
    hyp: List[str] = []
    res: Dict[str, Any] = {
        "model": base_model_name,
        "model_dir": model_dir,
        "split": split,
        "n": int(len(src)),
        "bleu_tokenizer_requested": bleu_tokenizer,
        "gen_num_beams": int(num_beams),
        "gen_length_penalty": float(length_penalty),
        "gen_max_source_length": int(max_source_length),
        "gen_max_new_tokens": int(max_gen_len),
        "gen_min_new_tokens": int(min_gen_len),
        "prompt_style": prompt_style,
        "causal_repetition_penalty": float(causal_repetition_penalty),
        "retry_on_bad": int(bool(retry_on_bad)),
        "no_repeat_ngram_size": int(no_repeat_ngram_size),
    }

    try:
        loaded = eval_mod.load_model_and_tokenizer(
            model_name=model_dir,
            device=device,
            trust_remote_code=trust_remote_code,
            load_in_8bit=False,
            load_in_4bit=False,
        )

        if loaded.model_kind == "seq2seq":
            cfg = eval_mod.infer_lang_config(
                base_model_name,
                src=src_lang,
                tgt=tgt_lang,
                tok=loaded.tokenizer,
            )
            hyp = eval_mod.generate_translations_seq2seq(
                model=loaded.model,
                tokenizer=loaded.tokenizer,
                src_texts=src,
                batch_size=batch_size,
                max_source_length=max_source_length,
                max_gen_len=max_gen_len,
                min_gen_len=min_gen_len,
                num_beams=num_beams,
                length_penalty=length_penalty,
                cfg=cfg,
            )
        else:
            hyp = eval_mod.generate_translations_causal(
                model_name=base_model_name,
                model=loaded.model,
                tokenizer=loaded.tokenizer,
                src_texts=src,
                batch_size=batch_size,
                max_source_length=max_source_length,
                max_gen_len=max_gen_len,
                min_gen_len=min_gen_len,
                num_beams=num_beams,
                length_penalty=length_penalty,
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                prompt_style=prompt_style,
                repetition_penalty=causal_repetition_penalty,
                retry_on_bad=retry_on_bad,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )

        bleu, chrf2, ter, used_tok = eval_mod.bleu_chrf_ter(hyp, ref, bleu_tokenizer)
        res.update({"bleu": bleu, "chrf2": chrf2, "ter": ter, "bleu_tokenizer_used": used_tok})
        res.update(eval_mod.summarize_generation_quality(src, hyp, tgt_lang=tgt_lang))

        if use_comet and comet_model_obj is not None:
            try:
                res["comet"] = eval_mod.comet_score(
                    comet_model_obj,
                    src,
                    hyp,
                    ref,
                    batch_size=metric_batch_size,
                    device=device,
                )
            except Exception as e:
                res["comet"] = None
                res["comet_error"] = str(e)

        if use_cometkiwi and cometkiwi_model_obj is not None:
            try:
                res["cometkiwi"] = eval_mod.cometkiwi_score(
                    cometkiwi_model_obj,
                    src,
                    hyp,
                    batch_size=metric_batch_size,
                    device=device,
                )
            except Exception as e:
                res["cometkiwi"] = None
                res["cometkiwi_error"] = str(e)

        if use_bertscore:
            try:
                bs, valid_rate = eval_mod.bertscore_f1_safe(
                    hyp,
                    ref,
                    lang=tgt_lang,
                    device=device if str(device).startswith("cuda") else "cpu",
                    batch_size=max(1, min(metric_batch_size, 32)),
                    model_type=bertscore_model_type,
                )
                res["bertscore_f1"] = bs
                res["bertscore_valid_rate"] = valid_rate
            except Exception as e:
                res["bertscore_f1"] = None
                res["bertscore_error"] = str(e)

        if preds_path:
            ensure_dir(os.path.dirname(preds_path) or ".")
            with open(preds_path, "w", encoding="utf-8") as f:
                for s, r, h in zip(src, ref, hyp):
                    row = {"src": s, "ref": r, "hyp": h}
                    row.update(eval_mod.per_example_flags(s, h, tgt_lang=tgt_lang))
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

    except Exception as e:
        res["bleu"] = None
        res["chrf2"] = None
        res["ter"] = None
        res["bleu_tokenizer_used"] = None
        res["eval_error"] = str(e)
    finally:
        if loaded is not None:
            try:
                del loaded.model
            except Exception:
                pass
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return res


def run_qualitative_eval(
    eval_mod,
    base_model_name: str,
    model_dir: str,
    device: str,
    bleu_tokenizer: str,
    num_beams: int,
    length_penalty: float,
    max_source_length: int,
    max_gen_len: int,
    min_gen_len: int,
    use_comet: bool,
    use_cometkiwi: bool,
    comet_model_obj,
    cometkiwi_model_obj,
    metric_batch_size: int,
    out_csv: str,
    do_ja_to_en: bool,
    prompt_style: str,
    causal_repetition_penalty: float,
    trust_remote_code: bool,
    retry_on_bad: bool,
    no_repeat_ngram_size: int,
) -> None:
    enja, jaen = eval_mod.curated_qualitative_pairs()
    rows: List[Dict[str, Any]] = []

    loaded = eval_mod.load_model_and_tokenizer(
        model_name=model_dir,
        device=device,
        trust_remote_code=trust_remote_code,
        load_in_8bit=False,
        load_in_4bit=False,
    )
    try:
        def run_direction(src_lang: str, tgt_lang: str, pairs: List[Dict[str, str]], direction_name: str) -> None:
            print(f"\n========== QUALITATIVE ({direction_name}) ==========")
            src_texts = [ex["src"] for ex in pairs]
            refs = [ex["ref"] for ex in pairs]

            if loaded.model_kind == "seq2seq":
                cfg = eval_mod.infer_lang_config(base_model_name, src=src_lang, tgt=tgt_lang, tok=loaded.tokenizer)
                hyps = eval_mod.generate_translations_seq2seq(
                    model=loaded.model,
                    tokenizer=loaded.tokenizer,
                    src_texts=src_texts,
                    batch_size=min(8, len(src_texts)),
                    max_source_length=max_source_length,
                    max_gen_len=max_gen_len,
                    min_gen_len=min_gen_len,
                    num_beams=num_beams,
                    length_penalty=length_penalty,
                    cfg=cfg,
                )
            else:
                hyps = eval_mod.generate_translations_causal(
                    model_name=base_model_name,
                    model=loaded.model,
                    tokenizer=loaded.tokenizer,
                    src_texts=src_texts,
                    batch_size=min(8, len(src_texts)),
                    max_source_length=max_source_length,
                    max_gen_len=max_gen_len,
                    min_gen_len=min_gen_len,
                    num_beams=num_beams,
                    length_penalty=length_penalty,
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    prompt_style=prompt_style,
                    repetition_penalty=causal_repetition_penalty,
                    retry_on_bad=retry_on_bad,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                )

            comet_segs = None
            kiwi_segs = None
            if use_comet and comet_model_obj is not None:
                try:
                    data = [{"src": s, "mt": m, "ref": r} for s, m, r in zip(src_texts, hyps, refs)]
                    comet_segs = eval_mod._comet_predict_segment_scores(comet_model_obj, data, batch_size=metric_batch_size, device=device)
                except Exception:
                    comet_segs = None
            if use_cometkiwi and cometkiwi_model_obj is not None:
                try:
                    data = [{"src": s, "mt": m} for s, m in zip(src_texts, hyps)]
                    kiwi_segs = eval_mod._comet_predict_segment_scores(cometkiwi_model_obj, data, batch_size=metric_batch_size, device=device)
                except Exception:
                    kiwi_segs = None

            print(f"\n--- Model: {base_model_name} ---")
            for i, ex in enumerate(pairs):
                hyp = hyps[i]
                flags = eval_mod.per_example_flags(ex["src"], hyp, tgt_lang=tgt_lang)
                m = eval_mod.sentence_metrics(hyp, ex["ref"], bleu_tokenizer=bleu_tokenizer) if hyp else {
                    "bleu": 0.0,
                    "chrf2": 0.0,
                    "ter": 100.0,
                    "bleu_tok_used": bleu_tokenizer,
                }
                comet_i = comet_segs[i] if comet_segs is not None else None
                kiwi_i = kiwi_segs[i] if kiwi_segs is not None else None

                print(f"\n[{direction_name} | {ex['example_type']}]")
                print(f"SRC: {ex['src']}")
                print(f"REF: {ex['ref']}")
                print(f"HYP: {hyp}")
                flag_msgs = []
                if flags.get("is_empty"):
                    flag_msgs.append("empty")
                if flags.get("is_exact_source_copy"):
                    flag_msgs.append("source-copy")
                if not flags.get("target_script_ok", 1):
                    flag_msgs.append("target-script-mismatch")
                if flags.get("is_refusal"):
                    flag_msgs.append("refusal")
                if flags.get("is_degenerate"):
                    flag_msgs.append("degenerate")
                msg = f"BLEU={m['bleu']:.2f} chrF2={m['chrf2']:.2f} TER={m['ter']:.2f} (tok={m['bleu_tok_used']})"
                if comet_i is not None:
                    msg += f" COMET={comet_i:.4f}"
                if kiwi_i is not None:
                    msg += f" Kiwi={kiwi_i:.4f}"
                if flag_msgs:
                    msg += f" FLAGS={','.join(flag_msgs)}"
                print(msg)

                row = {
                    "direction": direction_name,
                    "example_id": i + 1,
                    "example_type": ex["example_type"],
                    "model": base_model_name,
                    "model_dir": model_dir,
                    "src": ex["src"],
                    "ref": ex["ref"],
                    "hyp": hyp,
                    "bleu": m["bleu"],
                    "chrf2": m["chrf2"],
                    "ter": m["ter"],
                    "bleu_tok_used": m["bleu_tok_used"],
                }
                row.update(flags)
                if comet_i is not None:
                    row["comet_seg"] = float(comet_i)
                if kiwi_i is not None:
                    row["cometkiwi_seg"] = float(kiwi_i)
                rows.append(row)

        run_direction("en", "ja", enja, "en->ja")
        if do_ja_to_en:
            run_direction("ja", "en", jaen, "ja->en")

    finally:
        try:
            del loaded.model
        except Exception:
            pass
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    ensure_dir(os.path.dirname(out_csv) or ".")
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8")
    print(f"\n[OK] wrote qualitative CSV: {out_csv}\n")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser()

    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--curriculum_path", type=str, required=True)
    p.add_argument("--model_name", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--eval_script_path", type=str, default=None)

    p.add_argument("--src_lang", type=str, default="en")
    p.add_argument("--tgt_lang", type=str, default="ja")
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--trust_remote_code", action="store_true")
    p.add_argument("--load_in_4bit", action="store_true")
    p.add_argument("--load_in_8bit", action="store_true")
    p.add_argument("--gradient_checkpointing", action="store_true")

    p.add_argument("--max_steps", type=int, required=True)
    p.add_argument("--per_device_train_batch_size", type=int, default=8)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--learning_rate", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--lr_scheduler_type", type=str, default="linear")
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--logging_steps", type=int, default=20)
    p.add_argument("--save_steps", type=int, default=250)
    p.add_argument("--save_total_limit", type=int, default=2)
    p.add_argument("--dataloader_num_workers", type=int, default=2)

    p.add_argument("--max_source_length", type=int, default=256)
    p.add_argument("--max_target_length", type=int, default=128)

    p.add_argument("--prompt_style", choices=["auto", "chat", "plain", "fewshot"], default="auto")
    p.add_argument("--causal_repetition_penalty", type=float, default=1.05)
    p.add_argument("--no_repeat_ngram_size", type=int, default=3)
    p.add_argument("--disable_retry_on_bad", action="store_true")

    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--lora_bias", type=str, default="none")
    p.add_argument("--lora_target_modules", type=str, default="auto",
                   help="Comma-separated module names, or 'auto'.")

    p.add_argument("--eval_train", action="store_true")
    p.add_argument("--eval_test", action="store_true")
    p.add_argument("--max_train_examples", type=int, default=-1)
    p.add_argument("--max_test_examples", type=int, default=-1)

    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--eval_max_source_length", type=int, default=256)
    p.add_argument("--eval_max_gen_len", type=int, default=128)
    p.add_argument("--eval_min_gen_len", type=int, default=1)
    p.add_argument("--num_beams", type=int, default=1)
    p.add_argument("--length_penalty", type=float, default=1.0)

    p.add_argument("--bleu_tokenizer", type=str, default="ja-mecab")
    p.add_argument("--use_comet", action="store_true")
    p.add_argument("--comet_model", type=str, default="Unbabel/wmt22-comet-da")
    p.add_argument("--use_cometkiwi", action="store_true")
    p.add_argument("--cometkiwi_model", type=str, default="Unbabel/wmt23-cometkiwi-da-xl")
    p.add_argument("--metric_batch_size", type=int, default=32)
    p.add_argument("--use_bertscore", action="store_true")
    p.add_argument("--bertscore_model_type", type=str, default=None)

    p.add_argument("--do_qualitative", action="store_true")
    p.add_argument("--qual_do_ja_to_en", action="store_true")

    args = p.parse_args()

    maybe_set_matmul_precision()
    set_all_seeds(args.seed)

    paths = make_run_paths(args.output_dir)
    ensure_dir(paths.output_dir)
    ensure_dir(paths.preds_dir)

    eval_script_path = resolve_eval_script_path(args.eval_script_path)
    eval_mod = import_module_from_path("evaluate_causal", eval_script_path)

    model_name = eval_mod.normalize_model_name(args.model_name)

    train_ds = build_ordered_train_dataset(args.data_dir, args.curriculum_path)

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
    tokenizer.padding_side = "right"

    train_tok = build_tokenized_train_dataset(
        eval_mod=eval_mod,
        dataset=train_ds,
        tokenizer=tokenizer,
        model_name=model_name,
        src_lang=args.src_lang,
        tgt_lang=args.tgt_lang,
        prompt_style=args.prompt_style,
        max_source_length=args.max_source_length,
        max_target_length=args.max_target_length,
    )

    model = load_base_causal_model(
        model_name=model_name,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
    )

    if args.gradient_checkpointing:
        try:
            model.gradient_checkpointing_enable()
        except Exception:
            pass

    try:
        if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
            model.resize_token_embeddings(len(tokenizer))
    except Exception:
        pass

    if args.lora_target_modules.strip().lower() == "auto":
        lora_targets = choose_lora_target_modules(model)
    else:
        lora_targets = [x.strip() for x in args.lora_target_modules.split(",") if x.strip()]
        if not lora_targets:
            raise ValueError("--lora_target_modules produced an empty list.")

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias=args.lora_bias,
        task_type="CAUSAL_LM",
        target_modules=lora_targets,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    save_run_config(args, model_name, paths, curriculum_size=len(train_ds), lora_targets=lora_targets)

    collator = CausalSFTCollator(tokenizer)

    use_bf16 = bool(str(args.device).startswith("cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    use_fp16 = bool(str(args.device).startswith("cuda") and not use_bf16)

    training_args = TrainingArguments(
        output_dir=paths.output_dir,
        overwrite_output_dir=True,
        do_train=True,
        do_eval=False,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        max_steps=args.max_steps,
        num_train_epochs=10_000,
        max_grad_norm=args.max_grad_norm,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=use_bf16,
        fp16=use_fp16,
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_pin_memory=bool(str(args.device).startswith("cuda")),
        report_to=[],
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
        group_by_length=False,
    )

    trainer = SequentialTrainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        tokenizer=tokenizer,
        data_collator=collator,
    )

    trainer.train()
    trainer.save_state()

    ensure_dir(paths.adapter_dir)
    model.save_pretrained(paths.adapter_dir)
    tokenizer.save_pretrained(paths.adapter_dir)
    save_training_log(trainer, paths.train_log_csv)
    print(f"[OK] saved LoRA adapter: {paths.adapter_dir}")
    print(f"[OK] wrote {paths.train_log_csv}")

    save_merged_model(
        base_model_name=model_name,
        adapter_dir=paths.adapter_dir,
        merged_dir=paths.merged_dir,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
    )
    print(f"[OK] saved merged model: {paths.merged_dir}")

    comet_model_obj = None
    cometkiwi_model_obj = None
    args.use_bertscore, bertscore_warn = eval_mod.prepare_bertscore(args.use_bertscore)
    if bertscore_warn:
        print(f"[WARN] {bertscore_warn}")

    if args.use_comet:
        try:
            comet_model_obj = eval_mod.load_comet_model(args.comet_model, device=args.device)
        except Exception as e:
            print(f"[WARN] Could not load COMET model '{args.comet_model}': {e}")
            args.use_comet = False
            comet_model_obj = None

    if args.use_cometkiwi:
        try:
            cometkiwi_model_obj = eval_mod.load_comet_model(args.cometkiwi_model, device=args.device)
        except Exception as e:
            print(f"[WARN] Could not load COMET-Kiwi model '{args.cometkiwi_model}': {e}")
            args.use_cometkiwi = False
            cometkiwi_model_obj = None

    splits: List[str] = []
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

    rows: List[Dict[str, Any]] = []
    for split in splits:
        max_ex = max_train if split == "train_sample" else max_test
        preds_path = os.path.join(paths.preds_dir, f"{split}.preds.jsonl")
        r = evaluate_model_dir(
            eval_mod=eval_mod,
            base_model_name=model_name,
            model_dir=paths.merged_dir,
            data_dir=args.data_dir,
            split=split,
            device=args.device,
            batch_size=args.eval_batch_size,
            metric_batch_size=args.metric_batch_size,
            max_source_length=args.eval_max_source_length,
            max_gen_len=args.eval_max_gen_len,
            min_gen_len=args.eval_min_gen_len,
            num_beams=args.num_beams,
            length_penalty=args.length_penalty,
            bleu_tokenizer=args.bleu_tokenizer,
            src_lang=args.src_lang,
            tgt_lang=args.tgt_lang,
            max_examples=max_ex,
            use_comet=args.use_comet and (comet_model_obj is not None),
            use_cometkiwi=args.use_cometkiwi and (cometkiwi_model_obj is not None),
            comet_model_obj=comet_model_obj,
            cometkiwi_model_obj=cometkiwi_model_obj,
            use_bertscore=args.use_bertscore,
            bertscore_model_type=args.bertscore_model_type,
            preds_path=preds_path,
            prompt_style=args.prompt_style,
            causal_repetition_penalty=args.causal_repetition_penalty,
            trust_remote_code=args.trust_remote_code,
            retry_on_bad=(not args.disable_retry_on_bad),
            no_repeat_ngram_size=args.no_repeat_ngram_size,
        )
        r["seed"] = int(args.seed)
        r["curriculum_path"] = args.curriculum_path
        r["ft_output_dir"] = paths.output_dir
        r["lora_adapter_dir"] = paths.adapter_dir
        r["merged_model_dir"] = paths.merged_dir
        r["base_model_name"] = model_name
        rows.append(r)

    df = pd.DataFrame(rows)
    cols_show = ["model", "split", "n", "bleu", "chrf2", "ter"]
    for extra in ["comet", "cometkiwi", "bertscore_f1", "bertscore_valid_rate"]:
        if extra in df.columns:
            cols_show.append(extra)
    for extra in [
        "empty_rate",
        "exact_source_copy_rate",
        "target_script_ok_rate",
        "refusal_rate",
        "degenerate_rate",
    ]:
        if extra in df.columns:
            cols_show.append(extra)
    if "eval_error" in df.columns:
        cols_show.append("eval_error")

    print("========== fine-tuned model eval metrics ==========")
    print(df[cols_show].to_string(index=False))
    df.to_csv(paths.metrics_csv, index=False)
    print(f"[OK] wrote {paths.metrics_csv}")

    if args.do_qualitative:
        run_qualitative_eval(
            eval_mod=eval_mod,
            base_model_name=model_name,
            model_dir=paths.merged_dir,
            device=args.device,
            bleu_tokenizer=args.bleu_tokenizer,
            num_beams=args.num_beams,
            length_penalty=args.length_penalty,
            max_source_length=args.eval_max_source_length,
            max_gen_len=args.eval_max_gen_len,
            min_gen_len=args.eval_min_gen_len,
            use_comet=args.use_comet and (comet_model_obj is not None),
            use_cometkiwi=args.use_cometkiwi and (cometkiwi_model_obj is not None),
            comet_model_obj=comet_model_obj,
            cometkiwi_model_obj=cometkiwi_model_obj,
            metric_batch_size=args.metric_batch_size,
            out_csv=paths.qual_csv,
            do_ja_to_en=args.qual_do_ja_to_en,
            prompt_style=args.prompt_style,
            causal_repetition_penalty=args.causal_repetition_penalty,
            trust_remote_code=args.trust_remote_code,
            retry_on_bad=(not args.disable_retry_on_bad),
            no_repeat_ngram_size=args.no_repeat_ngram_size,
        )


if __name__ == "__main__":
    main()
