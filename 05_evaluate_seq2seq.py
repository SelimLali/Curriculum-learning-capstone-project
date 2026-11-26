r"""Step 5, phase 1. Evaluate encoder-decoder MT models on EN->JA.

Default models: M2M100 418M and 1.2B, NLLB-200 distilled-600M and 1.3B, SeamlessM4T-v2-large
and MADLAD-400-3B. Metrics: BLEU (sacreBLEU, ja-mecab tokenization), chrF2, TER and,
optionally, COMET, COMET-Kiwi and BERTScore. --do_qualitative also translates five fixed
sentences (and five in the JA->EN direction with --qual_do_ja_to_en).

Outputs: --out_csv (one row per model and split) and one prediction file per model in
--preds_dir.

Example:
    python 05_evaluate_seq2seq.py --data_dir data/en-ja --eval_test --max_test_examples -1 \
        --batch_size 32 --num_beams 4 --use_comet --use_cometkiwi --metric_batch_size 32 \
        --out_csv runs/en-ja/baselines_seq2seq.csv --preds_dir runs/en-ja/baselines_seq2seq_preds
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
from tqdm import tqdm
from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from capstone.utils import ensure_dir

# Quieter logs from Hugging Face and from Lightning (used by COMET)
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

for name in ["pytorch_lightning", "lightning", "lightning.pytorch"]:
    logging.getLogger(name).setLevel(logging.WARNING)



# Helpers: language config per model family
@dataclass
class MTLangConfig:
    src_lang: str
    tgt_lang: str
    forced_bos_token_id: Optional[int] = None
    set_tokenizer_lang: bool = False
    prefix: str = ""  # used by some models (e.g., MADLAD) that want a target lang token in the input


def _map_nllb_code(x: str) -> str:
    return {"en": "eng_Latn", "ja": "jpn_Jpan"}.get(x, x)


def _map_seamless_code(x: str) -> str:
    # seamless-m4t-v2 uses ISO-639-3-ish short codes like "eng", "jpn", "fra"
    return {"en": "eng", "ja": "jpn"}.get(x, x)


def infer_lang_config(model_name: str, src: str, tgt: str, tok) -> MTLangConfig:
    """
    Returns how to configure tokenizer + forced_bos_token_id depending on model family.
    Works for:
      - M2M100 (forced_bos_token_id via tok.get_lang_id)
      - NLLB (forced_bos_token_id via tok.lang_code_to_id when available)
      - MADLAD (prefix <2xx> token to indicate target language)
      - Others: no forced BOS
    """
    name = model_name.lower()

    # MADLAD: each input must be prefixed with <2xx> where xx is the target language code.
    # For en/ja we will use <2en> / <2ja>
    if "madlad400" in name:
        tgt_code = tgt  # "en"/"ja" expected here
        prefix = f"<2{tgt_code}> "
        return MTLangConfig(src_lang=src, tgt_lang=tgt, forced_bos_token_id=None, set_tokenizer_lang=False, prefix=prefix)

    # M2M100
    if "m2m100" in name:
        forced = tok.get_lang_id(tgt) if hasattr(tok, "get_lang_id") else None
        return MTLangConfig(src_lang=src, tgt_lang=tgt, forced_bos_token_id=forced, set_tokenizer_lang=True)

    # NLLB
    if "nllb" in name:
        src_code = _map_nllb_code(src)
        tgt_code = _map_nllb_code(tgt)

        forced = None
        # best: tokenizer.lang_code_to_id exists on NLLB tokenizers
        if hasattr(tok, "lang_code_to_id") and isinstance(getattr(tok, "lang_code_to_id"), dict):
            forced = tok.lang_code_to_id.get(tgt_code, None)
        # fallback: convert token to id
        if forced is None and hasattr(tok, "convert_tokens_to_ids"):
            forced = tok.convert_tokens_to_ids(tgt_code)
            if forced is not None and hasattr(tok, "unk_token_id") and forced == tok.unk_token_id:
                forced = None

        return MTLangConfig(src_lang=src_code, tgt_lang=tgt_code, forced_bos_token_id=forced, set_tokenizer_lang=True)

    # default
    return MTLangConfig(src_lang=src, tgt_lang=tgt, forced_bos_token_id=None, set_tokenizer_lang=False)



# Model adapters for generation
def is_seamless(model_name: str) -> bool:
    return "seamless-m4t" in model_name.lower()


def load_mt_model_and_tokenizer(model_name: str, device: str):
    """
    Keep existing behavior for most models (AutoModelForSeq2SeqLM),
    but SeamlessM4T-v2 requires AutoProcessor + dedicated model class.
    """
    if is_seamless(model_name):
        from transformers import AutoProcessor, SeamlessM4Tv2ForTextToText

        processor = AutoProcessor.from_pretrained(model_name)
        model = SeamlessM4Tv2ForTextToText.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device.startswith("cuda") else None,
        )
        model.to(device)
        model.eval()
        return model, processor  # processor acts like tokenizer for seamless

    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device.startswith("cuda") else None,
    )
    model.to(device)
    model.eval()
    return model, tok


@torch.inference_mode()
def generate_translations_generic(
    model_name: str,
    model,
    tok_or_proc,
    src_texts: List[str],
    batch_size: int,
    max_source_length: int,
    max_gen_len: int,
    num_beams: int,
    length_penalty: float,
    cfg: MTLangConfig,
    device: str,
) -> List[str]:
    """
    One generation function that supports:
      - Standard seq2seq models (tok = AutoTokenizer)
      - SeamlessM4T-v2 (processor + SeamlessM4Tv2ForTextToText)
    """
    outs: List[str] = []

    if is_seamless(model_name):
        # Seamless: use processor(text=..., src_lang="eng", ...) and model.generate(tgt_lang="jpn", generate_speech=False)
        processor = tok_or_proc
        src_code = _map_seamless_code(cfg.src_lang)
        tgt_code = _map_seamless_code(cfg.tgt_lang)

        for i in tqdm(range(0, len(src_texts), batch_size), desc="generate"):
            batch = src_texts[i : i + batch_size]
            # prefix support (MADLAD not here, but keep consistent)
            batch = [cfg.prefix + x for x in batch]

            inputs = processor(text=batch, src_lang=src_code, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            gen = model.generate(
                **inputs,
                tgt_lang=tgt_code,
                max_new_tokens=max_gen_len,
                num_beams=num_beams,
                length_penalty=length_penalty,
            )
            # Seamless returns token IDs; decode with processor
            # gen shape can be [bs, 1, T] or [bs, T] depending on version
            decoded = []
            for j in range(gen.shape[0]):
                seq = gen[j]
                if seq.ndim == 2:
                    seq = seq[0]
                decoded.append(processor.decode(seq.tolist(), skip_special_tokens=True).strip())
            outs.extend(decoded)

        return outs

    # Standard seq2seq path
    tok = tok_or_proc

    # Set tokenizer language when needed (m2m/nllb)
    if cfg.set_tokenizer_lang:
        if hasattr(tok, "src_lang"):
            tok.src_lang = cfg.src_lang
        if hasattr(tok, "tgt_lang"):
            tok.tgt_lang = cfg.tgt_lang

    for i in tqdm(range(0, len(src_texts), batch_size), desc="generate"):
        batch = src_texts[i : i + batch_size]
        batch = [cfg.prefix + x for x in batch]  # MADLAD uses this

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


# -----------------------------
# BLEU / chrF2 / TER (sacrebleu)
# -----------------------------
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


def sentence_metrics(h: str, r: str, bleu_tokenizer: str) -> Dict[str, float]:
    """
    Sentence-level metrics for qualitative inspection.
    """
    import sacrebleu

    # Sentence BLEU
    used_tok = bleu_tokenizer
    try:
        bleu = sacrebleu.sentence_bleu(h, [r], tokenize=bleu_tokenizer).score
    except Exception:
        used_tok = "flores101"
        bleu = sacrebleu.sentence_bleu(h, [r], tokenize=used_tok).score

    chrf2 = sacrebleu.sentence_chrf(h, [r], word_order=2).score
    ter = sacrebleu.sentence_ter(h, [r]).score
    return {"bleu": float(bleu), "chrf2": float(chrf2), "ter": float(ter), "bleu_tok_used": used_tok}



# COMET wrappers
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


def _comet_predict_segment_scores(model, data: List[dict], batch_size: int, device: str) -> List[float]:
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
            if hasattr(out, "scores") and out.scores is not None:
                return [float(x) for x in out.scores]
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"COMET predict (segment scores) failed across tried APIs. Last error: {last_err}")









'''
def load_comet_model(model_name: str, device: str):
    from comet import download_model, load_from_checkpoint

    ckpt = download_model(model_name)
    model = load_from_checkpoint(ckpt)
    model.to(device)
    model.eval()
    return model
'''


def load_comet_model(model_name: str, device: str):
    """
    Robust loader:
    1) try COMET registry download_model(model_name)
    2) if KeyError (model not in registry), fallback to direct HF download of checkpoints/model.ckpt
    """
    from comet import download_model, load_from_checkpoint

    # 1) Try official COMET registry
    try:
        ckpt = download_model(model_name)
        model = load_from_checkpoint(ckpt)
        model.to(device)
        model.eval()
        return model
    except KeyError:
        pass  # fall back below
    except Exception:
        # other failures (network etc.) still fall back
        pass

    # 2) Fallback: download directly from Hugging Face Hub
    try:
        from huggingface_hub import hf_hub_download
    except Exception as e:
        raise RuntimeError(
            "Need huggingface_hub to download COMET models directly. "
            "Install/upgrade it with: pip install -U huggingface_hub"
        ) from e

    # Most Unbabel COMET / Kiwi checkpoints are stored here
    candidates = [
        "checkpoints/model.ckpt",
        "model.ckpt",
    ]

    last_err = None
    for filename in candidates:
        try:
            ckpt_path = hf_hub_download(
                repo_id=model_name,
                filename=filename,
                token=True,              # use the Hugging Face login (gated COMET-Kiwi models)
                local_files_only=False,  # allow downloading
                force_download=False,    # set to True to download again
                )
            model = load_from_checkpoint(ckpt_path)
            model.to(device)
            model.eval()
            return model
        except Exception as e:
            if "403" in str(e) and "gated" in str(e).lower():
                raise RuntimeError(
                    "403 from HuggingFace Hub. Your token likely lacks permission for public gated repos. "
                    "Go to HF Settings -> Access Tokens and enable 'public gated repositories' for your token "
                    "or use a Classic token."
                ) from e
            last_err = e
            continue

    raise RuntimeError(
        f"Failed to load COMET model '{model_name}' via both COMET registry and HF direct download. "
        f"Last error: {last_err}"
    )













def comet_score(model, src: List[str], mt: List[str], ref: List[str], batch_size: int, device: str) -> float:
    data = [{"src": s, "mt": m, "ref": r} for s, m, r in zip(src, mt, ref)]
    return _comet_predict_system_score(model, data, batch_size=batch_size, device=device)


def cometkiwi_score(model, src: List[str], mt: List[str], batch_size: int, device: str) -> float:
    data = [{"src": s, "mt": m} for s, m in zip(src, mt)]
    return _comet_predict_system_score(model, data, batch_size=batch_size, device=device)


# BERTScore (semantic-ish)
def bertscore_f1(hyp: List[str], ref: List[str], lang: str = "ja") -> float:
    from bert_score import score as bert_score

    P, R, F1 = bert_score(hyp, ref, lang=lang, verbose=False)
    return float(F1.mean().item())



# Eval one model on one split
def eval_model_on_split(
    model_name: str,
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
    use_bertscore: bool,
    preds_path: Optional[str],
) -> Dict:
    ds = load_from_disk(f"{data_dir}/{split}")
    if max_examples is not None:
        ds = ds.select(range(min(int(max_examples), len(ds))))

    src = list(ds["src"])
    ref = list(ds["tgt"])

    model, tok_or_proc = load_mt_model_and_tokenizer(model_name, device=device)
    cfg = infer_lang_config(model_name, src=src_lang, tgt=tgt_lang, tok=(tok_or_proc if not is_seamless(model_name) else None))

    hyp = generate_translations_generic(
        model_name=model_name,
        model=model,
        tok_or_proc=tok_or_proc,
        src_texts=src,
        batch_size=batch_size,
        max_source_length=max_source_length,
        max_gen_len=max_gen_len,
        num_beams=num_beams,
        length_penalty=length_penalty,
        cfg=cfg,
        device=device,
    )

    bleu, chrf2, ter, used_tok = bleu_chrf_ter(hyp, ref, bleu_tokenizer)

    res: Dict = {
        "model": model_name,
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

    if use_comet:
        try:
            res["comet"] = comet_score(comet_model_obj, src, hyp, ref, batch_size=metric_batch_size, device=device)
        except Exception as e:
            res["comet"] = None
            res["comet_error"] = str(e)

    if use_cometkiwi:
        try:
            res["cometkiwi"] = cometkiwi_score(cometkiwi_model_obj, src, hyp, batch_size=metric_batch_size, device=device)
        except Exception as e:
            res["cometkiwi"] = None
            res["cometkiwi_error"] = str(e)

    if use_bertscore:
        try:
            res["bertscore_f1"] = bertscore_f1(hyp, ref, lang=tgt_lang)
        except Exception as e:
            res["bertscore_f1"] = None
            res["bertscore_error"] = str(e)

    if preds_path:
        ensure_dir(os.path.dirname(preds_path) or ".")
        with open(preds_path, "w", encoding="utf-8") as f:
            for s, r, h in zip(src, ref, hyp):
                f.write(json.dumps({"src": s, "ref": r, "hyp": h}, ensure_ascii=False) + "\n")

    # free VRAM between models
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return res



# Qualitative inspection
def qualitative_inspection(
    models: List[str],
    device: str,
    bleu_tokenizer: str,
    num_beams: int,
    length_penalty: float,
    max_source_length: int,
    max_gen_len: int,
    use_comet: bool,
    use_cometkiwi: bool,
    comet_model_obj,
    cometkiwi_model_obj,
    metric_batch_size: int,
    out_csv: str,
    do_ja_to_en: bool,
):
    """
    5 EN->JA sentences (+ refs) always.
    Optionally 5 JA->EN (+ refs).
    Saves one CSV with per-sentence/per-model metrics and prints a readable inspection.
    """
    # 5 EN->JA (varied)
    enja = [
        ("The weather is nice today.", "今日は天気がいいですね。"),
        ("Please submit the report by Friday afternoon.", "レポートは金曜日の午後までに提出してください。"),
        ("He apologized for the mistake, but the damage had already been done.", "彼はそのミスを謝ったが、被害はすでに出ていた。"),
        ("If we don't address this issue now, it will become much harder to fix later.", "今この問題に対処しなければ、後で解決するのはずっと難しくなる。"),
        ("Despite the rapid progress in AI, we still struggle to align models with human values.", "AIは急速に進歩しているにもかかわらず、モデルを人間の価値観に整合させることは依然として難しい。"),
    ]

    # 5 JA->EN (optional)
    jaen = [
        ("今日は早起きして散歩に出かけた。", "I woke up early today and went out for a walk."),
        ("この問題を放置すると、後で大きなトラブルになる可能性がある。", "If we leave this problem unattended, it could cause major trouble later."),
        ("彼は約束を守らなかったので、私は少しがっかりした。", "He didn't keep his promise, so I was a little disappointed."),
        ("新しい政策は来月から施行され、すべての社員に適用される。", "The new policy will take effect next month and apply to all employees."),
        ("研究の再現性を高めるために、コードとデータを公開した。", "To improve reproducibility of the research, we released the code and data."),
    ]

    rows = []

    def run_direction(src_lang: str, tgt_lang: str, pairs: List[Tuple[str, str]], direction_name: str):
        print(f"\n========== QUALITATIVE ({direction_name}) ==========\n")

        src_texts = [s for s, _ in pairs]
        refs = [r for _, r in pairs]

        # translate with each model
        for model_name in models:
            model, tok_or_proc = load_mt_model_and_tokenizer(model_name, device=device)
            cfg = infer_lang_config(model_name, src=src_lang, tgt=tgt_lang, tok=(tok_or_proc if not is_seamless(model_name) else None))

            hyps = generate_translations_generic(
                model_name=model_name,
                model=model,
                tok_or_proc=tok_or_proc,
                src_texts=src_texts,
                batch_size=min(8, len(src_texts)),
                max_source_length=max_source_length,
                max_gen_len=max_gen_len,
                num_beams=num_beams,
                length_penalty=length_penalty,
                cfg=cfg,
                device=device,
            )

            # COMET segment scores
            comet_segs = None
            kiwi_segs = None
            if use_comet and comet_model_obj is not None:
                try:
                    data = [{"src": s, "mt": m, "ref": r} for s, m, r in zip(src_texts, hyps, refs)]
                    comet_segs = _comet_predict_segment_scores(comet_model_obj, data, batch_size=metric_batch_size, device=device)
                except Exception:
                    comet_segs = None

            if use_cometkiwi and cometkiwi_model_obj is not None:
                try:
                    data = [{"src": s, "mt": m} for s, m in zip(src_texts, hyps)]
                    kiwi_segs = _comet_predict_segment_scores(cometkiwi_model_obj, data, batch_size=metric_batch_size, device=device)
                except Exception:
                    kiwi_segs = None

            # print inspection
            print(f"--- Model: {model_name} ---")
            for i, (src, ref) in enumerate(pairs):
                hyp = hyps[i]
                m = sentence_metrics(hyp, ref, bleu_tokenizer=bleu_tokenizer)
                comet_i = comet_segs[i] if comet_segs is not None else None
                kiwi_i = kiwi_segs[i] if kiwi_segs is not None else None

                print(f"\n[{direction_name} ex {i+1}]")
                print(f"SRC: {src}")
                print(f"REF: {ref}")
                print(f"HYP: {hyp}")
                print(f"BLEU={m['bleu']:.2f} chrF2={m['chrf2']:.2f} TER={m['ter']:.2f} (tok={m['bleu_tok_used']})"
                      + (f" COMET={comet_i:.4f}" if comet_i is not None else "")
                      + (f" Kiwi={kiwi_i:.4f}" if kiwi_i is not None else ""))

                row = {
                    "direction": direction_name,
                    "example_id": i + 1,
                    "model": model_name,
                    "src": src,
                    "ref": ref,
                    "hyp": hyp,
                    "bleu": m["bleu"],
                    "chrf2": m["chrf2"],
                    "ter": m["ter"],
                    "bleu_tok_used": m["bleu_tok_used"],
                }
                if comet_i is not None:
                    row["comet_seg"] = float(comet_i)
                if kiwi_i is not None:
                    row["cometkiwi_seg"] = float(kiwi_i)

                rows.append(row)

            # free VRAM
            del model
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

    run_direction("en", "ja", enja, "en->ja")
    if do_ja_to_en:
        run_direction("ja", "en", jaen, "ja->en")

    ensure_dir(os.path.dirname(out_csv) or ".")
    dfq = pd.DataFrame(rows)
    dfq.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"\n[OK] wrote qualitative CSV: {out_csv}\n")


# -----------------------------
# Main
# -----------------------------
def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--model",
        type=str,
        action="append",
        default=None,
        help="Baseline model name on HF Hub. Can be passed multiple times.",
    )
    p.add_argument("--data_dir", type=str, required=True)

    # language pair (kept explicit)
    p.add_argument("--src_lang", type=str, default="en")
    p.add_argument("--tgt_lang", type=str, default="ja")

    # splits
    p.add_argument("--eval_train", action="store_true", help="Evaluate on train_sample.")
    p.add_argument("--eval_test", action="store_true", help="Evaluate on test.")
    p.add_argument("--max_train_examples", type=int, default=5000, help="Cap train_sample size for eval (default 5000). Use -1 for full.")
    p.add_argument("--max_test_examples", type=int, default=-1, help="Cap test size for eval. Use -1 for full.")

    # device + generation
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_source_length", type=int, default=256)
    p.add_argument("--max_gen_len", type=int, default=128)
    p.add_argument("--num_beams", type=int, default=4)
    p.add_argument("--length_penalty", type=float, default=1.0)

    # metrics
    p.add_argument("--bleu_tokenizer", type=str, default="ja-mecab")
    p.add_argument("--use_comet", action="store_true")
    p.add_argument("--use_cometkiwi", action="store_true")
    p.add_argument("--comet_model", type=str, default="Unbabel/wmt22-comet-da")
    p.add_argument("--cometkiwi_model", type=str, default="Unbabel/wmt23-cometkiwi-da-xl")
    p.add_argument("--metric_batch_size", type=int, default=8)
    p.add_argument("--use_bertscore", action="store_true")

    # outputs
    p.add_argument("--out_csv", type=str, required=True)
    p.add_argument("--preds_dir", type=str, default=None)

    # qualitative
    p.add_argument("--do_qualitative", action="store_true", help="Run qualitative inspection on 5 classic sentences.")
    p.add_argument("--qual_out_csv", type=str, default="runs/en-ja/qualitative_inspection.csv")
    p.add_argument("--qual_do_ja_to_en", action="store_true", help="Also run JA->EN qualitative inspection (optional).")

    args = p.parse_args()

    # defaults
    if args.model is None or len(args.model) == 0:
        args.model = [
            "facebook/m2m100_418M",
            "facebook/m2m100_1.2B",
            "facebook/nllb-200-distilled-600M",
            "facebook/nllb-200-1.3B",
            "facebook/seamless-m4t-v2-large",
            "google/madlad400-3b-mt",
        ]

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

    # Load COMET models once per run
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

    rows = []
    for model_name in args.model:
        for split in splits:
            max_ex = max_train if split == "train_sample" else max_test

            preds_path = None
            if args.preds_dir:
                ensure_dir(args.preds_dir)
                safe_name = model_name.replace("/", "__")
                preds_path = os.path.join(args.preds_dir, f"{safe_name}.{split}.preds.jsonl")

            r = eval_model_on_split(
                model_name=model_name,
                data_dir=args.data_dir,
                split=split,
                device=args.device,
                batch_size=args.batch_size,
                metric_batch_size=args.metric_batch_size,
                max_source_length=args.max_source_length,
                max_gen_len=args.max_gen_len,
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
                preds_path=preds_path,
            )
            rows.append(r)

    df = pd.DataFrame(rows)

    cols_show = ["model", "split", "n", "bleu", "chrf2", "ter"]
    if "comet" in df.columns:
        cols_show.append("comet")
    if "cometkiwi" in df.columns:
        cols_show.append("cometkiwi")
    if "bertscore_f1" in df.columns:
        cols_show.append("bertscore_f1")
    print(df[cols_show].to_string(index=False))

    ensure_dir(os.path.dirname(args.out_csv) or ".")
    df.to_csv(args.out_csv, index=False)
    print(f"[OK] wrote {args.out_csv}")

    # qualitative inspection
    if args.do_qualitative:
        qualitative_inspection(
            models=args.model,
            device=args.device,
            bleu_tokenizer=args.bleu_tokenizer,
            num_beams=args.num_beams,
            length_penalty=args.length_penalty,
            max_source_length=args.max_source_length,
            max_gen_len=args.max_gen_len,
            use_comet=args.use_comet and (comet_model_obj is not None),
            use_cometkiwi=args.use_cometkiwi and (cometkiwi_model_obj is not None),
            comet_model_obj=comet_model_obj,
            cometkiwi_model_obj=cometkiwi_model_obj,
            metric_batch_size=args.metric_batch_size,
            out_csv=args.qual_out_csv,
            do_ja_to_en=args.qual_do_ja_to_en,
        )


if __name__ == "__main__":
    main()