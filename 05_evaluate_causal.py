r"""Step 5, phase 2. Evaluate causal base language models on EN->JA translation.

Default models: Qwen3-0.6B-Base, Qwen3-1.7B-Base, Gemma-3-270m, Gemma-3-1b-pt, Llama-3.2-1B and
Llama-3.2-3B (encoder-decoder models such as NLLB also work). With --prompt_style auto, Qwen3
and Gemma models get a few-shot translation prompt and Llama-3.2 models their chat template;
the translation is read from <translation>...</translation> tags and cleaned, and a bad
output is retried once with another prompt style.

Metrics: BLEU (sacreBLEU, ja-mecab tokenization), chrF2, TER and, optionally, COMET,
COMET-Kiwi and BERTScore, plus output diagnostics: empty outputs, exact copies of the source,
target-script validity, refusals and degenerate outputs.

Outputs: --out_csv (one row per model and split) and per-model predictions in --preds_dir.
06_finetune_lora_causal.py imports this file to reuse its prompts and evaluation.

Example:
    python 05_evaluate_causal.py --data_dir data/en-ja --eval_test --max_test_examples -1 \
        --use_comet --use_cometkiwi --use_bertscore \
        --out_csv runs/en-ja/baselines_causal.csv --preds_dir runs/en-ja/baselines_causal_preds
"""
from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
import torch
from datasets import load_from_disk
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

from capstone.utils import ensure_dir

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
# Language helpers / regexes
# -----------------------------------------------------------------------------
LANG_NAME = {
    "en": "English",
    "ja": "Japanese",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "it": "Italian",
    "ko": "Korean",
    "zh": "Chinese",
}

RE_JA_CHAR = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff66-\uff9d]")
RE_LATIN_CHAR = re.compile(r"[A-Za-z]")
RE_SPECIAL_TOKEN = re.compile(r"<\|[^|>]+\|>")
RE_THINK_BLOCK = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
RE_CODE_FENCE = re.compile(r"^```(?:[a-zA-Z0-9_+.-]+)?\s*|\s*```$", flags=re.MULTILINE)
RE_TRANSLATION_TAG = re.compile(r"</?translation>", flags=re.IGNORECASE)
RE_GENERIC_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9:_-]*(?:\s+[^<>]{0,100})?>")
RE_HTML_BR = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
RE_NUMERIC_BULLET = re.compile(r"^\s*(?:[-*•]|\(?\d+[\).]|[A-Za-z][\).])\s+")
RE_LONG_DIGIT_RUN = re.compile(r"\d{8,}")
RE_MULTI_SPACE = re.compile(r"[ \t]+")
RE_MULTI_NEWLINE = re.compile(r"\n\s*\n+")

META_LINE_PATTERNS = [
    re.compile(p, flags=re.IGNORECASE)
    for p in [
        r"\btranslate\b",
        r"\btranslation\b",
        r"\btranslator\b",
        r"\bsource\b",
        r"\btarget\b",
        r"\buser\b",
        r"\bexplanation\b",
        r"\bnotes?\b",
        r"\bcommentary\b",
        r"\balternative\b",
        r"\bchapter\b",
        r"\bexample\b",
        r"\breturn only\b",
        r"\bthe user wants\b",
        r"\blet'?s\b",
        r"\bokay\b",
        r"\bhere(?:'s| is)\b",
        r"\bI should\b",
        r"\bI will\b",
        r"\bthe original\b",
        r"^##",
        r"^#+\s*answer",
        r"^chinese\s*:",
        r"^english\s*:",
        r"^japanese\s*:",
    ]
]

REFUSAL_PATTERNS = [
    re.compile(p, flags=re.IGNORECASE)
    for p in [
        r"\bsorry\b",
        r"\bI can't\b",
        r"\bcannot\b",
        r"\bcan't help\b",
        r"\bunable\b",
        r"\bnot able\b",
        r"ごめんなさい",
        r"申し訳",
        r"翻訳できません",
        r"できません",
    ]
]

# -----------------------------------------------------------------------------
# Dataclasses
# -----------------------------------------------------------------------------
@dataclass
class MTLangConfig:
    src_lang: str
    tgt_lang: str
    forced_bos_token_id: Optional[int] = None
    set_tokenizer_lang: bool = False
    prefix: str = ""


@dataclass
class LoadedModel:
    model_name: str
    normalized_model_name: str
    model_kind: str  # seq2seq | causal
    model: object
    tokenizer: object


# -----------------------------------------------------------------------------
# Model-name normalization and family helpers
# -----------------------------------------------------------------------------
def normalize_model_name(name: str) -> str:
    raw = str(name).strip()
    raw = re.sub(r"\s*/\s*", "/", raw)
    raw = re.sub(r"\s+", " ", raw)
    low = raw.lower()

    alias = {
        "qwen/qwen3-0.6b": "Qwen/Qwen3-0.6B-Base",
        "qwen/qwen3-0.6b-base": "Qwen/Qwen3-0.6B-Base",
        "qwen/qwen3-1.7b": "Qwen/Qwen3-1.7B-Base",
        "qwen/qwen3-1.7b-base": "Qwen/Qwen3-1.7B-Base",
        "google/gemma-3-270m": "google/gemma-3-270m",
        "google/gemma-3-1b": "google/gemma-3-1b-pt",
        "google/gemma-3-1b-pt": "google/gemma-3-1b-pt",
        "meta-llama/llama-3.2-1b": "meta-llama/Llama-3.2-1B",
        "meta-llama/llama-3.2-3b": "meta-llama/Llama-3.2-3B",
        "openai-community/gpt2-medium": "openai-community/gpt2-medium",
        "openai-community/gpt2-xl": "openai-community/gpt2-xl",
    }
    return alias.get(low, raw)


def is_qwen3_family(model_name: str) -> bool:
    n = normalize_model_name(model_name).lower()
    return n.startswith("qwen/qwen3")


def is_gemma_family(model_name: str) -> bool:
    n = normalize_model_name(model_name).lower()
    return "gemma" in n


def is_llama_family(model_name: str) -> bool:
    n = normalize_model_name(model_name).lower()
    return "llama-3.2" in n


def is_gpt2_family(model_name: str) -> bool:
    n = normalize_model_name(model_name).lower()
    return "gpt2" in n


# -----------------------------------------------------------------------------
# Encoder-decoder MT models (M2M100, NLLB, MADLAD-400)
# -----------------------------------------------------------------------------
def _map_nllb_code(x: str) -> str:
    return {"en": "eng_Latn", "ja": "jpn_Jpan"}.get(x, x)


def infer_lang_config(model_name: str, src: str, tgt: str, tok) -> MTLangConfig:
    name = model_name.lower()

    if "madlad400" in name:
        prefix = f"<2{tgt}> "
        return MTLangConfig(src_lang=src, tgt_lang=tgt, forced_bos_token_id=None, set_tokenizer_lang=False, prefix=prefix)

    if "m2m100" in name:
        forced = tok.get_lang_id(tgt) if hasattr(tok, "get_lang_id") else None
        return MTLangConfig(src_lang=src, tgt_lang=tgt, forced_bos_token_id=forced, set_tokenizer_lang=True)

    if "nllb" in name:
        src_code = _map_nllb_code(src)
        tgt_code = _map_nllb_code(tgt)
        forced = None
        if hasattr(tok, "lang_code_to_id") and isinstance(getattr(tok, "lang_code_to_id"), dict):
            forced = tok.lang_code_to_id.get(tgt_code, None)
        if forced is None and hasattr(tok, "convert_tokens_to_ids"):
            forced = tok.convert_tokens_to_ids(tgt_code)
            if forced is not None and hasattr(tok, "unk_token_id") and forced == tok.unk_token_id:
                forced = None
        return MTLangConfig(src_lang=src_code, tgt_lang=tgt_code, forced_bos_token_id=forced, set_tokenizer_lang=True)

    return MTLangConfig(src_lang=src, tgt_lang=tgt, forced_bos_token_id=None, set_tokenizer_lang=False)


# -----------------------------------------------------------------------------
# Loading models
# -----------------------------------------------------------------------------
def _pick_torch_dtype(device: str):
    if not device.startswith("cuda"):
        return None
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _maybe_make_quant_config(load_in_8bit: bool, load_in_4bit: bool, device: str):
    if not device.startswith("cuda"):
        return None
    if not (load_in_8bit or load_in_4bit):
        return None
    try:
        from transformers import BitsAndBytesConfig
    except Exception as e:
        raise RuntimeError(
            "Requested 8-bit / 4-bit loading but BitsAndBytesConfig is unavailable. "
            "Install bitsandbytes and a compatible transformers version."
        ) from e

    if load_in_8bit and load_in_4bit:
        raise ValueError("Choose only one of --load_in_8bit or --load_in_4bit")

    if load_in_8bit:
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)


def load_model_and_tokenizer(
    model_name: str,
    device: str,
    trust_remote_code: bool,
    load_in_8bit: bool,
    load_in_4bit: bool,
) -> LoadedModel:
    normalized = normalize_model_name(model_name)
    cfg = AutoConfig.from_pretrained(normalized, trust_remote_code=trust_remote_code)
    tok = AutoTokenizer.from_pretrained(normalized, use_fast=True, trust_remote_code=trust_remote_code)

    quant_config = _maybe_make_quant_config(load_in_8bit=load_in_8bit, load_in_4bit=load_in_4bit, device=device)
    torch_dtype = _pick_torch_dtype(device)

    common_kwargs = {"trust_remote_code": trust_remote_code}
    if torch_dtype is not None and quant_config is None:
        common_kwargs["torch_dtype"] = torch_dtype
    if quant_config is not None:
        common_kwargs["quantization_config"] = quant_config
        common_kwargs["device_map"] = "auto"

    if getattr(cfg, "is_encoder_decoder", False):
        model = AutoModelForSeq2SeqLM.from_pretrained(normalized, **common_kwargs)
        if quant_config is None:
            model.to(device)
        model.eval()
        return LoadedModel(model_name, normalized, "seq2seq", model, tok)

    if tok.pad_token_id is None:
        if tok.eos_token is not None:
            tok.pad_token = tok.eos_token
        else:
            tok.add_special_tokens({"pad_token": "<|pad|>"})
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(normalized, **common_kwargs)
    if quant_config is None:
        model.to(device)
    model.eval()

    try:
        if len(tok) > model.get_input_embeddings().weight.shape[0]:
            model.resize_token_embeddings(len(tok))
    except Exception:
        pass

    return LoadedModel(model_name, normalized, "causal", model, tok)


# -----------------------------------------------------------------------------
# Prompting for causal LMs
# -----------------------------------------------------------------------------
def should_use_chat_template(tokenizer, prompt_style: str) -> bool:
    if prompt_style in {"plain", "fewshot"}:
        return False
    chat_template = getattr(tokenizer, "chat_template", None)
    has_apply = hasattr(tokenizer, "apply_chat_template")
    if prompt_style == "chat":
        return bool(has_apply and chat_template)
    return bool(has_apply and chat_template)


def resolve_prompt_style(requested: str, model_name: str, tokenizer) -> str:
    if requested != "auto":
        return requested
    if is_gpt2_family(model_name):
        return "fewshot"
    if is_gemma_family(model_name):
        return "fewshot"
    if is_qwen3_family(model_name):
        return "fewshot"
    if is_llama_family(model_name):
        return "chat" if should_use_chat_template(tokenizer, "chat") else "fewshot"
    return "chat" if should_use_chat_template(tokenizer, "chat") else "fewshot"


def alternate_prompt_style(primary: str, model_name: str) -> str:
    if primary == "chat":
        return "fewshot"
    if primary == "fewshot":
        return "plain"
    return "fewshot"


def _translation_examples(src_lang: str, tgt_lang: str) -> Sequence[Tuple[str, str]]:
    examples = {
        ("en", "ja"): [
            ("Hello.", "こんにちは。"),
            ("Thank you very much.", "どうもありがとうございます。"),
            ("I am a little tired today.", "今日は少し疲れています。"),
            ("The meeting starts at nine.", "会議は9時に始まります。"),
        ],
        ("ja", "en"): [
            ("おはようございます。", "Good morning."),
            ("手伝ってくれてありがとう。", "Thank you for helping me."),
            ("今日は天気がいいですね。", "The weather is nice today."),
            ("会議は9時に始まります。", "The meeting starts at nine."),
        ],
    }
    return examples.get((src_lang, tgt_lang), [])


def _build_fewshot_prompt(src_text: str, src_lang: str, tgt_lang: str, xml: bool = True) -> str:
    src_name = LANG_NAME.get(src_lang, src_lang)
    tgt_name = LANG_NAME.get(tgt_lang, tgt_lang)
    lines = [
        f"Translate from {src_name} to {tgt_name}.",
        f"Return only the {tgt_name} translation.",
        "Never explain. Never apologize. Never repeat the source sentence.",
        "Preserve meaning faithfully and write one natural sentence in the target language.",
        "If unsure, still produce the best possible translation.",
    ]
    if xml:
        lines.append("Wrap the answer in <translation>...</translation>.")
    lines.append("")
    for s, t in _translation_examples(src_lang, tgt_lang):
        lines.append(f"{src_name}: {s}")
        if xml:
            lines.append(f"{tgt_name}: <translation>{t}</translation>")
        else:
            lines.append(f"{tgt_name}: {t}")
        lines.append("")
    lines.append(f"{src_name}: {src_text}")
    lines.append(f"{tgt_name}: <translation>" if xml else f"{tgt_name}:")
    return "\n".join(lines)


def _build_plain_prompt(src_text: str, src_lang: str, tgt_lang: str, xml: bool = True) -> str:
    src_name = LANG_NAME.get(src_lang, src_lang)
    tgt_name = LANG_NAME.get(tgt_lang, tgt_lang)
    if xml:
        return (
            f"Translate this {src_name} sentence into a natural {tgt_name} sentence. "
            f"Output only <translation>...</translation>. Never explain, apologize, answer questions, or repeat the source.\n\n"
            f"{src_name}: {src_text}\n{tgt_name}: <translation>"
        )
    return (
        f"Translate this {src_name} sentence into natural {tgt_name}. Output only the translation.\n\n"
        f"{src_name}: {src_text}\n{tgt_name}:"
    )


def _apply_chat_template_safely(tokenizer, messages, add_generation_prompt: bool, disable_thinking: bool) -> str:
    kwargs = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    if disable_thinking:
        try:
            sig = inspect.signature(tokenizer.apply_chat_template)
            if "enable_thinking" in sig.parameters:
                kwargs["enable_thinking"] = False
        except Exception:
            pass
    return tokenizer.apply_chat_template(messages, **kwargs)


def build_translation_prompt(
    src_text: str,
    src_lang: str,
    tgt_lang: str,
    tokenizer,
    model_name: str,
    prompt_style: str = "auto",
) -> Tuple[str, str]:
    resolved = resolve_prompt_style(prompt_style, model_name, tokenizer)
    src_name = LANG_NAME.get(src_lang, src_lang)
    tgt_name = LANG_NAME.get(tgt_lang, tgt_lang)

    xml_instruction = "Return only the translation inside <translation>...</translation>."
    system_msg = (
        f"You are a professional translation system. Translate from {src_name} to {tgt_name}. "
        f"{xml_instruction} Do not explain. Do not add notes. Do not apologize. Do not repeat the source."
    )

    user_msg = (
        f"Translate the following text from {src_name} to {tgt_name}.\n"
        f"{xml_instruction}\n"
        f"Write exactly one translation sentence in {tgt_name}.\n"
        f"If unsure, still produce the best possible translation.\n\n"
        f"{src_name}:\n{src_text}\n\n"
        f"{tgt_name}: <translation>"
    )

    if resolved == "chat" and should_use_chat_template(tokenizer, "chat"):
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
        try:
            return (
                _apply_chat_template_safely(
                    tokenizer,
                    messages=messages,
                    add_generation_prompt=True,
                    disable_thinking=False,
                ),
                resolved,
            )
        except Exception:
            resolved = "fewshot"

    if resolved == "fewshot":
        return _build_fewshot_prompt(src_text, src_lang, tgt_lang, xml=True), resolved

    return _build_plain_prompt(src_text, src_lang, tgt_lang, xml=True), "plain"


# -----------------------------------------------------------------------------
# Cleaning / heuristics / diagnostics
# -----------------------------------------------------------------------------
def normalize_text_for_compare(text: str) -> str:
    t = unicodedata.normalize("NFKC", str(text or ""))
    t = RE_SPECIAL_TOKEN.sub(" ", t)
    t = RE_HTML_BR.sub(" ", t)
    t = RE_GENERIC_TAG.sub(" ", t)
    t = RE_MULTI_SPACE.sub(" ", t).strip().casefold()
    return t


def contains_japanese(text: str) -> bool:
    return bool(RE_JA_CHAR.search(text or ""))


def contains_latin(text: str) -> bool:
    return bool(RE_LATIN_CHAR.search(text or ""))


def target_script_ok(text: str, tgt_lang: str) -> bool:
    t = text or ""
    if not t.strip():
        return False
    if tgt_lang == "ja":
        return contains_japanese(t)
    if tgt_lang == "en":
        return contains_latin(t) and not contains_japanese(t)
    return True


def is_refusal_like(text: str) -> bool:
    t = str(text or "").strip()
    if not t:
        return False
    return any(p.search(t) for p in REFUSAL_PATTERNS)


def is_degenerate_text(text: str) -> bool:
    t = str(text or "").strip()
    if not t:
        return False
    if RE_LONG_DIGIT_RUN.search(t):
        return True
    if re.fullmatch(r"[\W_]+", t):
        return True
    low = t.casefold()
    if low in {"and more...", "answer", "## 1 answer", "power supply"}:
        return True
    if len(t) >= 20:
        unique_ratio = len(set(t)) / max(1, len(t))
        if unique_ratio < 0.18:
            return True
    words = t.split()
    if len(words) >= 4:
        unique_word_ratio = len(set(words)) / len(words)
        if unique_word_ratio < 0.35:
            return True
    if re.search(r"(.{4,20})\1{2,}", t):
        return True
    return False


def _split_candidates(text: str) -> List[str]:
    text = text.replace("\r", "\n")
    parts: List[str] = []
    for block in RE_MULTI_NEWLINE.split(text):
        block = block.strip()
        if not block:
            continue
        for line in block.splitlines():
            line = RE_NUMERIC_BULLET.sub("", line.strip())
            line = line.strip("-•* ")
            line = line.strip()
            if line:
                parts.append(line)
    return parts


def _candidate_score(candidate: str, src_text: str, tgt_lang: str) -> float:
    c = candidate.strip()
    if not c:
        return -1e9

    score = 0.0
    norm_c = normalize_text_for_compare(c)
    norm_src = normalize_text_for_compare(src_text)

    if norm_c == norm_src:
        score -= 5.0
    if len(c) > max(600, 4 * len(src_text) + 50):
        score -= 2.0
    if c.count("\n") > 1:
        score -= 1.0
    if is_refusal_like(c):
        score -= 4.0
    if is_degenerate_text(c):
        score -= 4.0

    for pat in META_LINE_PATTERNS:
        if pat.search(c):
            score -= 2.0

    if tgt_lang == "ja":
        if contains_japanese(c):
            score += 3.5
        else:
            score -= 4.0
        if contains_latin(c) and not contains_japanese(c):
            score -= 1.5
    elif tgt_lang == "en":
        if contains_latin(c):
            score += 2.5
        if contains_japanese(c):
            score -= 2.5

    if len(c) < 4:
        score -= 1.5
    elif len(c) < 8:
        score -= 0.5
    else:
        score += 0.5

    return score


def clean_generated_translation(text: str, src_text: str, tgt_lang: str) -> str:
    if text is None:
        return ""
    t = unicodedata.normalize("NFKC", str(text)).strip()
    if not t:
        return ""

    if "<think>" in t.lower() and "</think>" not in t.lower():
        return ""
    t = RE_THINK_BLOCK.sub(" ", t)
    t = re.sub(r"</?think>", " ", t, flags=re.IGNORECASE)

    t = RE_CODE_FENCE.sub(" ", t)
    t = RE_SPECIAL_TOKEN.sub(" ", t)
    t = RE_HTML_BR.sub(" ", t)

    tag_match = re.search(r"<translation>(.*?)</translation>", t, flags=re.IGNORECASE | re.DOTALL)
    if tag_match:
        t = tag_match.group(1).strip()
    else:
        t = re.sub(r"^\s*<translation>\s*", "", t, flags=re.IGNORECASE)
        t = re.sub(r"\s*</translation>\s*$", "", t, flags=re.IGNORECASE)

    label_patterns = [
        r"^(assistant|model|response)\s*:\s*",
        r"^(translation|translated text|output|answer)\s*:\s*",
        r"^(english|japanese|source|target)\s*:\s*",
    ]
    for pat in label_patterns:
        t = re.sub(pat, "", t, flags=re.IGNORECASE)

    stop_markers = [
        "\nExplanation:",
        "\nReason:",
        "\nNotes:",
        "\nAlternative",
        "\nCommentary:",
        "\nSource:",
        "\nTarget:",
        "\nEnglish:",
        "\nJapanese:",
    ]
    for marker in stop_markers:
        pos = t.find(marker)
        if pos != -1:
            t = t[:pos].strip()

    t = re.sub(r"</?\s*translated\s*>", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"</?\s*translation\s*>", " ", t, flags=re.IGNORECASE)
    t = RE_TRANSLATION_TAG.sub(" ", t)
    t = RE_GENERIC_TAG.sub(" ", t)
    t = t.replace("—>", " ").replace("->", " ")
    t = RE_MULTI_SPACE.sub(" ", t).strip()
    if not t:
        return ""

    candidates = _split_candidates(t)
    if not candidates:
        return ""

    best = max(candidates, key=lambda c: _candidate_score(c, src_text=src_text, tgt_lang=tgt_lang))
    best = best.strip()
    tgt_name = LANG_NAME.get(tgt_lang, tgt_lang)
    best = re.sub(rf"^{re.escape(tgt_name)}\s*:\s*", "", best, flags=re.IGNORECASE)
    best = re.sub(r"^['\"]|['\"]$", "", best).strip()
    best = RE_MULTI_SPACE.sub(" ", best).strip()
    return best


def bad_output_flags(src_text: str, hyp: str, tgt_lang: str) -> Dict[str, int]:
    return {
        "is_empty": int(not str(hyp or "").strip()),
        "is_exact_source_copy": int(normalize_text_for_compare(src_text) == normalize_text_for_compare(hyp)),
        "target_script_ok": int(target_script_ok(hyp, tgt_lang=tgt_lang)),
        "is_refusal": int(is_refusal_like(hyp)),
        "is_degenerate": int(is_degenerate_text(hyp)),
    }


def is_bad_output(src_text: str, hyp: str, tgt_lang: str) -> bool:
    f = bad_output_flags(src_text, hyp, tgt_lang)
    return bool(
        f["is_empty"]
        or f["is_exact_source_copy"]
        or (not f["target_script_ok"])
        or f["is_refusal"]
        or f["is_degenerate"]
    )


def select_better_output(src_text: str, tgt_lang: str, cand_a: str, cand_b: str) -> str:
    score_a = _candidate_score(cand_a or "", src_text=src_text, tgt_lang=tgt_lang)
    score_b = _candidate_score(cand_b or "", src_text=src_text, tgt_lang=tgt_lang)
    return cand_b if score_b > score_a else cand_a


# -----------------------------------------------------------------------------
# Generation
# -----------------------------------------------------------------------------
@torch.inference_mode()
def generate_translations_seq2seq(
    model,
    tokenizer,
    src_texts: List[str],
    batch_size: int,
    max_source_length: int,
    max_gen_len: int,
    min_gen_len: int,
    num_beams: int,
    length_penalty: float,
    cfg: MTLangConfig,
) -> List[str]:
    outs: List[str] = []

    if cfg.set_tokenizer_lang:
        if hasattr(tokenizer, "src_lang"):
            tokenizer.src_lang = cfg.src_lang
        if hasattr(tokenizer, "tgt_lang"):
            tokenizer.tgt_lang = cfg.tgt_lang

    for i in tqdm(range(0, len(src_texts), batch_size), desc="generate"):
        batch = src_texts[i : i + batch_size]
        batch = [cfg.prefix + x for x in batch]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_source_length,
        )
        enc = {k: v.to(model.device) for k, v in enc.items()}
        gen_kwargs = dict(
            max_new_tokens=max_gen_len,
            min_new_tokens=min_gen_len,
            num_beams=num_beams,
            length_penalty=length_penalty,
            early_stopping=True,
            pad_token_id=tokenizer.pad_token_id,
        )
        if cfg.forced_bos_token_id is not None:
            gen_kwargs["forced_bos_token_id"] = int(cfg.forced_bos_token_id)
        gen = model.generate(**enc, **gen_kwargs)
        outs.extend([t.strip() for t in tokenizer.batch_decode(gen, skip_special_tokens=True)])
    return outs


@torch.inference_mode()
def _generate_causal_once(
    model_name: str,
    model,
    tokenizer,
    src_texts: List[str],
    batch_size: int,
    max_source_length: int,
    max_gen_len: int,
    min_gen_len: int,
    num_beams: int,
    length_penalty: float,
    src_lang: str,
    tgt_lang: str,
    prompt_style: str,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
) -> List[str]:
    prompt_pairs = [
        build_translation_prompt(
            src_text=s,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            tokenizer=tokenizer,
            model_name=model_name,
            prompt_style=prompt_style,
        )
        for s in src_texts
    ]
    prompts = [p for p, _ in prompt_pairs]

    outs: List[str] = []
    for i in tqdm(range(0, len(prompts), batch_size), desc="generate"):
        batch_prompts = prompts[i : i + batch_size]
        batch_src = src_texts[i : i + batch_size]
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_source_length,
        )
        enc = {k: v.to(model.device) for k, v in enc.items()}
        input_len = enc["input_ids"].shape[1]

        gen = model.generate(
            **enc,
            max_new_tokens=max_gen_len,
            min_new_tokens=min_gen_len,
            num_beams=num_beams,
            length_penalty=length_penalty,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=max(0, int(no_repeat_ngram_size)),
            do_sample=False,
            early_stopping=(num_beams > 1),
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        gen_new = gen[:, input_len:]
        decoded = tokenizer.batch_decode(gen_new, skip_special_tokens=True)
        outs.extend(
            [
                clean_generated_translation(raw, src_text=src, tgt_lang=tgt_lang)
                for raw, src in zip(decoded, batch_src)
            ]
        )
    return outs


@torch.inference_mode()
def generate_translations_causal(
    model_name: str,
    model,
    tokenizer,
    src_texts: List[str],
    batch_size: int,
    max_source_length: int,
    max_gen_len: int,
    min_gen_len: int,
    num_beams: int,
    length_penalty: float,
    src_lang: str,
    tgt_lang: str,
    prompt_style: str,
    repetition_penalty: float,
    retry_on_bad: bool = True,
    no_repeat_ngram_size: int = 3,
) -> List[str]:
    hyps = _generate_causal_once(
        model_name=model_name,
        model=model,
        tokenizer=tokenizer,
        src_texts=src_texts,
        batch_size=batch_size,
        max_source_length=max_source_length,
        max_gen_len=max_gen_len,
        min_gen_len=min_gen_len,
        num_beams=num_beams,
        length_penalty=length_penalty,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        prompt_style=prompt_style,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
    )

    if not retry_on_bad:
        return hyps

    resolved = resolve_prompt_style(prompt_style, model_name, tokenizer)
    retry_style = alternate_prompt_style(resolved, model_name)

    retry_indices = [
        i for i, (src, hyp) in enumerate(zip(src_texts, hyps)) if is_bad_output(src, hyp, tgt_lang=tgt_lang)
    ]
    if not retry_indices:
        return hyps

    retry_src = [src_texts[i] for i in retry_indices]
    retry_hyps = _generate_causal_once(
        model_name=model_name,
        model=model,
        tokenizer=tokenizer,
        src_texts=retry_src,
        batch_size=max(1, min(batch_size, 16)),
        max_source_length=max_source_length,
        max_gen_len=max_gen_len,
        min_gen_len=max(min_gen_len, 1),
        num_beams=1,
        length_penalty=1.0,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        prompt_style=retry_style,
        repetition_penalty=max(repetition_penalty, 1.12),
        no_repeat_ngram_size=max(3, no_repeat_ngram_size),
    )

    for idx, retry_h in zip(retry_indices, retry_hyps):
        hyps[idx] = select_better_output(src_texts[idx], tgt_lang, hyps[idx], retry_h)
    return hyps


# -----------------------------------------------------------------------------
# BLEU / chrF2 / TER
# -----------------------------------------------------------------------------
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
    import sacrebleu

    used_tok = bleu_tokenizer
    try:
        bleu = sacrebleu.sentence_bleu(h, [r], tokenize=bleu_tokenizer).score
    except Exception:
        used_tok = "flores101"
        bleu = sacrebleu.sentence_bleu(h, [r], tokenize=used_tok).score

    chrf2 = sacrebleu.sentence_chrf(h, [r], word_order=2).score
    ter = sacrebleu.sentence_ter(h, [r]).score
    return {"bleu": float(bleu), "chrf2": float(chrf2), "ter": float(ter), "bleu_tok_used": used_tok}


# -----------------------------------------------------------------------------
# COMET wrappers
# -----------------------------------------------------------------------------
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


def load_comet_model(model_name: str, device: str):
    from comet import download_model, load_from_checkpoint

    try:
        ckpt = download_model(model_name)
        model = load_from_checkpoint(ckpt)
        model.to(device)
        model.eval()
        return model
    except KeyError:
        pass
    except Exception:
        pass

    try:
        from huggingface_hub import hf_hub_download
    except Exception as e:
        raise RuntimeError(
            "Need huggingface_hub to download COMET models directly. Install/upgrade it with: pip install -U huggingface_hub"
        ) from e

    candidates = ["checkpoints/model.ckpt", "model.ckpt"]
    last_err = None
    for filename in candidates:
        try:
            ckpt_path = hf_hub_download(
                repo_id=model_name,
                filename=filename,
                token=True,
                local_files_only=False,
                force_download=False,
            )
            model = load_from_checkpoint(ckpt_path)
            model.to(device)
            model.eval()
            return model
        except Exception as e:
            if "403" in str(e) and "gated" in str(e).lower():
                raise RuntimeError(
                    "403 from HuggingFace Hub. Your token likely lacks permission for public gated repos. "
                    "Go to HF Settings -> Access Tokens and enable 'public gated repositories' for your token or use a Classic token."
                ) from e
            last_err = e
            continue

    raise RuntimeError(
        f"Failed to load COMET model '{model_name}' via both COMET registry and HF direct download. Last error: {last_err}"
    )


def comet_score(model, src: List[str], mt: List[str], ref: List[str], batch_size: int, device: str) -> float:
    data = [{"src": s, "mt": m, "ref": r} for s, m, r in zip(src, mt, ref)]
    return _comet_predict_system_score(model, data, batch_size=batch_size, device=device)


def cometkiwi_score(model, src: List[str], mt: List[str], batch_size: int, device: str) -> float:
    data = [{"src": s, "mt": m} for s, m in zip(src, mt)]
    return _comet_predict_system_score(model, data, batch_size=batch_size, device=device)


# -----------------------------------------------------------------------------
# BERTScore wrappers
# -----------------------------------------------------------------------------
def prepare_bertscore(use_bertscore: bool) -> Tuple[bool, Optional[str]]:
    if not use_bertscore:
        return False, None
    try:
        import bert_score  # noqa: F401
    except Exception as e:
        return False, f"BERTScore disabled: {e}. Install with `pip install bert-score`."
    return True, None


def bertscore_f1_safe(
    hyp: List[str],
    ref: List[str],
    lang: str,
    device: str,
    batch_size: int,
    model_type: Optional[str] = None,
) -> Tuple[Optional[float], float]:
    from bert_score import score as bert_score

    n = len(hyp)
    if n == 0:
        return None, 0.0

    valid_idx = [i for i, h in enumerate(hyp) if str(h or "").strip()]
    valid_rate = len(valid_idx) / max(1, n)
    if not valid_idx:
        return 0.0, 0.0

    hyp_v = [hyp[i] for i in valid_idx]
    ref_v = [ref[i] for i in valid_idx]

    kwargs = {
        "lang": lang,
        "verbose": False,
        "batch_size": batch_size,
        "device": device,
    }
    if model_type:
        kwargs["model_type"] = model_type

    _, _, f1 = bert_score(hyp_v, ref_v, **kwargs)
    vals = f1.detach().float().cpu().tolist()
    total = sum(float(x) for x in vals)  # empty hyps contribute 0 by construction
    return total / max(1, n), float(valid_rate)


# -----------------------------------------------------------------------------
# Diagnostics
# -----------------------------------------------------------------------------
def summarize_generation_quality(src: Sequence[str], hyp: Sequence[str], tgt_lang: str) -> Dict[str, float]:
    n = max(1, len(hyp))
    empty = 0
    exact_copy = 0
    script_ok = 0
    refusal = 0
    degenerate = 0
    avg_chars = 0.0

    for s, h in zip(src, hyp):
        h = str(h or "")
        avg_chars += len(h)
        if not h.strip():
            empty += 1
        if normalize_text_for_compare(s) == normalize_text_for_compare(h):
            exact_copy += 1
        if target_script_ok(h, tgt_lang=tgt_lang):
            script_ok += 1
        if is_refusal_like(h):
            refusal += 1
        if is_degenerate_text(h):
            degenerate += 1

    return {
        "empty_rate": float(empty / n),
        "exact_source_copy_rate": float(exact_copy / n),
        "target_script_ok_rate": float(script_ok / n),
        "refusal_rate": float(refusal / n),
        "degenerate_rate": float(degenerate / n),
        "avg_hyp_char_len": float(avg_chars / n),
    }


def per_example_flags(src: str, hyp: str, tgt_lang: str) -> Dict[str, object]:
    return bad_output_flags(src, hyp, tgt_lang)


# -----------------------------------------------------------------------------
# Evaluation on a split
# -----------------------------------------------------------------------------
def eval_model_on_split(
    model_name: str,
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
    load_in_8bit: bool,
    load_in_4bit: bool,
    retry_on_bad: bool,
    no_repeat_ngram_size: int,
) -> Dict:
    ds = load_from_disk(f"{data_dir}/{split}")
    if max_examples is not None:
        ds = ds.select(range(min(int(max_examples), len(ds))))

    src = list(ds["src"])
    ref = list(ds["tgt"])

    res: Dict = {
        "model": model_name,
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

    loaded: Optional[LoadedModel] = None
    hyp: List[str] = []
    try:
        loaded = load_model_and_tokenizer(
            model_name=model_name,
            device=device,
            trust_remote_code=trust_remote_code,
            load_in_8bit=load_in_8bit,
            load_in_4bit=load_in_4bit,
        )

        if loaded.model_kind == "seq2seq":
            cfg = infer_lang_config(loaded.normalized_model_name, src=src_lang, tgt=tgt_lang, tok=loaded.tokenizer)
            hyp = generate_translations_seq2seq(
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
            hyp = generate_translations_causal(
                model_name=loaded.normalized_model_name,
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

        bleu, chrf2, ter, used_tok = bleu_chrf_ter(hyp, ref, bleu_tokenizer)
        res.update({"bleu": bleu, "chrf2": chrf2, "ter": ter, "bleu_tokenizer_used": used_tok})
        res.update(summarize_generation_quality(src, hyp, tgt_lang=tgt_lang))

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
                bs, valid_rate = bertscore_f1_safe(
                    hyp,
                    ref,
                    lang=tgt_lang,
                    device=device if device.startswith("cuda") else "cpu",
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
                    row.update(per_example_flags(s, h, tgt_lang=tgt_lang))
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
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return res


# -----------------------------------------------------------------------------
# Qualitative inspection
# -----------------------------------------------------------------------------
def curated_qualitative_pairs() -> Tuple[List[Dict], List[Dict]]:
    enja = [
        {"example_type": "short_easy", "src": "The weather is nice today.", "ref": "今日は天気がいいですね。"},
        {
            "example_type": "medium_long",
            "src": "Although the meeting started late because of traffic, we still reviewed the main results and agreed on the next steps.",
            "ref": "渋滞で会議の開始は遅れたが、それでも主要な結果を確認し、次のステップについて合意した。",
        },
        {
            "example_type": "hard_long",
            "src": "Because the proposal combines technical constraints, budget trade-offs, and legal requirements across several departments, translating it accurately requires careful handling of terminology and sentence structure.",
            "ref": "その提案は複数の部門にまたがる技術的制約、予算上のトレードオフ、法的要件を組み合わせているため、正確に翻訳するには専門用語と文構造を慎重に扱う必要がある。",
        },
    ]
    jaen = [
        {"example_type": "short_easy", "src": "今日は少し疲れています。", "ref": "I am a little tired today."},
        {
            "example_type": "medium_long",
            "src": "電車の遅延で到着は遅れたものの、私たちは予定していた議題をほぼすべて終えることができた。",
            "ref": "Although we arrived late because of the train delay, we were still able to finish almost all of the planned agenda.",
        },
        {
            "example_type": "hard_long",
            "src": "複数の部署にまたがる法的制約と予算上の調整を同時に考慮しなければならないため、この提案書を正確に英訳するには用語選択と構文処理の両方で高い注意が必要である。",
            "ref": "Because legal constraints across multiple departments and budgetary adjustments must be considered at the same time, translating this proposal accurately into English requires great care in both terminology choice and syntactic handling.",
        },
    ]
    return enja, jaen


def qualitative_inspection(
    models: List[str],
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
    load_in_8bit: bool,
    load_in_4bit: bool,
    retry_on_bad: bool,
    no_repeat_ngram_size: int,
):
    enja, jaen = curated_qualitative_pairs()
    rows: List[Dict[str, object]] = []

    def run_direction(src_lang: str, tgt_lang: str, pairs: List[Dict], direction_name: str):
        print(f"\n========== QUALITATIVE ({direction_name}) ==========")
        for model_name in models:
            try:
                loaded = load_model_and_tokenizer(
                    model_name=model_name,
                    device=device,
                    trust_remote_code=trust_remote_code,
                    load_in_8bit=load_in_8bit,
                    load_in_4bit=load_in_4bit,
                )
            except Exception as e:
                print(f"[WARN] qualitative skipped for {model_name}: {e}")
                for i, ex in enumerate(pairs):
                    rows.append(
                        {
                            "direction": direction_name,
                            "example_id": i + 1,
                            "example_type": ex["example_type"],
                            "model": model_name,
                            "src": ex["src"],
                            "ref": ex["ref"],
                            "hyp": None,
                            "bleu": None,
                            "chrf2": None,
                            "ter": None,
                            "bleu_tok_used": None,
                            "qual_error": str(e),
                        }
                    )
                continue

            src_texts = [ex["src"] for ex in pairs]
            refs = [ex["ref"] for ex in pairs]

            try:
                if loaded.model_kind == "seq2seq":
                    cfg = infer_lang_config(loaded.normalized_model_name, src=src_lang, tgt=tgt_lang, tok=loaded.tokenizer)
                    hyps = generate_translations_seq2seq(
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
                    hyps = generate_translations_causal(
                        model_name=loaded.normalized_model_name,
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
                qual_error = None
            except Exception as e:
                print(f"[WARN] qualitative generation failed for {model_name}: {e}")
                hyps = [""] * len(src_texts)
                qual_error = str(e)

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

            print(f"\n--- Model: {model_name} ---")
            for i, ex in enumerate(pairs):
                hyp = hyps[i]
                flags = per_example_flags(ex["src"], hyp, tgt_lang=tgt_lang)
                m = sentence_metrics(hyp, ex["ref"], bleu_tokenizer=bleu_tokenizer) if hyp else {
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
                if flags["is_empty"]:
                    flag_msgs.append("empty")
                if flags["is_exact_source_copy"]:
                    flag_msgs.append("source-copy")
                if not flags["target_script_ok"]:
                    flag_msgs.append("target-script-mismatch")
                if flags["is_refusal"]:
                    flag_msgs.append("refusal")
                if flags["is_degenerate"]:
                    flag_msgs.append("degenerate")
                msg = f"BLEU={m['bleu']:.2f} chrF2={m['chrf2']:.2f} TER={m['ter']:.2f} (tok={m['bleu_tok_used']})"
                if comet_i is not None:
                    msg += f" COMET={comet_i:.4f}"
                if kiwi_i is not None:
                    msg += f" Kiwi={kiwi_i:.4f}"
                if flag_msgs:
                    msg += f" FLAGS={','.join(flag_msgs)}"
                print(msg)
                if qual_error is not None:
                    print(f"ERROR: {qual_error}")

                row = {
                    "direction": direction_name,
                    "example_id": i + 1,
                    "example_type": ex["example_type"],
                    "model": model_name,
                    "src": ex["src"],
                    "ref": ex["ref"],
                    "hyp": hyp,
                    "bleu": m["bleu"],
                    "chrf2": m["chrf2"],
                    "ter": m["ter"],
                    "bleu_tok_used": m["bleu_tok_used"],
                }
                row.update(flags)
                if qual_error is not None:
                    row["qual_error"] = qual_error
                if comet_i is not None:
                    row["comet_seg"] = float(comet_i)
                if kiwi_i is not None:
                    row["cometkiwi_seg"] = float(kiwi_i)
                rows.append(row)

            del loaded.model
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

    run_direction("en", "ja", enja, "en->ja")
    if do_ja_to_en:
        run_direction("ja", "en", jaen, "ja->en")

    ensure_dir(os.path.dirname(out_csv) or ".")
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8")
    print(f"\n[OK] wrote qualitative CSV: {out_csv}\n")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()

    p.add_argument("--model", type=str, action="append", default=None, help="HF model name. Can be passed multiple times.")
    p.add_argument("--data_dir", type=str, required=True)

    p.add_argument("--src_lang", type=str, default="en")
    p.add_argument("--tgt_lang", type=str, default="ja")

    p.add_argument("--eval_train", action="store_true", help="Evaluate on train_sample.")
    p.add_argument("--eval_test", action="store_true", help="Evaluate on test.")
    p.add_argument("--max_train_examples", type=int, default=5000, help="Cap train_sample size for eval. Use -1 for full.")
    p.add_argument("--max_test_examples", type=int, default=-1, help="Cap test size for eval. Use -1 for full.")

    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_source_length", type=int, default=256)
    p.add_argument("--max_gen_len", type=int, default=128)
    p.add_argument("--min_gen_len", type=int, default=1)
    p.add_argument("--num_beams", type=int, default=1)
    p.add_argument("--length_penalty", type=float, default=1.0)
    p.add_argument("--no_repeat_ngram_size", type=int, default=3)
    p.add_argument("--disable_retry_on_bad", action="store_true")

    p.add_argument("--prompt_style", choices=["auto", "chat", "plain", "fewshot"], default="auto")
    p.add_argument("--causal_repetition_penalty", type=float, default=1.05)
    p.add_argument("--trust_remote_code", action="store_true")
    p.add_argument("--load_in_8bit", action="store_true")
    p.add_argument("--load_in_4bit", action="store_true")

    p.add_argument("--bleu_tokenizer", type=str, default="ja-mecab")
    p.add_argument("--use_comet", action="store_true")
    p.add_argument("--use_cometkiwi", action="store_true")
    p.add_argument("--comet_model", type=str, default="Unbabel/wmt22-comet-da")
    p.add_argument("--cometkiwi_model", type=str, default="Unbabel/wmt23-cometkiwi-da-xl")
    p.add_argument("--metric_batch_size", type=int, default=8)
    p.add_argument("--use_bertscore", action="store_true")
    p.add_argument("--bertscore_model_type", type=str, default=None)

    p.add_argument("--out_csv", type=str, required=True)
    p.add_argument("--preds_dir", type=str, default=None)

    p.add_argument("--do_qualitative", action="store_true", help="Run qualitative inspection on exactly 3 curated examples.")
    p.add_argument("--qual_out_csv", type=str, default="runs/en-ja/qualitative_inspection.csv")
    p.add_argument("--qual_do_ja_to_en", action="store_true", help="Also run JA->EN qualitative inspection (3 examples).")

    args = p.parse_args()

    if args.model is None or len(args.model) == 0:
        args.model = [
            "Qwen/Qwen3-0.6B-Base",
            "Qwen/Qwen3-1.7B-Base",
            "google/gemma-3-270m",
            "google/gemma-3-1b-pt",
            "meta-llama/Llama-3.2-1B",
            "meta-llama/Llama-3.2-3B",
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

    args.use_bertscore, bertscore_warn = prepare_bertscore(args.use_bertscore)
    if bertscore_warn:
        print(f"[WARN] {bertscore_warn}")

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
                safe_name = normalize_model_name(model_name).replace("/", "__")
                preds_path = os.path.join(args.preds_dir, f"{safe_name}.{split}.preds.jsonl")

            result = eval_model_on_split(
                model_name=model_name,
                data_dir=args.data_dir,
                split=split,
                device=args.device,
                batch_size=args.batch_size,
                metric_batch_size=args.metric_batch_size,
                max_source_length=args.max_source_length,
                max_gen_len=args.max_gen_len,
                min_gen_len=args.min_gen_len,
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
                load_in_8bit=args.load_in_8bit,
                load_in_4bit=args.load_in_4bit,
                retry_on_bad=(not args.disable_retry_on_bad),
                no_repeat_ngram_size=args.no_repeat_ngram_size,
            )
            rows.append(result)

    df = pd.DataFrame(rows)
    cols_show = [
        "model",
        "split",
        "n",
        "bleu",
        "chrf2",
        "ter",
    ]
    for extra in ["comet", "cometkiwi", "bertscore_f1", "bertscore_valid_rate"]:
        if extra in df.columns:
            cols_show.append(extra)
    cols_show += [
        "empty_rate",
        "exact_source_copy_rate",
        "target_script_ok_rate",
        "refusal_rate",
        "degenerate_rate",
    ]
    if "eval_error" in df.columns:
        cols_show.append("eval_error")
    print(df[cols_show].to_string(index=False))

    ensure_dir(os.path.dirname(args.out_csv) or ".")
    df.to_csv(args.out_csv, index=False)
    print(f"[OK] wrote {args.out_csv}")

    if args.do_qualitative:
        qualitative_inspection(
            models=args.model,
            device=args.device,
            bleu_tokenizer=args.bleu_tokenizer,
            num_beams=args.num_beams,
            length_penalty=args.length_penalty,
            max_source_length=args.max_source_length,
            max_gen_len=args.max_gen_len,
            min_gen_len=args.min_gen_len,
            use_comet=args.use_comet and (comet_model_obj is not None),
            use_cometkiwi=args.use_cometkiwi and (cometkiwi_model_obj is not None),
            comet_model_obj=comet_model_obj,
            cometkiwi_model_obj=cometkiwi_model_obj,
            metric_batch_size=args.metric_batch_size,
            out_csv=args.qual_out_csv,
            do_ja_to_en=args.qual_do_ja_to_en,
            prompt_style=args.prompt_style,
            causal_repetition_penalty=args.causal_repetition_penalty,
            trust_remote_code=args.trust_remote_code,
            load_in_8bit=args.load_in_8bit,
            load_in_4bit=args.load_in_4bit,
            retry_on_bad=(not args.disable_retry_on_bad),
            no_repeat_ngram_size=args.no_repeat_ngram_size,
        )


if __name__ == "__main__":
    main()
