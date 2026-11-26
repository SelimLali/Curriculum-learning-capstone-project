# Curriculum Learning for Machine Translation (English → Japanese)

Does the order of training examples matter when a translation model is fine-tuned on a fixed budget? This project scores the difficulty of English→Japanese sentence pairs with cheap text features and with an LLM judge, builds easy→hard, hard→easy and random curricula, and compares them with LoRA fine-tuning, first on NLLB-200 and then on Qwen3 base models.

M2 Data Science capstone project, Institut Polytechnique de Paris, 2026, with Dragon LLM.<br>
**Team:** Selim-Antoine Lali, Théo Cadène, Gabriel Bus, Axel Séjourné. **Mentor:** Gaëtan Caillaut (Dragon LLM).

[Final report (PDF)](docs/report.pdf) · [Slides (PDF)](docs/slides.pdf)

<p align="center">
  <img src="figures/pipeline.svg" width="900" alt="Pipeline: sample EN-JA pairs, fast difficulty score and LLM-judge score, curricula, zero-shot screening, LoRA fine-tuning and test-set evaluation">
</p>

## Method

One script per step, numbered as in the figure.

1. **Sample** English→Japanese pairs from [DragonLLM/capstone-curriculum](https://huggingface.co/datasets/DragonLLM/capstone-curriculum): 10,000 training pairs in phase 1, 300,000 in phase 2, and a held-out test set of 1,996 pairs.
2. **Fast difficulty score.** Model-free features of each pair, standardized and combined: source length in words (weight 0.25) and in characters (0.15), lexical rarity from word frequencies (0.30), and the divergence between the LaBSE embeddings of source and target (0.30).
3. **LLM-judge score.** Qwen2.5-7B-Instruct, loaded in 4-bit, rates each pair from 1 to 5, overall and on seven factors (lexical, syntax, ambiguity, terminology, named entities and numbers, reordering, non-literalness), combined into one weighted score.
4. **Curricula.** The training pairs sorted from easy to hard, from hard to easy, or shuffled with a fixed seed. Phase 1 sorts by the sum of the standardized fast and judge scores (the 9,370 pairs that have both); phase 2 sorts all 300,000 pairs by the fast score.
5. **Zero-shot screening** of candidate models on the test set, to choose the model to fine-tune.
6. **LoRA fine-tuning**, one run per order with the same hyperparameters and the same number of update steps, then evaluation on the test set.

Metrics: BLEU (sacreBLEU with MeCab tokenization), chrF2, TER (lower is better), COMET (`wmt22-comet-da`) and CometKiwi (`wmt23-cometkiwi-da-xl`). Phase 2 adds BERTScore and output checks: empty outputs, copies of the source, wrong script, refusals and degenerate text.

## Results

### Difficulty signals

The fast score and the LLM judge agree only moderately (Pearson and Spearman correlations of about 0.4), so the judge adds information that surface features miss. The fast features themselves are complementary rather than redundant.

<p align="center">
  <img src="figures/difficulty_signals.png" width="900" alt="Scatter plot of the fast difficulty score against the LLM-judge score, and correlation heatmap of the fast features">
</p>

On the 300,000-pair training pool of phase 2, the fast score is unimodal with a long tail of hard pairs.

<p align="center">
  <img src="figures/fast_score_distribution.png" width="640" alt="Histogram of the fast difficulty score on the 300,000-pair training pool">
</p>

### Phase 1: encoder-decoder MT models

Zero-shot results on the test set (1,996 pairs):

| Model | BLEU | chrF2 | TER ↓ | COMET | CometKiwi |
|:--|--:|--:|--:|--:|--:|
| M2M100-418M | 8.54 | 10.66 | 111.84 | 0.659 | 0.521 |
| M2M100-1.2B | 9.81 | 11.51 | 107.68 | 0.684 | 0.534 |
| NLLB-200-distilled-600M | 8.32 | 10.90 | 111.19 | 0.704 | 0.569 |
| NLLB-200-1.3B | 9.12 | 11.74 | 120.49 | 0.723 | 0.582 |
| SeamlessM4T-v2-large | 7.28 | 9.16 | 120.69 | 0.663 | 0.537 |
| MADLAD-400-3B | **11.91** | **11.89** | **105.74** | **0.744** | **0.619** |

MADLAD-400-3B is the strongest zero-shot model. NLLB-200-distilled-600M was chosen for fine-tuning, as a better quality/compute trade-off for repeated runs.

LoRA fine-tuning of NLLB-200-distilled-600M (4,000 steps):

| System | BLEU | chrF2 | TER ↓ | COMET | CometKiwi |
|:--|--:|--:|--:|--:|--:|
| Zero-shot | **8.32** | 10.90 | **111.19** | **0.704** | 0.569 |
| LoRA, easy→hard | 7.88 | **13.90** | 134.85 | 0.685 | **0.577** |
| LoRA, random | 7.90 | 13.68 | 131.77 | 0.684 | 0.575 |
| LoRA, hard→easy | 7.87 | 13.74 | 131.65 | 0.686 | **0.577** |

Fine-tuning raises chrF2 by about 3 points for every order, while BLEU and COMET drop and TER rises.

### Phase 2: causal base language models

Base models receive a few-shot translation prompt (Llama 3.2 uses its chat template), and the translation is read between `<translation>` tags.

| Model | BLEU | chrF2 | TER ↓ | COMET | CometKiwi | BERTScore |
|:--|--:|--:|--:|--:|--:|--:|
| Qwen3-0.6B-Base | 4.984 | 6.821 | **100.99** | 0.659 | 0.486 | 0.715 |
| Qwen3-1.7B-Base | **6.716** | **8.775** | 101.02 | **0.694** | **0.571** | 0.724 |
| Gemma-3-270m | 1.656 | 3.682 | 123.07 | 0.514 | 0.285 | 0.673 |
| Gemma-3-1b-pt | 5.646 | 6.940 | 110.15 | 0.639 | 0.486 | 0.706 |
| Llama-3.2-1B | 3.741 | 5.367 | 108.78 | 0.612 | 0.429 | 0.697 |
| Llama-3.2-3B | 6.503 | 8.001 | 105.84 | 0.683 | 0.565 | **0.727** |

Qwen3-1.7B-Base is the strongest base model (best BLEU, chrF2, COMET and CometKiwi), with Llama-3.2-3B close behind. The two Qwen models also write Japanese most reliably: 98.0% and 99.5% of their outputs are in the target script ([output checks](results/phase2_zero_shot_causal_diagnostics.csv)).

LoRA fine-tuning (5,000 steps, 4-bit base model) of Qwen3-0.6B-Base:

| System | BLEU | chrF2 | TER ↓ | COMET | CometKiwi | BERTScore |
|:--|--:|--:|--:|--:|--:|--:|
| Zero-shot | 4.984 | 6.821 | **100.99** | **0.659** | 0.486 | 0.715 |
| LoRA, random | 5.580 | 8.118 | 113.32 | 0.639 | 0.484 | 0.722 |
| LoRA, easy→hard | **5.656** | **8.663** | 117.84 | 0.620 | **0.488** | **0.727** |
| LoRA, hard→easy | 4.949 | 7.395 | 110.92 | 0.620 | 0.427 | 0.715 |

and of Qwen3-1.7B-Base:

| System | BLEU | chrF2 | TER ↓ | COMET | CometKiwi | BERTScore |
|:--|--:|--:|--:|--:|--:|--:|
| Zero-shot | 6.716 | 8.775 | **101.02** | 0.694 | **0.571** | 0.724 |
| LoRA, random | **7.230** | 9.481 | 110.17 | **0.695** | 0.558 | 0.741 |
| LoRA, easy→hard | 7.012 | **10.167** | 118.83 | 0.679 | 0.553 | **0.746** |

Best value of each column in bold. All result tables are also in [`results/`](results), with qualitative examples in [`results/qualitative/`](results/qualitative).

### Takeaways

- **No order wins on every metric.** On Qwen3-0.6B, easy→hard gives the best BLEU, chrF2, CometKiwi and BERTScore of the three runs, and hard→easy is the weakest on most metrics. On Qwen3-1.7B, random gives the best BLEU and COMET, and easy→hard the best chrF2 and BERTScore.
- **Better overlap, less robust outputs.** Fine-tuning raises chrF2 in every run but makes TER worse and outputs less reliably Japanese, so robustness checks matter as much as BLEU.
- **For base models, the prompt is part of the protocol.** A few-shot prompt with a fixed output format gave much more stable outputs than forcing a chat template.
- **Next steps:** several seeds per configuration (each ran with one seed), a separate validation split, fast-only vs judge-only vs combined curricula, and larger models.

## Repository

```
├── 01_sample_dataset.py              sample EN→JA training pairs and the test set
├── 02_compute_difficulty_features.py fast difficulty features and scores
├── 03_llm_judge_difficulty.py        LLM-judge difficulty scores
├── 04_build_curricula.py             easy→hard, hard→easy and random orders
├── 05_evaluate_seq2seq.py            zero-shot evaluation of encoder-decoder MT models (phase 1)
├── 05_evaluate_causal.py             zero-shot evaluation of causal base LMs (phase 2)
├── 06_finetune_lora_seq2seq.py       LoRA fine-tuning and evaluation, NLLB (phase 1)
├── 06_finetune_lora_causal.py        LoRA fine-tuning and evaluation, Qwen3 (phase 2)
├── capstone/                         shared helpers
├── results/                          result tables, difficulty statistics, qualitative examples
├── figures/                          README figures and the script that draws the plots
├── docs/                             final report and slides
└── requirements.txt
```

## Reproducing the experiments

Requirements: Python 3.10+ and a CUDA GPU. CometKiwi, Llama 3.2 and Gemma 3 are gated on the Hugging Face Hub: accept their licences there, then log in.

```bash
pip install -r requirements.txt
huggingface-cli login
```

Each script documents its options (`python <script> --help`). Outputs go to `data/` and `runs/`, which are not tracked.

**Phase 1** (10,000 pairs, NLLB-200-distilled-600M):

```bash
python 01_sample_dataset.py --src_lang en --tgt_lang ja --train_size 10000 \
  --out_dir data/phase1 --use_shuffle_take --buffer_size 3000000 --no_filter
python 02_compute_difficulty_features.py --data_dir data/phase1 \
  --out_path data/phase1/difficulty_features.parquet \
  --embed_model sentence-transformers/LaBSE --embed_fp16 --max_seq_len 256 --embed_batch_size 256
python 03_llm_judge_difficulty.py --data_dir data/phase1 --max_examples 10000 --seed 0 \
  --judge_model Qwen/Qwen2.5-7B-Instruct --batch_size 16 --max_new_tokens 256 --temperature 0.0 \
  --out_path data/phase1/judge_scores.parquet
python 04_build_curricula.py --data_dir data/phase1 \
  --features_path data/phase1/difficulty_features_v2.parquet --features_score_col difficulty_v2 \
  --judge_path data/phase1/judge_scores.parquet --judge_score_col judge_difficulty_1to5 \
  --score_source combined --drop_nan --out_dir data/phase1/curricula \
  --write_stats --make_scatter --make_hists
python 05_evaluate_seq2seq.py --data_dir data/phase1 --eval_test --max_test_examples -1 \
  --batch_size 32 --num_beams 4 --use_comet --use_cometkiwi --metric_batch_size 32 \
  --out_csv runs/phase1/zero_shot.csv --preds_dir runs/phase1/zero_shot_preds
for order in easy_to_hard hard_to_easy random; do
  python 06_finetune_lora_seq2seq.py --data_dir data/phase1 \
    --model_name facebook/nllb-200-distilled-600M \
    --curriculum_path data/phase1/curricula/$order.jsonl \
    --output_dir runs/phase1/nllb600m_$order \
    --seed 0 --max_steps 4000 --per_device_train_batch_size 32 --gradient_accumulation_steps 2 \
    --learning_rate 1e-4 --warmup_ratio 0.05 --save_merged \
    --eval_test --max_test_examples -1 --use_comet --use_cometkiwi
done
```

**Phase 2** (300,000 pairs, Qwen3 base models):

```bash
python 01_sample_dataset.py --src_lang en --tgt_lang ja --train_size 300000 \
  --out_dir data/phase2 --use_shuffle_take --buffer_size 3000000 --no_filter
python 02_compute_difficulty_features.py --data_dir data/phase2 \
  --out_path data/phase2/difficulty_features.parquet \
  --embed_model sentence-transformers/LaBSE --embed_fp16 --max_seq_len 256 --embed_batch_size 256
python 04_build_curricula.py --data_dir data/phase2 \
  --features_path data/phase2/difficulty_features_v2.parquet --features_score_col difficulty_v2 \
  --score_source fast --out_dir data/phase2/curricula --write_stats --make_hists
python 05_evaluate_causal.py --data_dir data/phase2 --eval_test --max_test_examples -1 \
  --use_comet --use_cometkiwi --use_bertscore --metric_batch_size 64 \
  --out_csv runs/phase2/zero_shot.csv --preds_dir runs/phase2/zero_shot_preds \
  --do_qualitative --qual_do_ja_to_en --qual_out_csv runs/phase2/zero_shot_qualitative.csv
for model in Qwen/Qwen3-0.6B-Base Qwen/Qwen3-1.7B-Base; do
  for order in easy_to_hard hard_to_easy random; do
    python 06_finetune_lora_causal.py --data_dir data/phase2 --model_name $model \
      --curriculum_path data/phase2/curricula/$order.jsonl \
      --output_dir runs/phase2/${model#Qwen/}_$order \
      --seed 0 --load_in_4bit --gradient_checkpointing --max_steps 5000 \
      --per_device_train_batch_size 32 --gradient_accumulation_steps 2 \
      --learning_rate 2e-4 --warmup_ratio 0.03 \
      --eval_test --use_comet --use_cometkiwi --use_bertscore --metric_batch_size 64 \
      --do_qualitative --qual_do_ja_to_en
  done
done
```

The README figures can be redrawn from the outputs with `python figures/make_figures.py --phase1_dir data/phase1 --phase2_dir data/phase2`.

## References

- Feng et al. *Language-agnostic BERT Sentence Embedding.* ACL 2022. [arXiv:2007.01852](https://arxiv.org/abs/2007.01852)
- Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Jia et al. *What Makes a Good Curriculum? Disentangling the Effects of Data Ordering on LLM Mathematical Reasoning.* 2025. [arXiv:2510.19099](https://arxiv.org/abs/2510.19099)
- Liu, Zheng and Zhou. *Measuring the difficulty of text translation: The combination of text-focused and translator-oriented approaches.* Target, 2019.
- NLLB Team. *No Language Left Behind: Scaling Human-Centered Machine Translation.* 2022. [arXiv:2207.04672](https://arxiv.org/abs/2207.04672)
- Rei et al. *COMET: A Neural Framework for MT Evaluation.* EMNLP 2020. [arXiv:2009.09025](https://arxiv.org/abs/2009.09025)
- Sun. *Measuring translation difficulty: Theoretical and methodological considerations.* Across Languages and Cultures, 2015.
