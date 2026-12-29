# RankForge

**Two-stage neural code/issue retrieval:** a contrastive **bi-encoder** (InfoNCE, in-batch + BM25-mined hard negatives) retrieves candidates; a **cross-encoder** reranks them, and the two scores are blended. The system is evaluated against BM25 and zero-shot baselines on a query-disjoint test split, then exported to **ONNX** (FP32 + INT8 dynamic quantization) and served with **FastAPI + ONNX Runtime**.

```
query ──► bi-encoder (ONNX) ──► cosine top-K over corpus index ──► cross-encoder (ONNX) ──► ranked results
          stage 1: ~2 ms                                           stage 2: rerank top-20
```

## Results at a glance

| Task (MRR@10) | BM25 | MiniLM, no fine-tuning | RankForge (served, INT8) |
|---|---:|---:|---:|
| [Code search](#real-data-results-codesearchnet): 1,000 queries, 5,000 documents | 0.577 | 0.746 | **0.859** |
| [Duplicate VS Code issues](#real-github-issues-vs-code): 667 queries, 32,828 issues | 0.148 | 0.245 | **0.258** |

- **Speed:** code search takes 59 ms (p50) on an Apple M4 Pro CPU with reranking, 2 ms without. ONNX operator fusion and padding-free parallel reranking cut MiniLM reranking from 255 to 57 ms.
- **Duplicate issues are the hard case.** Two-stage search clearly beats BM25, but its gain over plain MiniLM is within the margin of error.
- The code search split is this project's own, so the score is not comparable with published CodeSearchNet results.

## Quickstart

```bash
git clone https://github.com/tezxp/rankforge.git && cd rankforge
pip install -r requirements.txt

# 1. Offline smoke run: train, evaluate, export, build index
#    (about 30 s on an Apple GPU; can take 10+ minutes on CPUs without native bf16 support)
python scripts/train_pipeline.py --tiny-smoke

# 2. Full run with a pretrained backbone on real data (needs HuggingFace access)
python scripts/train_pipeline.py --data-source hf             # needs `pip install datasets`
python scripts/train_pipeline.py --jsonl-path pairs.jsonl     # rows: {"query", "positive", "group"?}
#   without either flag the pretrained backbone trains on the synthetic fixture

# 2b. Optional: train the reranker on further rows of the same dataset
#     --base-rows must equal the data.hf_max_rows used in step 2 (default 20000)
python scripts/extend_reranker.py --artifacts artifacts --base-rows 20000

# 2c. Duplicate detection on real GitHub issues (downloads GitBugs; about 25 min on an Apple M4 Pro)
python scripts/train_github_issues.py --output-dir artifacts_issues

# 3. Benchmark serving backends
python scripts/bench_serving.py --iters 300

# 4. Serve
RANKFORGE_ARTIFACTS=artifacts RANKFORGE_PRECISION=int8 uvicorn rankforge.api:app --app-dir src --port 8000
curl -X POST localhost:8000/search -H 'content-type: application/json' \
     -d '{"query": "login crashes on linux", "top_k": 5, "rerank_k": 20}'

# 5. Tests
pytest -v

# Docker (after step 1 or 2 has produced ./artifacts)
docker build -t rankforge . && docker run -p 8000:8000 rankforge
```

`/search` response: `results[]` (`doc_id`, `text`, `bi_score`, `rerank_score`, `score`) plus `latency_ms` = `{stage1_encode_ms, stage1_retrieve_ms, stage2_rerank_ms, total_ms}`. Set `rerank_k: 0` to skip stage 2. `/health` reports precision and corpus size.

## Trained models

The [v0.1.0 release](https://github.com/tezxp/rankforge/releases/tag/v0.1.0) has a ready-to-serve VS Code issue-search bundle (ONNX INT8). Unzip it in the project folder, then:

```bash
RANKFORGE_ARTIFACTS=vscode-issues-int8 uvicorn rankforge.api:app --app-dir src --port 8000
```

## Real-data results (CodeSearchNet)

Bi-encoder `all-MiniLM-L6-v2` and reranker `cross-encoder/ms-marco-MiniLM-L6-v2`, fine-tuned on the first 5,000 `sentence-transformers/codesearchnet` pairs (`--data-source hf`, `hf_max_rows: 5000`, otherwise default config). 3,523 train, 392 validation and 1,000 test queries over 5,000 documents; one seed; Apple M4 Pro GPU, 29 minutes.

| System                                                 |    MRR@10 |  Recall@5 | Recall@10 |   nDCG@10 |
|--------------------------------------------------------|-----------|-----------|-----------|-----------|
| BM25 (lexical)                                         |    0.5775 |    0.6480 |    0.6990 |    0.6066 |
| Zero-shot Bi-Encoder (pretrained)                      |    0.7464 |    0.8140 |    0.8540 |    0.7724 |
| Fine-tuned Bi-Encoder (in-batch only)                  |    0.8091 |    0.8690 |    0.9060 |    0.8326 |
| Fine-tuned Bi-Encoder (+hard negatives)                |    0.8146 |    0.8710 |    0.9060 |    0.8367 |
| Two-stage: Cross-Encoder order only (top-20)           |    0.8166 |    0.8750 |    0.9050 |    0.8381 |
| Two-stage: Cross-Encoder + Bi-Encoder blend (top-20)   |    0.8554 |    0.9020 |    0.9170 |    0.8705 |
| Bi-Encoder only served via ONNX FP32                   |    0.8146 |    0.8710 |    0.9060 |    0.8367 |
| Two-stage served via ONNX FP32                         |    0.8554 |    0.9020 |    0.9170 |    0.8705 |
| Bi-Encoder only served via ONNX INT8                   |    0.8158 |    0.8700 |    0.9010 |    0.8364 |
| Two-stage served via ONNX INT8                         |    0.8525 |    0.9010 |    0.9160 |    0.8680 |

- **Two-stage beats the bi-encoder alone** by 0.037 MRR@10 as served in INT8 (95% bootstrap interval 0.026 to 0.047 over test queries; training-seed variance not measured).
- **Blending is what makes reranking pay off.** The cross-encoder's own order only matches the bi-encoder. The blend weight (60) was chosen on the validation queries.
- An earlier version (new pooled head, one epoch of BCE, no blending) scored 0.756, below the bi-encoder. The replacement was selected on separate pairs, not on this test split.
- This is code search from comments, not duplicate-issue retrieval.

**With more reranker training.** `scripts/extend_reranker.py` continues the reranker for one epoch on 10,285 further pairs, re-tunes the blend weight (20) on 963 unseen validation queries and re-exports. Same test queries, served through ONNX Runtime with up to 8 workers on the M4 Pro CPU:

| Served system (INT8) | MRR@10 | Recall@10 | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|
| Bi-encoder only (`rerank_k: 0`) | 0.8120 | 0.9050 | 2.2 | 3.5 |
| Two-stage, `rerank_k: 10` | 0.8511 | 0.9050 | 39.8 | 45.0 |
| Two-stage, `rerank_k: 20` | 0.8586 | 0.9150 | 58.7 | 88.1 |

The step from 0.853 to 0.859 is small and may be within noise.

## Real GitHub issues (VS Code)

`scripts/train_github_issues.py` trains on 3,623 Firefox duplicate bug reports and tests on VS Code, using [GitBugs](https://huggingface.co/datasets/av9ash/GitBugs) (Patil 2025, [arXiv:2504.09651](https://arxiv.org/abs/2504.09651), CC BY 4.0). Each of 667 VS Code issues with a known duplicate is a query, and its duplicates must be found among all 32,828 issues. No VS Code issue is used for training or tuning. One seed.

| System                               |    MRR@10 |  Recall@5 | Recall@10 |   nDCG@10 |
|--------------------------------------|-----------|-----------|-----------|-----------|
| BM25 (title + body query)            |    0.1479 |    0.1651 |    0.2029 |    0.1469 |
| BM25 (title-only query)              |    0.1350 |    0.1681 |    0.2086 |    0.1427 |
| Zero-shot Bi-Encoder                 |    0.2448 |    0.2800 |    0.3548 |    0.2546 |
| Fine-tuned Bi-Encoder                |    0.2362 |    0.2855 |    0.3680 |    0.2536 |
| Two-stage, blended (top-20)          |    0.2594 |    0.3235 |    0.4031 |    0.2786 |
| Bi-Encoder, served ONNX INT8         |    0.2349 |    0.2815 |    0.3661 |    0.2521 |
| Two-stage top-20, served ONNX INT8   |    0.2577 |    0.3227 |    0.4011 |    0.2771 |

- **Reranking helps:** +0.023 MRR@10 over the fine-tuned bi-encoder (95% interval 0.009 to 0.038, bootstrap over duplicate groups).
- **The gain over plain MiniLM is not established:** +0.015 for the full system (interval -0.006 to 0.036). Fine-tuning the bi-encoder on Firefox did not improve MRR@10 on VS Code.
- **Use it to suggest duplicates for a person to review**, not to close issues automatically: about 40% of known duplicates appear in the top 10. Unlabelled duplicates count as errors, so true quality may be somewhat higher.
- Training on the target project's own duplicates (`--jsonl-path`) is the obvious next thing to try.

## Load test (`scripts/load_test.py`)

CodeSearchNet bundle (5,000 documents), ONNX INT8, one API process on an Apple M4 Pro, 5 seconds per row, load generator on the same machine:

| rerank_k | Clients | Requests | Errors | Requests/s | p50 (ms) | p95 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 1397 | 0 | 279.4 | 4 | 4 |
| 0 | 4 | 4034 | 0 | 806.2 | 5 | 6 |
| 0 | 16 | 3696 | 0 | 738.2 | 13 | 17 |
| 10 | 1 | 128 | 0 | 25.4 | 42 | 45 |
| 10 | 4 | 185 | 0 | 36.3 | 109 | 139 |
| 10 | 16 | 149 | 0 | 27.6 | 357 | 467 |
| 20 | 1 | 79 | 0 | 15.7 | 62 | 88 |
| 20 | 4 | 88 | 0 | 16.9 | 225 | 292 |
| 20 | 16 | 84 | 0 | 14.3 | 701 | 897 |

Each reranked search already uses up to 8 cores, so extra clients mostly add waiting time.

## Tests

`pytest -v` → **64 passed** (fully offline): 16 loss/data/training tests, 5 real-data loader tests, 7 metric tests, 4 blending tests, 5 reranker tests, 4 fast-rerank tests, 6 ONNX parity tests, 14 serving/API tests, 3 issue-data tests. CI (`.github/workflows/ci.yml`) also trains the tiny bundle, builds the Docker image and runs a search through the container.

## Project layout

```
configs/default.yaml        all hyperparameters; `tiny_smoke:` block overrides for offline mode
src/rankforge/
  common.py                 config merge, seeding, CUDA→MPS→CPU selection, torch.amp helpers, backbones
  data.py                   synthetic/JSONL/HF loaders, group-disjoint split, BM25 index + hard-negative miner,
                            offline tokenizer fixture, Dataset/collate classes
  bi_encoder.py             BiEncoder (mean-pool + L2), InfoNCELoss, AMP training loop
  cross_encoder.py          pretrained-head and pooled-head rerankers, listwise and BCE training loops
  evaluate.py               MRR@10, Recall@5/10, nDCG@10, dense/BM25 ranking, reranking, blend tuning, table
  export_onnx.py            ONNX export (dynamic axes, opset 17), BERT operator fusion, INT8 quantization, parity checks
  api.py                    SearchEngine (ONNX Runtime) + FastAPI app
scripts/train_pipeline.py   end-to-end runner → artifacts/ (models, ONNX, index, metrics.json, results_table.md)
scripts/extend_reranker.py  continue reranker training on further HuggingFace rows
scripts/train_github_issues.py  train on Firefox, test on VS Code duplicate issues
scripts/load_test.py        API latency and throughput with concurrent clients
scripts/bench_serving.py    PyTorch FP32 vs ONNX FP32 vs ONNX INT8 latency/throughput
tests/                      64 offline tests
```

## Design notes

**InfoNCE with hard negatives.** For a batch of B queries, the document matrix is B positives followed by B×H BM25 negatives. Logits are `cos(q, d) / τ` with τ learnable (parameterised as log 1/τ and clamped to [0.01, 1]). Any document that shares the query's duplicate group (other than its labelled positive) is masked out of the softmax, so a duplicate report is never pushed away as a negative. Training uses gradient clipping (1.0), linear warmup/decay, and `torch.amp.autocast` (bf16 on CPU and on CUDA where supported, otherwise fp16 + GradScaler on CUDA). Apple MPS runs in full precision.

**Hard-negative mining.** For each training query, BM25 top-30 documents that are **not** in the query's duplicate group are taken, highest score first. They share keywords with the query but describe a different issue. A test checks that >90% of them really overlap lexically with the query.

**Synthetic fixture (CI / tiny mode).** Each issue is a (component, symptom, environment) triple, and each concept has three surface forms (e.g. `login / signin / authentication`). Queries usually use different words from their duplicates (75% switch rate), which is why BM25 scores only 0.16 MRR. 60% of reports also contain a contrast clause such as "… but *cache* works fine". The sibling issue then has nearly the same bag of words with the broken and healthy components swapped, a role-binding distinction that rewards the cross-encoder's joint attention.

**Cross-encoder.** `[CLS] query [SEP] doc [SEP]` is encoded jointly, so every token attends across the pair. The query and document segments of the joint encoding are pooled separately into u and v, and the head scores `MLP([u, v, u·v, |u−v|]) + a·cos(u, v) + b`. This is `head: pooled`, used by tiny mode, and is trained with `BCEWithLogitsLoss` (positive-class weighting) on stage-1 top-20 candidates: duplicates are positives, and the highest-ranked non-duplicates are negatives.

*Tiny-mode specifics, found while building this.* A cross-encoder trained from a random 2-layer transformer stayed at chance loss: its hard negatives look more lexically similar than the synonym-phrased positives, and it has no pretrained knowledge to fall back on. Tiny mode therefore warm-starts the reranker from the fine-tuned bi-encoder (`cross_encoder.init_from_bi_encoder`), copying the segment-A token-type embedding into segment B so document tokens look in-distribution. The cosine skip-term gives it a sensible starting score. With a real backbone this option is off.

*Default (real backbones).* `head: pretrained` loads a checkpoint already trained for reranking, scoring head included. `loss: listwise` applies a softmax over each positive and 5 negatives, resampled every epoch from the stage-1 top 20.

**Score blending.** Candidates are ordered by `rerank_score + w · bi_score`. The pipeline picks `w` by MRR@10 on held-out training queries and stores it as `blend_weight` in `serving.json`. The API returns the blended value as `score`.

**Serving.** The corpus index (`corpus_emb_{fp32,int8}.npy`) is used only if its stored fingerprint (`.meta.json`: a hash of the ONNX model, tokenizer, document length and corpus texts) matches; otherwise it is rebuilt. That check exists because a stale index from an earlier run once silently zeroed the served-path metrics, and there are regression tests for it. Exports trace plain attention and are then fused into ONNX Runtime's BERT operators, because only about a quarter of the unfused graph's time was matrix multiplication. Reranking scores one document per worker thread, unpadded: in the padded batches, 48% of tokens were padding. Together these took MiniLM reranking from 255 to 57 ms with unchanged FP32 scores. ONNX Runtime thread spinning is disabled: on 2 cores the busy-waiting workers were starving tokenization and made end-to-end ONNX slower than PyTorch.

## Limitations / next steps

- **Duplicate detection on real issues is modest** (MRR@10 0.26 on VS Code); see the results above.
- Reranking uses up to 8 CPU cores per query, so one process serves only about 15 reranked searches per second (`rerank_k: 20`).
- The synthetic fixture is deliberately learnable; tiny-mode numbers measure pipeline correctness, not real-world quality.
- Brute-force cosine search over the corpus suits up to ~1M docs; beyond that, swap in FAISS/HNSW.

## Synthetic smoke test (`--tiny-smoke`)

A randomly initialised 2-layer BERT trained on a synthetic issue fixture, used to check the pipeline offline and in CI. **These are not real-world results.** The tables were measured before score blending, the validation split, per-channel INT8 and the faster rerank path were added.

Setup: 2,400 documents (1,200 issues × 2 duplicate reports), 960 train queries, 240 test queries. Train and test share **zero issues and zero query strings** (the pipeline asserts this). There are 2 relevant documents per query. Intel Xeon @ 2.10 GHz, 2 cores, CPU only, `torch.amp` bf16 autocast.

| System                                           |    MRR@10 |  Recall@5 | Recall@10 |   nDCG@10 |
|--------------------------------------------------|-----------|-----------|-----------|-----------|
| BM25 (lexical)                                   |    0.1640 |    0.1375 |    0.1667 |    0.1283 |
| Zero-shot Bi-Encoder (untrained tiny init)       |    0.0261 |    0.0208 |    0.0271 |    0.0202 |
| Fine-tuned Bi-Encoder (in-batch only)            |    0.8709 |    0.8833 |    0.9542 |    0.8447 |
| Fine-tuned Bi-Encoder (+hard negatives)          |    0.9182 |    0.9417 |    0.9854 |    0.8957 |
| Two-stage: Bi-Encoder + Cross-Encoder (top-20)   |    0.9441 |    0.9563 |    0.9896 |    0.9362 |
| Two-stage served via ONNX FP32                   |    0.9441 |    0.9563 |    0.9896 |    0.9362 |
| Two-stage served via ONNX INT8                   |    0.9448 |    0.9563 |    0.9896 |    0.9364 |

How to read it:
- **BM25 hard negatives help.** Both bi-encoders share data, seed, schedule and batch size; the only difference is 3 mined negatives per query. MRR@10 goes from 0.871 to 0.918, and nDCG@10 from 0.845 to 0.896.
- **Reranking helps on top of that.** Two-stage reaches MRR@10 0.944 vs 0.918 and nDCG@10 0.936 vs 0.896.
- **The served ONNX path matches PyTorch.** FP32 serving reproduces the PyTorch two-stage numbers exactly. INT8 serving is within 0.001 on every metric.
- **The "zero-shot" row is not a pretrained model in this mode.** Tiny mode has no pretrained checkpoint, so this row is an *untrained* network and is labelled as such. With a real backbone this row becomes the pretrained MiniLM.
- **Run-to-run variance.** In an earlier run with the identical config, two-stage MRR@10 was 0.9521 (vs 0.9441 here), because CPU training isn't bit-deterministic. Treat differences under ~0.01 as noise.
- **Caveat: the fixture is synthetic and easy for a learned model.** These numbers show the pipeline and ablations behave correctly. They are not evidence of quality on real GitHub issues.

**Current code.** 10% of the training queries are now held out to tune the blend weight, which leaves this small model fewer training steps. On an Apple M4 Pro GPU: bi-encoder MRR@10 0.792, cross-encoder order only 0.889, blended two-stage 0.934 (ONNX INT8: 0.934).

Training time (original run): bi-encoder 18.2 s, cross-encoder 38.6 s, full pipeline incl. ablation, export and served-path eval 78.5 s. Learned temperature: τ = 0.0473 (init 0.05).

### ONNX parity (from `artifacts/metrics.json`)

| Model | max \|PyTorch − ONNX\| | min cosine |
|---|---:|---:|
| Bi-encoder FP32 | 1.19e-7 | 1.0000000 |
| Bi-encoder INT8 | 7.50e-3 | 0.99949 |
| Cross-encoder FP32 (logits) | 9.54e-7 | – |
| Cross-encoder INT8 (logits) | 6.82e-2 | – |

FP32 parity is well under the `1e-4` requirement, which `tests/test_onnx_parity.py` enforces, including at batch size 1. INT8 file sizes: bi-encoder 1.239 → 0.401 MB, cross-encoder 1.490 → 0.467 MB.

### Serving benchmark (`scripts/bench_serving.py --iters 300`, 2 threads)

| Stage | Backend | p50 (ms) | p95 (ms) | Throughput (q/s) | p50 speedup vs PyTorch |
|---|---|---:|---:|---:|---:|
| query_encode | PyTorch FP32 | 1.497 | 2.007 | 635.7 | 1.00x |
| query_encode | ONNX FP32 | 0.587 | 0.885 | 1559.1 | 2.55x |
| query_encode | ONNX INT8 | 0.863 | 1.006 | 1144.2 | 1.74x |
| rerank_top20 | PyTorch FP32 | 8.531 | 11.570 | 114.2 | 1.00x |
| rerank_top20 | ONNX FP32 | 8.161 | 11.719 | 117.8 | 1.05x |
| rerank_top20 | ONNX INT8 | 6.957 | 9.400 | 139.0 | 1.23x |
| end_to_end_search | PyTorch FP32 | 10.438 | 15.805 | 91.8 | 1.00x |
| end_to_end_search | ONNX FP32 | 9.003 | 12.319 | 107.5 | 1.16x |
| end_to_end_search | ONNX INT8 | 8.441 | 11.249 | 115.7 | 1.24x |

End-to-end, ONNX INT8 is **1.24× faster at p50** than PyTorch FP32 (8.44 vs 10.44 ms), with p95 11.25 vs 15.81 ms. Speedups are modest because the tiny model (~0.3M parameters) is small enough that fixed costs dominate. For example, reranking 20 pairs breaks down as about 0.9 ms tokenization plus 3.8 ms ONNX INT8 inference. These tables predate the faster rerank path described under *Serving*. With MiniLM on an Apple M4 Pro, reranking 20 documents takes 57 ms in ONNX INT8 against 139 ms in PyTorch (one padded batch, 8 threads). Short benchmarks on this shared 2-core VM varied by roughly ±20% between runs.

### Environment used for the tiny-mode tables

Python 3.13.18 · torch 2.15.0 (CPU execution) · transformers 5.27.1 · onnx 1.23.2 · onnxruntime 1.29.0 · fastapi 0.168.1 · Intel Xeon @ 2.10 GHz, 2 vCPUs, no GPU.

## License

Code: [MIT](LICENSE). The issue texts in the release bundle come from GitBugs (CC BY 4.0). The base models, `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L6-v2`, have their own licenses on HuggingFace.
