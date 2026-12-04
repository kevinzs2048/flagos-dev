# Evaluation: Qwen4-35B-A3B W8A8 on AMD Ryzen AI Max+ 395 (2026-12-04/05)

The released image with the ModelScope weights scores MATH-500 93.80, GPQA_Diamond 82.32, MMBench_en 93.00 and
MMStar 80.53 under the FlagEval sampling settings (temperature 1.0, top_p 0.95, top_k 20, thinking on).

| Benchmark | Questions | Harness | Metric | Score |
|---|---:|---|---|---:|
| MATH-500 | 500 | FlagEval `flageval-llmeval:v1` (lm_eval) | exact_match | **93.80** (± 1.08) |
| GPQA_Diamond | 198 | FlagEval `flageval-llmeval:v1` (lm_eval) | exact_match, strict-match | **82.32** (± 2.72) |
| MMBench_en | 1000 | evalscope 1.11.1 | accuracy | **93.00** |
| MMStar | 1500 (full) | evalscope 1.11.1 | accuracy | **80.53** |

All requests succeeded: 0 timeouts, 0 refusals, 0 errored samples. Not submitted to the FlagEval online platform.
GPQA's `flexible-extract` filter gives 65.66; FlagEval's `llmrun.sh` reports `strict-match` as the score, which is
used above. Raw results: [evidence/eval/](evidence/eval/).

## What was evaluated

| Item | Value |
|---|---|
| Weights | ModelScope `FlagRelease/Qwen4-35B-A3B-W8A8-amd-FlagOS`, downloaded 2026-12-04 (33 safetensors shards, 75 GB, with `tokenizer-compat/`) |
| Inference image | the released Harbor image, manifest `sha256:29c48f63ddc5049a040a70cc268e0dc3264e807ba9ae102f50788039b125cbcf` (see [README](README.md)) |
| Server | `serve-model` entrypoint with `MAX_MODEL_LEN=40960`, `MAX_NUM_SEQS=16` (otherwise the released defaults), port 8000, compiler caches mounted |
| Host | mi395: Ryzen AI Max+ 395 / Radeon 8060S (gfx1151), Ubuntu 26.04, kernel 7.0.0-44, in-kernel amdgpu |

```bash
docker run -d --name qwen4-eval --network host --ipc=host --device=/dev/kfd --device=/dev/dri --group-add video \
  --security-opt seccomp=unconfined -e MAX_MODEL_LEN=40960 -e MAX_NUM_SEQS=16 \
  -v /data/models/Qwen4-35B-A3B-W8A8:/models/Qwen4-35B-A3B-W8A8:ro \
  -v /data/flagos-triton:/root/.triton -v /data/flagos-cache:/root/.cache <released image>
```

Sampling parameters, identical for all four benchmarks:
`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`, thinking on
(Qwen4 chat template default), served model name `Qwen4-35B-A3B-W8A8`.

## MATH-500 and GPQA_Diamond: FlagEval `flageval-llmeval:v1`

Image `harbor.baai.ac.cn/flageval/flageval-llmeval:v1`
(`sha256:1396e5d63553530425db81ebf9a724aa98dc2e11aaf2e677c908f991a9cb7ce3`): FlagEval's `lighteval_shells` on top of
their lm-evaluation-harness fork; datasets are cached inside the image (offline).

```bash
docker run -d --name flageval_llmeval --network host \
  -v /data/flageval_outputs/llm:/mnt/FlagOS/lighteval_shells/outputs harbor.baai.ac.cn/flageval/flageval-llmeval:v1
docker cp qwen4_llm.json flageval_llmeval:/mnt/FlagOS/lighteval_shells/eval_configs/
docker exec flageval_llmeval bash -lc 'cd /mnt/FlagOS/lighteval_shells/shs && \
  setsid nohup bash llmrun.sh ../eval_configs/qwen4_llm.json > ../outputs/qwen4_full.log 2>&1 < /dev/null &'
```

[`qwen4_llm.json`](evidence/eval/qwen4_llm.json) (as run; `limit` was 5 for the smoke run, 0 for the full run):
tasks `math_500` and `gpqa_diamond_generative_cot`, `gen_kwargs` with the sampling parameters above and
`max_model_len=40960`, from which `llmrun.sh` derives `max_gen_toks` = 38112 (MATH-500) and 36069 (GPQA),
`num_concurrent` 16, `timeout` 10800 s, `max_retries` 10.

lm_eval forwards every `gen_kwargs` key it does not consume itself (`top_k`, `min_p`, `presence_penalty`,
`repetition_penalty`) in the request body; the vLLM server accepts them as sampling parameters. The effective values
are printed in the log line `math_500: Using gen_kwargs: {...}`.

| Run | Questions | Wall time | Score |
|---|---:|---:|---|
| smoke (`limit` 5) | 5 + 5 | 1 m 12 s + 0 m 55 s | 5/5, 5/5 |
| MATH-500 full | 500 | 76 m 50 s | 93.80 |
| GPQA_Diamond full | 198 | 171 m 58 s | 82.32 |

## MMBench_en and MMStar: evalscope

`harbor.baai.ac.cn/flageval/flageval-mmeval:v1`
(`sha256:8ababc246ebdfbc4783bc2be53cc796973c3fbf3229ff0c5965baa3d145d14a4`, FlagEvalMM 0.3.5) registers only `erqa`,
`cii_bench`, `ocrbench` and `mmmu` in `vlmrun.sh` and ships neither MMBench nor MMStar. The FlagEval platform lists
these two benchmarks as the evalscope datasets `evalscope-mm_bench` / `evalscope-mm_star`, so they were run with
evalscope 1.11.1 against the same server with the same sampling parameters:
[`run_eval_flageval.py`](evidence/eval/run_eval_flageval.py) (OpenAI API, `extra_body` carries `top_k`, `min_p`,
`repetition_penalty` and `enable_thinking`; `max_tokens` 32000; answers are taken after `</think>`; 16 concurrent).

```bash
python run_eval_flageval.py --model Qwen4-35B-A3B-W8A8 --dataset mm_bench --subsets en --limit 1000 --batch-size 16 --work-dir out/mm_bench
python run_eval_flageval.py --model Qwen4-35B-A3B-W8A8 --dataset mm_star --batch-size 16 --work-dir out/mm_star
```

| Run | Questions | Wall time | Score |
|---|---:|---:|---|
| MMBench_en (first 1000 of the `en` subset) | 1000 | 72 m | 93.00 |
| MMStar (all 6 categories, full) | 1500 | 180 m | 80.53 |

MMStar by category (250 each): coarse perception 73.2, fine-grained perception 65.6, instance reasoning 81.6,
logical reasoning 88.4, math 93.6, science & technology 80.8.

## Notes

1. **Turn off the outbound notifications first.** `llmrun.sh` and `vlmrun.sh` post progress to a FlagEval Feishu group;
   an empty `feishu_webhook` falls back to the built-in webhook. Set it to an unreachable local address
   (`http://127.0.0.1:9/feishu-disabled` here). `vlm_config.json` also has `sync.enabled: true` (result upload to
   KS3): set it to `false` before using `vlmrun.sh`.
2. **`eval_model` is the cache key.** Same `eval_model` + task reuses cached answers, even if `gen_kwargs` changed.
   Use a new `eval_model` for different weights or sampling parameters. The smoke run and the full run here share one
   `eval_model` on purpose (same parameters), so the 5 smoke answers per task were reused.
3. **Smoke first** (`limit` 5), check that a score appears, then set `limit` 0.
4. **Results stay inside the container.** `llmrun.sh` writes `results_*.json` and `eval_stats_*.json` under
   `/mnt/FlagOS/lighteval_shells/shs/outputs/<eval_model>/`, not under the mounted `outputs/`; copy them out
   (`docker cp`) before removing the container. Do not restart the container mid-run (its internal cache is lost).
5. **`--network host`** on the evaluation containers so `127.0.0.1:8000` reaches the server.
6. **Thinking makes GPQA slow.** At 16 concurrent requests the server generates ~128 tokens/s in total; many GPQA
   answers run to 10K+ tokens and the last few to the 36K cap, so GPQA took 2 h 52 m for 198 questions.
7. **Automation pitfall.** A watcher that runs `pgrep -f 'bash llmrun.sh'` through `bash -lc "…"` matches its own
   shell and never sees the run end; use `pgrep -f '[b]ash llmrun.sh'` or a PID file.
8. **Not comparable with earlier numbers.** The 2026-12-03 evalscope run (MATH-500 95.00, temperature 0.9, a local
   PLE-INT8 checkpoint, MMStar sampled to 1002 questions) used a different harness, sampling and checkpoint.

## Files

| File | Content |
|---|---|
| `evidence/eval/qwen4_llm.json` | FlagEval LLM config as run (full run) |
| `evidence/eval/math_500_results.json`, `gpqa_diamond_results.json` | lm_eval results (scores, stderr, effective configs) |
| `evidence/eval/math_500_eval_stats.json`, `gpqa_diamond_eval_stats.json` | sample counts, timeouts, refusal rate |
| `evidence/eval/mm_bench.json`, `mm_star.json` | evalscope reports |
| `evidence/eval/run_eval_flageval.py`, `drive_flageval.sh` | evalscope runner and the driver that ran all four |
| `evidence/eval/status.txt` | driver timeline |
