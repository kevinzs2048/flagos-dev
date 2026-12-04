#!/bin/bash
# Qwen4-35B-A3B W8A8 (FlagRelease weights, released image on :8000) evaluation driver, 2026-12-04.
S=~/flageval_outputs/status.txt
log() { echo "[$(date '+%F %T')] $*" >> $S; }
cx() { sudo -n podman exec flageval_llmeval bash -lc "$1"; }
running() { cx "pgrep -f '[b]ash llmrun.sh' >/dev/null"; }
OUT=/mnt/FlagOS/lighteval_shells/outputs
log "driver start"
while running; do sleep 60; done
log "smoke done: $(cx "grep -h '评测完成' $OUT/qwen4_smoke.log" | sed 's/.*评测完成，/ /' | tr '\n' ' ')"
cx "grep -q '评测完成' $OUT/qwen4_smoke.log" || { log "SMOKE_FAILED"; exit 1; }
# full LLM run (same eval_model: the 5 smoke samples per task come from its cache, same parameters)
cx "sed -i 's/\"limit\": 5/\"limit\": 0/' /mnt/FlagOS/lighteval_shells/eval_configs/qwen4_llm.json && grep limit /mnt/FlagOS/lighteval_shells/eval_configs/qwen4_llm.json" >> $S
log "start LLM full (math_500, gpqa_diamond_generative_cot)"
cx "cd /mnt/FlagOS/lighteval_shells/shs && setsid nohup bash llmrun.sh ../eval_configs/qwen4_llm.json > $OUT/qwen4_full.log 2>&1 < /dev/null &"
sleep 30
while running; do sleep 120; done
log "LLM full done: $(cx "grep -h '评测完成\|评测失败\|评测终止' $OUT/qwen4_full.log" | sed 's/.*\] //' | tr '\n' ' ')"
cx "grep -h -E '^\|(math_500|gpqa)' $OUT/qwen4_full.log" >> $S
# multimodal: evalscope against the same server, same sampling parameters
cd ~/eval395; export LD_LIBRARY_PATH=$HOME/opt/cpython-3.12.12/lib; unset PYTHONPATH
run() { log "start $1"; venv/bin/python run_eval_flageval.py --model Qwen4-35B-A3B-W8A8 --dataset $2 ${3:+--subsets "$3"} ${4:+--limit $4} --batch-size 16 --work-dir out_flageval/$1 > out_flageval_$1.log 2>&1; log "end $1 rc=$? $(grep -o '\[RESULT\].*' out_flageval_$1.log | tail -c 400)"; }
mkdir -p out_flageval
run mm_bench mm_bench en 1000
run mm_star mm_star "" ""
log "ALL_DONE"
