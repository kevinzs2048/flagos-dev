import argparse, os
from evalscope import TaskConfig, run_task
from evalscope.constants import EvalType
# mirrors auto-day0 models/zhenwu/qwen4-35b-a3b/eval/run_qwen4_math500.py
p = argparse.ArgumentParser()
p.add_argument('--dataset', required=True)          # math_500 | gpqa | mm_bench | mm_star
p.add_argument('--subsets', default='')
p.add_argument('--model', default='qwen4-35b-a3b')
p.add_argument('--api-url', default='http://127.0.0.1:8000/v1')
p.add_argument('--work-dir', required=True)
p.add_argument('--limit', type=int, default=0)
p.add_argument('--batch-size', type=int, default=16)
p.add_argument('--max-tokens', type=int, default=32000)
a = p.parse_args()
# 2026-12-04 FlagEval spec from the user: temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
# presence_penalty=0.0, repetition_penalty=1.0, thinking on
gen = {'temperature': 1.0, 'top_p': 0.95, 'presence_penalty': 0.0, 'max_tokens': a.max_tokens,
       'extra_body': {'top_k': 20, 'min_p': 0.0, 'repetition_penalty': 1.0,
                      'chat_template_kwargs': {'enable_thinking': True}},
       'stream': True, 'timeout': 10800, 'n': 1}
dargs = {'few_shot_num': 0, 'filters': {'remove_until': '</think>'}}
if a.subsets:
    dargs['subset_list'] = a.subsets.split(',')
kw = dict(model=a.model, model_id=a.model, api_url=a.api_url, api_key='EMPTY',
          eval_type=EvalType.OPENAI_API, datasets=[a.dataset], dataset_args={a.dataset: dargs},
          eval_batch_size=a.batch_size, generation_config=gen, dataset_hub='modelscope',
          work_dir=a.work_dir, no_timestamp=True, ignore_errors=True)
# resume only when a previous run left predictions (fresh dir + use_cache trips identity check)
if os.path.isdir(os.path.join(a.work_dir, 'predictions')):
    kw['use_cache'] = a.work_dir
if a.limit:
    kw['limit'] = a.limit
print(f'[RUN] {a.dataset} subsets={a.subsets or "default"} limit={a.limit or "full"} gen={gen}', flush=True)
print('[RESULT]', run_task(task_cfg=TaskConfig(**kw)), flush=True)
