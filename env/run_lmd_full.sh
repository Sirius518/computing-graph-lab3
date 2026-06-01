#!/usr/bin/env bash
# =============================================================================
# LMD+ 全量(Phase 2 方法一):stage1 布局(API) -> stage2 生图(方案A加速+2卡分片)
#   -> 归一化 -> evaluate_parallel 同口径打分 -> 汇总
# 需先 export OPENAI_API_KEY(OpenRouter key);用法: export OPENAI_API_KEY=... && bash env/run_lmd_full.sh
# 预估 ~5-6h(stage2 是大头)。过夜跑。
# =============================================================================
set -u
: "${OPENAI_API_KEY:?请先 export OPENAI_API_KEY(OpenRouter key)}"
PROOT=/inspire/qb-ilm/project/qproject-fundationmodel/lixuefeng-253208120280/ynan
LAB=$PROOT/fudan-lab/graph-lab/lab-3
LMD=$LAB/methods/LLM-groundedDiffusion
PY=$PROOT/miniconda3/envs/lmd/bin/python
SD15=$PROOT/miniconda3/envs/sd15/bin/python
CB=$PROOT/miniconda3/envs/compbench/bin/python
export COMPBENCH_PROMPT_DIR=$LAB/data/prompts
export HF_HOME=$PROOT/hf_cache
cats="color shape texture non_spatial"
mkdir -p $LAB/logs

echo "===== [0] 清理冒烟产物(避免归一化混淆)====="
rm -rf $LMD/img_generations/*lmdsmoke* $LMD/img_generations/*atest* $LAB/data/images/lmd_plus

echo "===== [1] Stage1 全量出布局(100条/类, 前5条缓存命中跳过)====="
export COMPBENCH_LIMIT=0
cd $LMD
for cat in $cats; do
  $PY prompt_batch.py --prompt-type compbench_$cat --model gpt-4 --auto-query --always-save --template_version v0.1 > $LAB/logs/lmd_full_s1_$cat.log 2>&1
  echo "  $cat: $($PY -c "import json;print(len(json.load(open('cache/cache_compbench_${cat}_v0.1_gpt-4.json'))))" 2>/dev/null) 条布局"
done

echo "===== [2] Stage2 全量生图(方案A加速 + 2卡prompt分片, repeats=4)====="
export HF_HUB_OFFLINE=1
A_ARGS="--overall_max_index_step 15 --overall_max_iter 2 --overall_loss_threshold 7.0"
COMMON="--model gpt-4 --save-suffix lmdfull --run-model lmd_plus --template_version v0.1 --repeats 4 --regenerate 1 --force_run_ind 0 --no-scale-boxes-default"
S2START=$(date +%s)
for cat in $cats; do
  echo "  [$cat] 2卡分片(前50->卡0, 后50->卡1)..."
  CUDA_VISIBLE_DEVICES=0 $PY generate.py --prompt-type compbench_$cat $COMMON $A_ARGS --skip_first_prompts 0  --num_prompts 50 > $LAB/logs/lmd_full_s2_${cat}_g0.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 $PY generate.py --prompt-type compbench_$cat $COMMON $A_ARGS --skip_first_prompts 50 --num_prompts 50 > $LAB/logs/lmd_full_s2_${cat}_g1.log 2>&1 &
  wait
  echo "    $cat 生成图数: $(find img_generations/*compbench_${cat}_lmdfull*/run0 -name 'img_*.png' 2>/dev/null | wc -l) (预期 400)"
done
echo "  Stage2 总耗时: $(( ($(date +%s)-S2START)/60 )) 分钟"

echo "===== [3] 归一化(repeats=4)====="
cd $LAB
$SD15 -m harness.normalize_lmd --phase1 --repeats 4

echo "===== [4] 评测 lmd_plus(分片 2 卡, 离线)====="
export TORCH_HOME=$PROOT/torch_cache TRANSFORMERS_OFFLINE=1
$CB -m harness.evaluate_parallel --method lmd_plus --phase1 --gpus 0 1 --shards 2

echo "===== [5] 汇总 ====="
$SD15 -m harness.aggregate --phase1
cat $LAB/results/summary.md
echo "===== LMD+ 全量完成 ====="
