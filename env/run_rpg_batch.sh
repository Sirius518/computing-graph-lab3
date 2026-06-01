#!/usr/bin/env bash
# =============================================================================
# RPG 批量(两阶段, GPU 不空等):
#   [1] 并发规划 plan_rpg(线程池, 合并已有缓存+补缺, 不占 GPU)
#   [2] 2卡纯生成 gen_rpg(读统一缓存, GPU 满载, exist 跳过已生成的图)
#   [3] 评测 evaluate_parallel  [4] 汇总
# 已生成的图与已缓存的规划全部复用,不重做。
# 用法: export OPENAI_API_KEY=<OpenRouter key> && bash env/run_rpg_batch.sh
# =============================================================================
set -u
: "${OPENAI_API_KEY:?请先 export OPENAI_API_KEY(OpenRouter key)}"
PROOT=/inspire/qb-ilm/project/qproject-fundationmodel/lixuefeng-253208120280/ynan
LAB=$PROOT/fudan-lab/graph-lab/lab-3
RPG=$LAB/methods/RPG-DiffusionMaster
PYR=$PROOT/miniconda3/envs/rpg/bin/python
SD15=$PROOT/miniconda3/envs/sd15/bin/python
CB=$PROOT/miniconda3/envs/compbench/bin/python
export HF_HOME=$PROOT/hf_cache HF_HUB_OFFLINE=1
mkdir -p $LAB/logs
cd $RPG

echo "===== [1] 并发规划(线程池 workers=16, 合并已有缓存, 补缺)====="
S=$(date +%s)
$PYR plan_rpg.py --phase1 --workers 16 > $LAB/logs/rpg_plan.log 2>&1
echo "  规划耗时: $(( ($(date +%s)-S)/60 )) 分钟"
for cat in color shape texture non_spatial; do
  echo "    $cat 缓存: $($PYR -c "import json;print(len(json.load(open('rpg_layout_cache/${cat}.json'))))" 2>/dev/null) 条"
done

echo "===== [2] 2卡纯生成(读统一缓存, GPU 满载, exist 跳过)====="
S=$(date +%s)
for cat in color shape texture non_spatial; do
  CUDA_VISIBLE_DEVICES=0 $PYR gen_rpg.py --categories $cat --skip-prompts 0  --num-prompts 50 > $LAB/logs/rpg_gen_${cat}_g0.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 $PYR gen_rpg.py --categories $cat --skip-prompts 50 --num-prompts 50 > $LAB/logs/rpg_gen_${cat}_g1.log 2>&1 &
  wait
  echo "    $cat: $(find $LAB/data/images/rpg/$cat/samples -name '*.png' 2>/dev/null | wc -l)/400"
done
echo "  生成耗时: $(( ($(date +%s)-S)/60 )) 分钟"

echo "===== [3] 评测 rpg(分片 2 卡, 离线)====="
cd $LAB
export TORCH_HOME=$PROOT/torch_cache TRANSFORMERS_OFFLINE=1
$CB -m harness.evaluate_parallel --method rpg --phase1 --gpus 0 1 --shards 2

echo "===== [4] 汇总(三方对比表)====="
$SD15 -m harness.aggregate --phase1
cat $LAB/results/summary.md
echo "===== RPG 批量完成 ====="
