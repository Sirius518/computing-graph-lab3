#!/usr/bin/env bash
# =============================================================================
# RPG 修复重跑: 修缓存单区(避免 split_ratio2 bug) -> 2卡重生成失败图(exist 跳过已成功)
#   -> 评测 -> 汇总。gen 读缓存命中、不调 API(缓存已全)。
# 用法: bash env/run_rpg_fix.sh  (若缓存有漏需现调则先 export OPENAI_API_KEY)
# =============================================================================
set -u
PROOT=/inspire/qb-ilm/project/qproject-fundationmodel/lixuefeng-253208120280/ynan
LAB=$PROOT/fudan-lab/graph-lab/lab-3
RPG=$LAB/methods/RPG-DiffusionMaster
PYR=$PROOT/miniconda3/envs/rpg/bin/python
SD15=$PROOT/miniconda3/envs/sd15/bin/python
CB=$PROOT/miniconda3/envs/compbench/bin/python
export OPENAI_API_KEY="${OPENAI_API_KEY:-x}"
export HF_HOME=$PROOT/hf_cache HF_HUB_OFFLINE=1
mkdir -p $LAB/logs; cd $RPG

echo "===== [1] 修缓存(单区 -> 2区)====="
$PYR fix_cache.py

echo "===== [2] 2卡重生成(exist 跳过已成功的, 补失败的)====="
S=$(date +%s)
for cat in color shape texture non_spatial; do
  CUDA_VISIBLE_DEVICES=0 $PYR gen_rpg.py --categories $cat --skip-prompts 0  --num-prompts 50 > $LAB/logs/rpg_fix_${cat}_g0.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 $PYR gen_rpg.py --categories $cat --skip-prompts 50 --num-prompts 50 > $LAB/logs/rpg_fix_${cat}_g1.log 2>&1 &
  wait
  echo "    $cat: $(find $LAB/data/images/rpg/$cat/samples -name '*.png' 2>/dev/null | wc -l)/400"
done
echo "  重生成耗时: $(( ($(date +%s)-S)/60 )) 分钟"

echo "===== [3] 评测 rpg(分片2卡)====="
cd $LAB
export TORCH_HOME=$PROOT/torch_cache TRANSFORMERS_OFFLINE=1
$CB -m harness.evaluate_parallel --method rpg --phase1 --gpus 0 1 --shards 2

echo "===== [4] 汇总(三方对比)====="
$SD15 -m harness.aggregate --phase1
cat $LAB/results/summary.md
echo "===== RPG 修复重跑完成 ====="
