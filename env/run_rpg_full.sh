#!/usr/bin/env bash
# =============================================================================
# RPG 全量(Phase 2 方法二):gen_rpg(2卡 prompt 分片 + 规划缓存) -> evaluate_parallel -> 汇总
# 规划器走 OpenRouter qwen(mllm.py 已改);RPG 区域扩散 SD1.5@512,生成快。
# 用法: export OPENAI_API_KEY=<OpenRouter key> && bash env/run_rpg_full.sh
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
cats="color shape texture non_spatial"

echo "===== [1] RPG 生成(2卡 prompt 分片 + 规划缓存)====="
cd $RPG
S=$(date +%s)
for cat in $cats; do
  echo "  [$cat] 前50->卡0, 后50->卡1..."
  CUDA_VISIBLE_DEVICES=0 $PYR gen_rpg.py --categories $cat --skip-prompts 0  --num-prompts 50 > $LAB/logs/rpg_full_${cat}_g0.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 $PYR gen_rpg.py --categories $cat --skip-prompts 50 --num-prompts 50 > $LAB/logs/rpg_full_${cat}_g1.log 2>&1 &
  wait
  echo "    $cat: $(find $LAB/data/images/rpg/$cat/samples -name '*.png' 2>/dev/null | wc -l) 张 (预期 400)"
done
echo "  生成总耗时: $(( ($(date +%s)-S)/60 )) 分钟"

echo "===== [2] 评测 rpg(分片 2 卡, 离线)====="
cd $LAB
export TORCH_HOME=$PROOT/torch_cache TRANSFORMERS_OFFLINE=1
$CB -m harness.evaluate_parallel --method rpg --phase1 --gpus 0 1 --shards 2

echo "===== [3] 汇总(三方对比表)====="
$SD15 -m harness.aggregate --phase1
cat $LAB/results/summary.md
echo "===== RPG 全量完成 ====="
