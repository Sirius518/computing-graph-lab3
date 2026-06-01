#!/usr/bin/env bash
# =============================================================================
# 消融收尾编排:在 D 生成 + C 规划都完成后运行。
#   [1] D 评测(rpg_br00/03/07/09,保留 per-image)
#   [2] C 生成:GPU0=RPG-C(rpg_qwen7b) | GPU1=LMD-C stage2(lmd_plus_qwen7b)
#   [3] LMD-C 归一化
#   [4] C 评测(rpg_qwen7b + lmd_plus_qwen7b)
#   [5] 汇总 + base_ratio 出图 + 子集分层/显著性
# 前置:D 的 rpg_br* 已生成;rpg_layout_cache_qwen7b 与 LMD _gpt-4-weak 缓存已规划好。
# 用法:export OPENAI_API_KEY=<key> && bash env/run_ablation_finish.sh
# =============================================================================
set -u
: "${OPENAI_API_KEY:?请先 export OPENAI_API_KEY}"
PROOT=/inspire/qb-ilm/project/qproject-fundationmodel/lixuefeng-253208120280/ynan
LAB=$PROOT/fudan-lab/graph-lab/lab-3
RPG=$LAB/methods/RPG-DiffusionMaster
LMD=$LAB/methods/LLM-groundedDiffusion
PYR=$PROOT/miniconda3/envs/rpg/bin/python
PYL=$PROOT/miniconda3/envs/lmd/bin/python
SD15=$PROOT/miniconda3/envs/sd15/bin/python
CB=$PROOT/miniconda3/envs/compbench/bin/python
export http_proxy=http://127.0.0.1:7897 https_proxy=http://127.0.0.1:7897
export HF_HOME=$PROOT/hf_cache TORCH_HOME=$PROOT/torch_cache
export COMPBENCH_PROMPT_DIR=$LAB/data/prompts
cd "$LAB"; mkdir -p logs
SUBSET=30

echo "===== [1] D 评测:rpg_br00/03/07/09(2 卡并行,非分片保留 per-image)====="
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
CUDA_VISIBLE_DEVICES=0 $CB -u -m harness.evaluate --method rpg_br00 --phase1 > logs/eval_br00.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $CB -u -m harness.evaluate --method rpg_br03 --phase1 > logs/eval_br03.log 2>&1 &
wait
CUDA_VISIBLE_DEVICES=0 $CB -u -m harness.evaluate --method rpg_br07 --phase1 > logs/eval_br07.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $CB -u -m harness.evaluate --method rpg_br09 --phase1 > logs/eval_br09.log 2>&1 &
wait
echo "  D 评测完成"

echo "===== [2] C 生成:GPU0=RPG-C | GPU1=LMD-C stage2(前 $SUBSET 条)====="
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE   # 生成阶段可能需联网(缓存未命中时调 API)
# --- GPU0: RPG-C(复用 qwen7b 规划缓存)---
( cd "$RPG"; CUDA_VISIBLE_DEVICES=0 RPG_PLANNER_MODEL=qwen/qwen-2.5-7b-instruct HF_HUB_OFFLINE=1 \
    $PYR -u gen_rpg.py --phase1 --limit $SUBSET --cache-dir rpg_layout_cache_qwen7b --output-method rpg_qwen7b \
    > "$LAB/logs/gen_rpg_qwen7b.log" 2>&1 ) &
GP0=$!
# --- GPU1: LMD-C stage2(弱模型布局已缓存;方案A加速;save-suffix weak7b)---
A_ARGS="--overall_max_index_step 15 --overall_max_iter 2 --overall_loss_threshold 7.0"
COMMON="--model gpt-4-weak --save-suffix weak7b --run-model lmd_plus --template_version v0.1 --repeats 4 --regenerate 1 --force_run_ind 0 --no-scale-boxes-default"
( cd "$LMD"; for cat in color shape texture non_spatial; do
    CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 LMD_WEAK_MODEL=qwen/qwen-2.5-7b-instruct \
      $PYL generate.py --prompt-type compbench_$cat $COMMON $A_ARGS --skip_first_prompts 0 --num_prompts $SUBSET \
      > "$LAB/logs/gen_lmd_weak_$cat.log" 2>&1
  done ) &
GP1=$!
wait $GP0; echo "  RPG-C 退出码 $?"
wait $GP1; echo "  LMD-C 退出码 $?"
echo "  rpg_qwen7b 图数: $(find data/images/rpg_qwen7b -name '*.png' 2>/dev/null | wc -l)"

echo "===== [3] LMD-C 归一化 -> data/images/lmd_plus_qwen7b ====="
$SD15 -m harness.normalize_lmd --phase1 --repeats 4 --limit $SUBSET --method-name lmd_plus_qwen7b --save-suffix weak7b
echo "  lmd_plus_qwen7b 图数: $(find data/images/lmd_plus_qwen7b -name '*.png' 2>/dev/null | wc -l)"

echo "===== [4] C 评测:rpg_qwen7b + lmd_plus_qwen7b ====="
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
CUDA_VISIBLE_DEVICES=0 $CB -u -m harness.evaluate --method rpg_qwen7b      --phase1 > logs/eval_rpg_qwen7b.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $CB -u -m harness.evaluate --method lmd_plus_qwen7b --phase1 > logs/eval_lmd_qwen7b.log 2>&1 &
wait
echo "  C 评测完成"

echo "===== [5] 汇总 + base_ratio 曲线 + 子集分层/显著性 ====="
$SD15 -m harness.aggregate --phase1
$CB -m harness.plot_base_ratio --subset $SUBSET 2>&1 | tail -12
echo "--- 子集(前$SUBSET)三方 vs 弱规划器,分层/显著性 ---"
$CB -m harness.stratify    --phase1 --subset $SUBSET 2>&1 | tail -2
$CB -m harness.significance --phase1 --subset $SUBSET 2>&1 | tail -2
echo "ABLATION_FINISH_DONE"
