#!/usr/bin/env bash
# 在「有 GPU 的节点」上跑这个脚本，验收 4 个 conda 环境是否能看到 H100。
# 下载节点无显卡，cuda 一定 False，必须到 GPU 节点验。
#   bash env/verify_gpu.sh
set -u
source /inspire/qb-ilm/project/qproject-fundationmodel/lixuefeng-253208120280/ynan/fudan-lab/graph-lab/lab-3/env/project_env.sh

echo "######## 节点 GPU 概况 ########"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv || echo "  (nvidia-smi 不可用——确认这是 GPU 节点)"
echo "CUDA_VISIBLE_DEVICES=[${CUDA_VISIBLE_DEVICES:-未设置}]"
echo

ENVS=$MINICONDA/envs
for e in compbench sd15 lmd rpg; do
  echo "######## $e ########"
  # 用 env 的 python 绝对路径 + -c；`conda run -n env python - <<heredoc` 会吞掉 stdout，cuda 行不打印
  "$ENVS/$e/bin/python" -c "import torch; ok=torch.cuda.is_available(); print('  torch', torch.__version__, '| cuda.is_available =', ok); (print('  device', torch.cuda.get_device_name(0), '| count =', torch.cuda.device_count()) if ok else print('  NO-CUDA（本节点无卡，请换 GPU 节点）'))"
done

echo
echo "######## 各 env 专属组件自检 ########"
echo "--- compbench: clip + spacy ---"
conda run -n compbench python -c "import clip,spacy; spacy.load('en_core_web_sm'); print(' clip + spacy en_core_web_sm OK')"
echo "--- sd15: diffusers ---"
conda run -n sd15 python -c "import diffusers; print(' diffusers', diffusers.__version__)"
echo "--- lmd: diffusers 必须 0.18.0 ---"
conda run -n lmd python -c "import diffusers; print(' diffusers', diffusers.__version__); assert diffusers.__version__=='0.18.0'"
echo "--- rpg: RegionalDiffusionPipeline ---"
conda run -n rpg bash -c "cd \$PROJECT_ROOT/methods/RPG-DiffusionMaster && python -c \"from RegionalDiffusion_base import RegionalDiffusionPipeline; print(' RegionalDiffusionPipeline OK')\""
echo
echo "全部 cuda=True 即验收通过 → 可进入 Phase 1（SD1.5 生成 + BLIP/CLIP 打分）。"
