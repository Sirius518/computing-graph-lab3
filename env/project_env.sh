# 所有项目 shell / agent 先 `source` 本文件，获得统一的 conda + 缓存 + pip 源设置
export PERSONAL_ROOT=/inspire/qb-ilm/project/qproject-fundationmodel/lixuefeng-253208120280/ynan
export PROJECT_ROOT=$PERSONAL_ROOT/fudan-lab/graph-lab/lab-3
export MINICONDA=$PERSONAL_ROOT/miniconda3
# 权重 / 缓存落个人盘，别撑爆 overlay 镜像盘
# ⚠️ 跨节点关键：/root(overlay) 与 /tmp 是「节点本地」的，下载节点和 GPU 节点不共享；
#    只有个人盘 /inspire/... 跨节点持久。所有权重缓存必须落个人盘，GPU 节点才找得到。
export HF_HOME=$PERSONAL_ROOT/hf_cache                 # HF 权重（SD1.5 / bert tokenizer）
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_ENDPOINT=https://hf-mirror.com               # HF 官方站 LFS 直连被卡，统一走镜像（直连可达，不依赖代理）
export TORCH_HOME=$PERSONAL_ROOT/torch_cache           # torch.hub 缓存（BLIP-VQA .pth 落这）
export CLIP_CACHE=$PERSONAL_ROOT/clip_cache            # OpenAI-CLIP 权重（CLIP_similarity.py 读它）
# 代理：github / huggingface.co / 清华源(pip+conda 镜像) 走代理可达
export http_proxy=http://127.0.0.1:7897
export https_proxy=http://127.0.0.1:7897
# pip 默认走清华源（files.pythonhosted 直连不通）
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn
# 激活 conda（channel 已在 $MINICONDA/.condarc 指向清华 conda-forge 镜像）
source $MINICONDA/etc/profile.d/conda.sh
# 切到「我们自己的」base，挤掉 xfli base（否则会读到 xfli condarc 的 defaults 频道，
# 且 which conda 指向 xfli）。之后 conda activate <env> 正常栈式叠加。
conda activate base

# ⚠️ 2026-05-30 实测网络变化（与旧 plan 不同）：
#   repo.anaconda.com / download.pytorch.org / conda.anaconda.org 走代理已 000 被拦，
#   但「直连(关代理)」全部 200。conda channel 已改用清华镜像绕开。
#   装 torch 时务必关代理走 pytorch 官方源（清华无 pytorch wheel 镜像）：
#     http_proxy= https_proxy= pip install torch==X torchvision==Y --index-url https://download.pytorch.org/whl/cuXXX
