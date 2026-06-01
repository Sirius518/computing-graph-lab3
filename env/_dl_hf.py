"""下载 HF 上的 Phase 1 资源到 HF_HOME（个人盘）。经 HF_ENDPOINT 镜像直连，不走代理。
独立 .py 文件运行（不要用 `conda run python - <<heredoc`，conda run 不转发 stdin 会空跑假成功）。
"""
import os

print("HF_ENDPOINT =", os.environ.get("HF_ENDPOINT"))
print("HF_HOME     =", os.environ.get("HF_HOME"))
print("http_proxy  =", os.environ.get("http_proxy") or "(空=直连)")

# 1) bert-base-uncased tokenizer —— BLIP init_tokenizer() 需要（很小）
from transformers import BertTokenizer
t = BertTokenizer.from_pretrained("bert-base-uncased")
print("✅ bert tokenizer cached, vocab_size =", t.vocab_size)

# 2) SD1.5 diffusers 子目录全套（默认精度 + safety_checker；不要 fp16/单文件 ckpt）
from huggingface_hub import snapshot_download
p = snapshot_download(
    "sd-legacy/stable-diffusion-v1-5",
    ignore_patterns=["*.ckpt", "*.onnx", "*.onnx_data", "*.msgpack", "*.h5",
                     "*non_ema*", "*fp16*", "v1-5-pruned*", "*.pt"],
)
print("✅ SD1.5 snapshot ->", p)
