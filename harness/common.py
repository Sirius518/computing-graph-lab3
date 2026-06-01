"""共享工具：加载配置、路径与文件命名约定。

命名约定与 T2I-CompBench 对齐：图片存为 `<prompt>_<idx:06d>.png`，
放在 `<images_dir>/<method>/<category>/samples/` 下；评测时把 out_dir
指到 `<images_dir>/<method>/<category>`（其下含 samples/）。
"""
from __future__ import annotations

import pathlib
from typing import Any

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_config(path: str | pathlib.Path | None = None) -> dict[str, Any]:
    path = pathlib.Path(path) if path else ROOT / "harness" / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(p: str | pathlib.Path) -> pathlib.Path:
    """相对路径一律相对于项目根目录解析。"""
    p = pathlib.Path(p)
    return p if p.is_absolute() else ROOT / p


def prompts_file(cfg: dict, category: str) -> pathlib.Path:
    return resolve(cfg["paths"]["prompts_dir"]) / f"{category}.txt"


def out_dir(cfg: dict, method: str, category: str) -> pathlib.Path:
    """T2I-CompBench 评测脚本指向的 out_dir（其下含 samples/）。"""
    return resolve(cfg["paths"]["images_dir"]) / method / category


def samples_dir(cfg: dict, method: str, category: str) -> pathlib.Path:
    return out_dir(cfg, method, category) / "samples"


def image_name(prompt: str, idx: int) -> str:
    """与 T2I-CompBench 一致：prompt 文本作前缀 + 6 位序号。"""
    return f"{prompt.strip()}_{idx:06d}.png"


def read_prompts(path: str | pathlib.Path) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def result_file(cfg: dict, method: str, category: str) -> pathlib.Path:
    return resolve(cfg["paths"]["results_dir"]) / method / f"{category}.json"
