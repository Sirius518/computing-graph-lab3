# 排序显著性 + 种子方差(消融 B)

## 种子方差(生成可重复性)

| method | color | shape | texture | non_spatial |
|---|---|---|---|---|
| sd15_baseline | 0.2377 | 0.1889 | 0.1795 | 0.0124 |
| lmd_plus | 0.2189 | 0.1480 | 0.1784 | 0.0177 |
| rpg | 0.1554 | 0.1544 | 0.1536 | 0.0173 |

(数值=每条 prompt 跨 4 seed 的 std 再 across-prompt 平均;越小越稳)

## 配对检验(per-prompt 均值,同 prompt 配对)


### BLIP-pooled (color+shape+texture)

| 对比 (a vs b) | n | mean Δ(a−b) | 95% CI | Wilcoxon p | 显著? |
|---|---|---|---|---|---|
| lmd_plus vs sd15_baseline | 300 | +0.1227 | [+0.0906, +0.1548] | 8.83e-12 | ✓ |
| sd15_baseline vs rpg | 300 | +0.1232 | [+0.0983, +0.1482] | 1.25e-18 | ✓ |
| lmd_plus vs rpg | 300 | +0.2459 | [+0.2112, +0.2813] | 2.47e-29 | ✓ |

### color

| 对比 (a vs b) | n | mean Δ(a−b) | 95% CI | Wilcoxon p | 显著? |
|---|---|---|---|---|---|
| lmd_plus vs sd15_baseline | 100 | +0.0776 | [+0.0158, +0.1395] | 2.86e-02 | ✓ |
| sd15_baseline vs rpg | 100 | +0.1104 | [+0.0615, +0.1591] | 4.65e-05 | ✓ |
| lmd_plus vs rpg | 100 | +0.1880 | [+0.1150, +0.2621] | 1.46e-05 | ✓ |

### shape

| 对比 (a vs b) | n | mean Δ(a−b) | 95% CI | Wilcoxon p | 显著? |
|---|---|---|---|---|---|
| lmd_plus vs sd15_baseline | 100 | +0.1630 | [+0.1139, +0.2144] | 4.94e-08 | ✓ |
| sd15_baseline vs rpg | 100 | +0.1313 | [+0.0984, +0.1662] | 7.49e-11 | ✓ |
| lmd_plus vs rpg | 100 | +0.2942 | [+0.2428, +0.3470] | 4.11e-15 | ✓ |

### texture

| 对比 (a vs b) | n | mean Δ(a−b) | 95% CI | Wilcoxon p | 显著? |
|---|---|---|---|---|---|
| lmd_plus vs sd15_baseline | 100 | +0.1275 | [+0.0773, +0.1777] | 8.83e-06 | ✓ |
| sd15_baseline vs rpg | 100 | +0.1280 | [+0.0820, +0.1738] | 1.09e-06 | ✓ |
| lmd_plus vs rpg | 100 | +0.2555 | [+0.2050, +0.3062] | 1.22e-13 | ✓ |

### non_spatial

| 对比 (a vs b) | n | mean Δ(a−b) | 95% CI | Wilcoxon p | 显著? |
|---|---|---|---|---|---|
| lmd_plus vs sd15_baseline | 100 | -0.0218 | [-0.0258, -0.0179] | 7.35e-16 | ✓ |
| sd15_baseline vs rpg | 100 | +0.0300 | [+0.0241, +0.0361] | 8.92e-14 | ✓ |
| lmd_plus vs rpg | 100 | +0.0082 | [+0.0011, +0.0153] | 5.35e-02 | — |
