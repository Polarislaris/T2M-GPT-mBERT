# 基于 T2M-GPT 的双语文本到动作扩展

本仓库在 T2M-GPT 上实现了中文有效输入能力，并提供了两种 mBERT 方案与 CLIP baseline 的双语评测：

- projection-only：冻结 mBERT，仅训练 768->512 投影层。
- mBERT+projection：训练 mBERT 最后两层（encoder layer 10/11）+ 投影层。

## 1. 在 T2M-GPT 上做了什么改进，以及如何实现中文有效输入

### 核心改进

1. 在原始 CLIP 文本编码路径之外，增加了 mBERT 文本编码路径。
2. 增加 projection-only 训练，用投影层把 mBERT 特征对齐到 CLIP 的 512 维条件空间。
3. 增加联合微调模式，同时训练 mBERT 最后两层和投影层。
4. 增加 HumanML3D test 的中英双语评测流程，支持固定抽样与自动 EN->ZH 翻译。
5. 增加 checkpoint 自动解析优先级，优先使用联合训练目录 `HML3D_mBERT_last2_proj`，并回退到 projection-only 模型。

### 中文输入生效路径

中文文本按以下流程进入 T2M-GPT：

1. 中文句子 -> mBERT tokenizer/encoder。
2. mBERT 768 维特征 -> 学习得到的 512 维投影层。
3. 512 维条件特征 -> T2M-GPT transformer + VQ decoder。
4. 输出动作 -> `.npy` 和 `.gif` 可视化文件。

这个设计保持了 T2M-GPT 的生成骨干不变，仅通过 mBERT + 投影桥接实现多语言语义对齐。

## 2. 结合 img 图片与 CSV 的图表/表格对照与说明

### 图表（由 `output_eval_bilingual/*.csv` 自动生成）

![Overall Delta by Run](img/bilingual_overall_delta_by_run.png)

![English Delta by Regime](img/bilingual_en_delta_by_regime.png)

![Chinese Delta by Regime](img/bilingual_zh_delta_by_regime.png)

### 数据来源

- 每次实验明细：`img/bilingual_eval_run_detail.csv`
- 按方案汇总：`img/bilingual_eval_regime_summary.csv`
- 自动文本报告：`img/bilingual_eval_report.txt`

### 表 A：每次实验中 mBERT 相对 CLIP 的整体差值

`delta_motion_mse_improve` 和 `delta_frame_gap_improve` 为正时表示 mBERT 更好。

| Run | Regime | Pairs Success | delta_text_cos | delta_motion_cos | delta_motion_mse_improve | delta_frame_gap_improve |
|---|---|---:|---:|---:|---:|---:|
| HML3D_TEST100_EN_ZH_20260419_124233 | projection-only | 54 | 0.1792 | 0.2956 | 0.0152 | 27.6296 |
| HML3D_TEST100_EN_ZH_LAST2_20260419_144426 | mBERT+projection | 54 | 0.1774 | 0.2235 | -0.0167 | -3.0370 |

### 表 B：按方案汇总的 EN/ZH GT 指标差值

下表中 MSE/GAP 列采用 `CLIP - mBERT`，因此正值表示 mBERT 改善。

| Regime | delta_en_cos | delta_en_mse_improve | delta_en_gap_improve | delta_zh_cos | delta_zh_mse_improve | delta_zh_gap_improve |
|---|---:|---:|---:|---:|---:|---:|
| projection-only | -0.0767 | -0.1169 | -32.0000 | 0.0418 | 0.0392 | -14.7407 |
| mBERT+projection | -0.0285 | -0.0637 | -7.1481 | 0.0629 | 0.1108 | -5.8519 |

### 简要结论

1. 中文指标（`delta_zh_cos`、`delta_zh_mse_improve`）在两种方案中都为正，且 `mBERT+projection` 的中文 MSE 提升更明显。
2. 英文指标在两种方案中仍落后于 CLIP，但 `mBERT+projection` 的负向幅度小于 projection-only。
3. 帧长对齐（frame gap）在 EN 和 ZH 上仍普遍弱于 CLIP。
4. 当前有效 GT 对齐样本为 54/100，建议后续先过滤无 GT 样本再复核趋势。

## 3. demo_outputs 下的全部 GIF 动画

以下为当前 `demo_outputs/` 中的全部 GIF 动画：

| 动画 A | 动画 B |
|---|---|
| `projection-only-EN.gif`<br>![20260419_130019_proj_EN](demo_outputs/20260419_130019_proj_EN.gif) | `projection-only-CH.gif`<br>![20260419_131208_proj_CH](demo_outputs/20260419_131208_proj_CH.gif) |
| `basic-CH.gif`<br>![20260419_131355_CLIP_CH](demo_outputs/20260419_131355_CLIP_CH.gif) | `basic-EN.gif`<br>![20260419_132140_CLIP_EN](demo_outputs/20260419_132140_CLIP_EN.gif) |
| `mBERT-EN.gif`<br>![20260419_150209_mBERT](demo_outputs/20260419_150209_mBERT.gif) | `mBERT-CH.gif`<br>![20260419_150357](demo_outputs/20260419_150357.gif) |


## 4. scripts 下新增代码文件作用（每个一句话）

| 文件 | 一句话作用 |
|---|---|
| `scripts/setup_gpu_env.sh` | 创建 GPU 运行环境并安装/下载依赖与资源。 |
| `scripts/train_projection.py` | 在冻结 mBERT 的前提下只训练 mBERT->CLIP 投影层。 |
| `scripts/run_train_projection.sh` | 以默认参数启动 HumanML3D 的 projection-only 训练。 |
| `scripts/train_mbert_last2_projection.py` | 联合训练 mBERT 最后两层与投影层以对齐 CLIP 文本特征。 |
| `scripts/run_train_mbert_last2_projection.sh` | 启动最后两层联合训练并可从 projection-only 模型热启动。 |
| `scripts/text2motion_prompt.py` | 使用 CLIP baseline 文本条件路径进行单句动作生成。 |
| `scripts/text2motion_prompt_mbert.py` | 使用 mBERT 进行单句动作生成并兼容加载 projection-only/联合 checkpoint。 |
| `scripts/run_text_prompt.sh` | 提供单句动作生成的简易启动入口。 |
| `scripts/run_text_prompt_mbert.sh` | 启动 mBERT 单句推理并自动解析最佳可用 checkpoint。 |
| `scripts/sun_text_prompt.sh` | 作为兼容封装，把命令转发到 `run_text_prompt_mbert.sh`。 |
| `scripts/eval_bilingual.py` | 在 HumanML3D 上执行中英双语评测并输出 mBERT 与 CLIP、GT 的对照指标。 |
| `scripts/run_eval_bilingual.sh` | 提供双语评测的一键 GPU 启动命令。 |
| `scripts/run_official_t2m_eval.sh` | 按官方 T2M 评测设置运行基线一致性检查。 |

## 5. 可直接复制的 Bash 命令

### 运行 `eval_bilingual`

```bash
cd /scratch/xy68/NLP/T2M-GPT && bash scripts/run_eval_bilingual.sh HML3D_TEST100_EN_ZH_LAST2_$(date +%Y%m%d_%H%M%S)
```

### 运行单句并得到动作图片（GIF）

```bash
cd /scratch/xy68/NLP/T2M-GPT && bash scripts/run_text_prompt_mbert.sh "a person walks forward and waves"
```

生成的 GIF 与数组文件会输出到 `demo_outputs/`。
