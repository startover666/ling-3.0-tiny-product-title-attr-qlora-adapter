---
base_model: inclusionAI/Ling-3.0-tiny
library_name: peft
tags:
  - peft
  - lora
  - qlora
  - ling-3.0-tiny
license: mit
---

# Ling-3.0-tiny 中文商品标题属性抽取 QLoRA Adapter

- Cookbook Recipe: [inclusionAI/ling-cookbook](https://github.com/inclusionAI/ling-cookbook) — `guide/finetuning/ling-3.0-tiny/product-title-attr-qlora/`
- 任务：中文电商商品标题 → 严格 Schema JSON 属性抽取（10 个品类）
- 底座模型：`inclusionAI/Ling-3.0-tiny`（4-bit NF4 QLoRA，`r=8, alpha=16, dropout=0.05`，target `q_proj,k_proj,v_proj,o_proj`）

## 文件说明 / Contents

- `adapter_config.json`、`adapter_model.safetensors`：LoRA Adapter 权重（约 8.3 MB，可直接 `git clone` 下载，无需 Git LFS）
- `tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json`、`chat_template.jinja`：Tokenizer 配置
- `train_summary.json`：真实训练摘要（Tesla T4，`fp16`，2000 train / 250 val，3 epochs，375 steps，`train_loss=0.03340`，最终 `eval_loss=0.002596`，耗时约 8.32h）
- `data/`：训练 / 验证 / 测试数据（2000 / 250 / 400，实体级零交集切分）与生成脚本 `build_dataset.py`
- `results/eval_results.json`：真实评测报告（400 条全量 base + LoRA 逐样本预测与指标）

## 真实评测结果 / Evaluation (400 test samples, Kaggle Tesla T4)

| Model | JSON valid | Schema valid | Record exact | Field micro F1 | Field macro F1 |
|---|---:|---:|---:|---:|---:|
| Ling-3.0-tiny base (no adapter) | 100.00% | 82.75% | 4.75% | 0.6570 | 0.6533 |
| Ling-3.0-tiny + QLoRA adapter | 100.00% | 100.00% | 91.25% | 0.9885 | 0.9882 |

## 使用方式 / Usage

在 `ling-cookbook` 对应 Recipe 目录下执行：

```bash
git clone https://github.com/startover666/ling-3.0-tiny-product-title-attr-qlora-adapter.git adapter
python infer.py --adapter adapter
python infer.py --adapter adapter --title "【官方正品】小米 Redmi K80 5G手机 16+512G 白色 长续航 游戏手机"
python eval/evaluate_attr.py --adapter adapter --out results/eval_results.json
```
