# skating-deep-cnn-lstm-bayes

独立的滑冰动作识别深度模型项目，

## 模型结构

动作分类模型：

```text
JSONL 9-node IMU
  -> fixed sequence tensor [T, C]
  -> 1D-CNN
  -> BiLSTM
  -> optional additive self-attention
  -> FC classifier
```

默认输入：

```text
T = 180
C = 9 nodes * 6 IMU channels = 54
```

可选增强输入：

```text
acc_mag
gyro_mag
C = 9 nodes * 8 channels = 72
```

质量评分模型：

```text
deep embedding
  + action probabilities
  + predicted action one-hot
  + duration_seconds
  + missing_node_ratio
  -> GaussianNB
  -> quality class probabilities
  -> weighted continuous quality_score
```

质量等级：

```text
0 Fail      -> 29.5
1 Mid       -> 67.0
2 Good      -> 82.0
3 Excellent -> 95.0
```

连续分：

```text
quality_score = sum(class_probability * representative_score)
```

## 安装

```bash
pip install -r requirements.txt
```

## RAG 教练反馈

项目内置最小可用的本地 RAG 知识库：

```text
knowledge_base/
  weight_shift.md
  balance.md
  edge_control.md
  common_errors.md
```

每个 Markdown 文件按动作要点、常见错误、纠正建议和训练方法组织。`src/build_rag_index.py` 会加载 `knowledge_base/*.md`，按标题和段落切分知识片段，添加 `source`、`section`、`action` metadata，并持久化到 Chroma 向量库。`src/rag_feedback.py` 默认优先使用 Chroma 语义检索；Chroma 初始化失败、索引不存在或检索异常时自动回退到 scikit-learn TF-IDF。

构建或重建索引：

```bash
python -m src.build_rag_index
```

工作流程：

```text
action_label + quality_score + quality_level + confidence
  -> 构造检索查询
  -> Chroma 向量检索召回 top-k 知识片段
  -> Chroma 不可用时自动使用 TF-IDF 召回
  -> 构造包含角色设定、输出格式约束和 few-shot 示例的 Prompt
  -> 配置 LLM 时生成 RAG 增强反馈
  -> 未配置 LLM 或调用失败时回退现有规则反馈
```

环境变量：

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `DEEP_RAG_KNOWLEDGE_DIR` | `knowledge_base` | Markdown 知识库目录 |
| `DEEP_RAG_RETRIEVER` | `chroma` | 检索器：`chroma` 或 `tfidf` |
| `DEEP_RAG_VECTOR_DIR` | `vector_store/chroma` | Chroma 持久化索引目录 |
| `DEEP_RAG_COLLECTION` | `skating_coach` | Chroma collection 名称 |
| `DEEP_RAG_EMBEDDING_PROVIDER` | `local` | Embedding 提供方，当前使用本地 sentence-transformers |
| `DEEP_RAG_EMBEDDING_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 本地多语言 embedding 模型 |
| `DEEP_RAG_TOP_K` | `3` | 检索返回片段数量 |
| `DEEP_RAG_LLM_ENABLED` | `false` | 是否启用 LLM + RAG |
| `DEEP_RAG_LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI 兼容接口地址 |
| `DEEP_RAG_LLM_API_KEY` | 空 | API Key；为空时自动回退规则反馈 |
| `DEEP_RAG_LLM_MODEL` | `gpt-4o-mini` | 模型名 |
| `DEEP_RAG_LLM_TIMEOUT_SECONDS` | `20` | 请求超时秒数 |

`/predict-json` 和 `/feedback` 保持原字段兼容，并新增：

```json
{
  "rag_used": false,
  "retrieved_knowledge": [
    {
      "source": "weight_shift.md",
      "section": "训练方法",
      "text": "单脚支撑停留：每次转移后抬起另一脚 1 秒...",
      "score": 0.3951,
      "retriever": "chroma"
    }
  ]
}
```

## 训练动作模型

在本目录下执行：

```bash
python -m src.train_action ^
  --jsonl ..\skating-rf-baseline\data\prepared_combined_segments_v2_4class.jsonl ^
  --output-dir experiments\deep_action_2026-04-19 ^
  --sequence-length 180 ^
  --batch-size 32 ^
  --max-epochs 100
```

如果要启用 `acc_mag` 和 `gyro_mag`：

```bash
python -m src.train_action ^
  --jsonl ..\skating-rf-baseline\data\prepared_combined_segments_v2_4class.jsonl ^
  --output-dir experiments\deep_action_derived_2026-04-19 ^
  --use-derived-channels
```

输出产物：

```text
action_model.pt
label_metadata.json
deep_feature_config.json
normalization.json
dataset_summary.json
training_summary.json
evaluation_summary.json
prediction_policy.json
```

## 训练贝叶斯质量模型

先训练动作模型，再训练质量模型：

```bash
python -m src.train_bayes_quality ^
  --raw ..\skating-rf-baseline\data\prepared_combined_segments_v2_4class.jsonl ^
  --quality-dataset ..\skating-rf-baseline\data\quality_dataset_prepared_combined_v2_4class.csv ^
  --action-model experiments\deep_action_2026-04-19\action_model.pt ^
  --output-dir experiments\deep_quality_2026-04-19
```

默认只用“动作模型分类正确”的样本训练质量分类器。如果过滤后样本不足，会自动退回全部已转换样本，并在 `training_summary.json` 中记录。

输出产物：

```text
bayes_quality_global.pkl
bayes_quality_by_action/
quality_feature_config.json
dataset_summary.json
training_summary.json
evaluation_summary.json
prediction_policy.json
```

## 推理

只做动作分类：

```bash
python -m src.predict ^
  --jsonl ..\skating-rf-baseline\data\prepared_combined_segments_v2_4class.jsonl ^
  --action-model experiments\deep_action_2026-04-19\action_model.pt ^
  --output experiments\predictions_action_only.json
```

动作分类 + 贝叶斯质量评分：

```bash
python -m src.predict ^
  --jsonl ..\skating-rf-baseline\data\prepared_combined_segments_v2_4class.jsonl ^
  --action-model experiments\deep_action_2026-04-19\action_model.pt ^
  --quality-model experiments\deep_quality_2026-04-19\bayes_quality_global.pkl ^
  --quality-by-action-dir experiments\deep_quality_2026-04-19\bayes_quality_by_action ^
  --output experiments\predictions_with_quality.json
```

质量评分只在动作分类满足以下条件时执行：

```text
action_confidence >= 0.65
top1_probability - top2_probability >= 0.15
```

否则：

```json
{
  "quality_score": null,
  "quality_prediction": null,
  "quality_skip_reason": "low_action_confidence"
}
```


当前数据只有约 222 条时，深度模型可能不稳定。数据增长到 2000 条以上后，应重点看 `macro_f1` 和每个动作/质量档位的召回率，而不是只看 accuracy。

## Reference similarity scoring

Build a standard-action reference library first:

```bash
python -m src.build_reference_library ^
  --jsonl data\standard_actions.jsonl ^
  --action-model experiments\deep_action_2026-04-19\action_model.pt ^
  --output-dir experiments\reference_library_2026-04-20
```

Run inference with reference similarity as the primary score and GaussianNB as an auxiliary prediction:

```bash
python -m src.predict ^
  --jsonl ..\skating-rf-baseline\data\prepared_combined_segments_v2_4class.jsonl ^
  --action-model experiments\deep_action_2026-04-19\action_model.pt ^
  --reference-library experiments\reference_library_2026-04-20 ^
  --quality-model experiments\deep_quality_2026-04-19\bayes_quality_global.pkl ^
  --quality-by-action-dir experiments\deep_quality_2026-04-19\bayes_quality_by_action ^
  --output experiments\predictions_similarity_with_bayes_aux.json
```

In this mode, `quality_score` and `quality_level` come from `reference_similarity_score` when the reference lookup succeeds. The existing `quality_prediction` field remains the GaussianNB quality prediction and can be used as an auxiliary reference.
