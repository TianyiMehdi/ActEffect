# Prepare Qwen3-VL action tokens

Skip this conversion if you already have the action-token checkpoint from the [installation instructions](../../../../../../README.md#installation). The script extends the vocabulary with [2,048 action tokens](fast_tokens.txt) and saves the model, tokenizer and processor together. ActEffect repeats the first token once per action step.

Run from the repository root in the training environment.

```bash
export BASE_VLM="$PWD/playground/Pretrained_models/Qwen3-VL-4B-Instruct-Action"
tools_dir=starVLA/model/modules/vlm/tools/add_qwen_special_tokens
python "$tools_dir/add_special_tokens_to_qwen.py" \
  --model-id Qwen/Qwen3-VL-4B-Instruct \
  --tokens-file "$tools_dir/fast_tokens.txt" \
  --save-dir "$BASE_VLM" --init-strategy normal --device cuda
```

Use a new output directory. Check `added_custom_token_id_map.json` for the token IDs. When evaluating a trained policy, use the same tokenizer and token order used during training.
