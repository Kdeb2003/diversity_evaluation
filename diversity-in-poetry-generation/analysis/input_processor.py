import os
import json
from datasets import Dataset

def convert_to_huggingface_dataset(input_path, output_dir):
    poems = []

    # --------- Handle JSON / JSONL ---------
    if input_path.endswith('.json') or input_path.endswith('.jsonl'):
        with open(input_path, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                try:
                    item = json.loads(line)
                    if "text" in item and isinstance(item["text"], list):
                        poem_text = "\n".join(line.strip() for line in item["text"] if isinstance(line, str))
                        if poem_text:
                            token_count = len(poem_text.split())
                            poems.append({
                                "poem": poem_text,
                                "length": token_count
                            })
                except json.JSONDecodeError:
                    print(f"❌ Skipping bad JSON line {idx}")

    # --------- Handle Plain .txt ---------
    elif input_path.endswith('.txt'):
        with open(input_path, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f if line.strip()]
        
        for i in range(0, len(lines), 4):
            quatrain = lines[i:i+4]
            if len(quatrain) == 4:
                poem_text = "\n".join(quatrain)
                token_count = len(poem_text.split())
                poems.append({
                    "poem": poem_text,
                    "length": token_count
                })

    else:
        raise ValueError("❌ Unsupported file format. Only .json, .jsonl, and .txt are supported.")

    # --------- Save to HuggingFace Dataset ---------
    if poems:
        ds = Dataset.from_list(poems)
        ds.save_to_disk(output_dir)
        print(f"✅ Saved HuggingFace dataset to: {output_dir} — {len(poems)} poems")
    else:
        raise ValueError("❌ No valid poems found. Please check input format.")
