"""Encode a local allenai/tulu-3-sft-mixture Parquet shard for Qwen4 SFT."""

import argparse
import hashlib
from importlib import import_module
from pathlib import Path

import numpy as np


def main():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=2048)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    encoder = import_module(type(tokenizer).__module__).Qwen4ChatEncoder(tokenizer)
    count = skipped = 0
    digest = hashlib.sha256()
    temporary = args.output.with_suffix(".partial")
    with temporary.open("xb") as stream:
        for batch in pq.ParquetFile(args.shard).iter_batches(batch_size=512, columns=["messages"]):
            for messages in batch.column(0).to_pylist():
                ids, labels = encoder.render_tokens_and_labels(
                    messages, tools=[], reasoning_effort="off", add_generation_prompt=False,
                )
                if len(ids) - 1 > args.max_length or not any(x >= 0 for x in labels[1:]):
                    skipped += 1
                    continue
                # The negative input ID is a record separator, never passed to the model.
                pairs = np.empty((len(ids), 2), dtype="<i4")
                pairs[0] = (-1, len(ids) - 1)
                pairs[1:, 0], pairs[1:, 1] = ids[:-1], labels[1:]
                stream.write(pairs)
                digest.update(pairs)
                count += 1
            print(count, skipped, flush=True)
    if not count:
        raise ValueError("No supervised conversations fit the sequence budget")
    temporary.replace(args.output)
    print("sha256", digest.hexdigest())


if __name__ == "__main__":
    main()
