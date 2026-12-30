# CMAT: Compressed Memory Attention Transformer

A small chunked transformer built in PyTorch. Each layer:

1. uses local causal attention inside the current chunk
2. reads compressed memory of earlier chunks
3. combines the two with a gate
4. compresses its output for later chunks

## Run

Needs `torch`, `tiktoken` and `pandas`.

```
python -m unittest discover tests
python run_experiments.py --recall
python run_experiments.py --data_path DATA/wikitext103_train.txt --max_chars 2000000
```

## Recall results (unseen examples, 3 seeds)

| Model | Accuracy |
|---|---|
| CMAT, CMAT without gate, both GPT baselines | 100% |
| CMAT with memory off | under 1% |
| Local only | about 1% |

## WikiText-103 subset (mean of 3 seeds, lower is better)

| Model | Layer params | Perplexity |
|---|---|---|
| GPT, 7 layers | 1.39M | 877.0 |
| CMAT | 1.32M | 895.3 |
| Local only | 0.79M | 897.3 |
| No gate | 1.19M | 901.3 |
| GPT, 4 layers | 0.79M | 915.3 |

## Limitations

- CMAT's memory gave no clear gain on text prediction, and the 7-layer GPT did best.
- Models are undertrained, and the context is only 256 tokens.
- The recall task is synthetic, with the answer at a fixed position.
- Related ideas: Transformer-XL and Compressive Transformer.

## Team and rights

See `AUTHORS.md` and `LICENSE`.