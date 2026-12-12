# Results summary

NIAH: RULER needle-in-a-haystack (3 tasks x 4K/8K/16K tokens), exact-match accuracy, KV cache averaged over prompts.
VNBench: the 3 retrieval tasks at 64 frames, accuracy on try 0, KV cache averaged over questions.
Text gates were trained on passkey retrieval in text, video gates on the VNBench train split.

## LLaVA-OneVision-7B (4-bit)

| Setting | Retrieval heads | NIAH acc | NIAH KV (MiB) | VNBench retrieval acc | VNBench KV (MiB) |
|---|---|---|---|---|---|
| full attention | 100% | 0.867 | 523 | 0.880 | 700 |
| text gates | 75% | 0.900 | 397 | 0.873 | 529 |
| text gates | 50% | 0.867 | 270 | 0.833 | 359 |
| text gates | 25% | 0.556 | 144 | 0.700 | 188 |
| video gates | 75% | 0.944 | 397 | 0.873 | 529 |
| video gates | 50% | 0.844 | 270 | 0.860 | 359 |
| video gates | 25% | 0.311 | 144 | 0.767 | 188 |

## LLaVA-OneVision-0.5B

| Setting | Retrieval heads | NIAH acc | NIAH KV (MiB) | VNBench retrieval acc | VNBench KV (MiB) |
|---|---|---|---|---|---|
| full attention | 100% | 0.444 | 112 | 0.767 | 150 |
| text gates | 75% | 0.452 | 85 | 0.773 | 113 |
| text gates | 50% | 0.404 | 58 | 0.753 | 77 |
| text gates | 25% | 0.385 | 31 | 0.700 | 40 |
| video gates | 75% | 0.422 | 85 | 0.773 | 113 |
| video gates | 50% | 0.426 | 58 | 0.773 | 77 |
| video gates | 25% | 0.048 | 31 | 0.480 | 40 |
