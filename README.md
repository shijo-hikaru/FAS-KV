# FAS-KV

**A Shared Future-Attention Direction in Key Space for KV Cache Eviction**<br>
[arXiv:2611.40486](https://arxiv.org/abs/2611.40486)

🎉 Accepted to the **EACL 2027 Main Conference**.

## 🔍 Overview

The cumulative future attention that a cached key will receive is well approximated by a single linear direction in
key space. After correcting for the rotation that RoPE introduces at the eviction boundary, this direction is largely
shared across inputs within each model, layer and KV head. FAS-KV learns it once offline and scores every cached token
with one key projection, without future queries or attention matrices, so it stays compatible with FlashAttention.

<p align="center">
  <img src="assets/fig3.png" width="90%" alt="Boundary canonicalization reveals a shared future-attention direction">
</p>

*Directions fitted on different inputs transfer poorly as they are (a), but agree once mapped to the boundary-relative
frame (b); a single input-independent direction explains 86% of their variance (c). Llama-3.2-1B-Instruct.*

At an eviction boundary $T$, each cached token is scored as

$$
s_i = \gamma\, (k^{\text{post}}_i)^\top R(T)\, w^{\text{FAS,can}} + \log(\lVert v_i\rVert_2 + \epsilon),
$$

where $w^{\text{FAS,can}}$ is the calibrated canonical direction of the layer and KV head and $R(T)$ is the RoPE rotation
to the boundary. The first four tokens are always kept and the rest of the budget is filled by Top-K on $s_i$.

<p align="center">
  <img src="assets/fig1.png" width="55%" alt="Accuracy-efficiency trade-off on Qwen3-8B">
</p>

*Qwen3-8B, 70% of the context evicted: mean LongBench score against the eviction overhead (24K-token context, NVIDIA
H200, batch size 1). FAS-KV stays at full-cache accuracy with low scoring overhead.*

The method is implemented as a [kvpress](https://github.com/NVIDIA/kvpress) press. It **imports** kvpress (pinned to
v0.5.3) and does not modify or vendor it.

## 🛠️ Installation

```bash
pip install -e .            # or: uv pip install -e .
pip install -e ".[eval]"    # + dependencies of the kvpress benchmark scorers
```

## 🚀 Quick Start

FAS-KV needs a calibration file per model (see [Calibration](#calibration)); create it once before the first run:

```bash
fas-kv-calibrate --model Qwen/Qwen3-1.7B --output checkpoints/Qwen3-1.7B.safetensors
fas-kv-select-span-layers --model Qwen/Qwen3-1.7B --directions checkpoints/Qwen3-1.7B.safetensors  # SSP layers (optional)
```

```python
from transformers import pipeline
from fas_kv import FASKVPress

pipe = pipeline("kv-press-text-generation", model="Qwen/Qwen3-1.7B", device_map="auto", dtype="auto")
press = FASKVPress.from_pretrained("checkpoints/Qwen3-1.7B.safetensors", compression_ratio=0.7,
                                   span_propagation=True)  # FAS-KV + SSP; omit for FAS-KV

context = "A long document ..."  # compressed once, before the question is appended
question = "What is ...?"
answer = pipe(context, question=question, press=press)["answer"]
```

| Option | Default | Meaning |
|---|---|---|
| `compression_ratio` | `0.0` | Fraction of prefilled KV entries to remove; `K = floor((1-r) T)` entries are kept |
| `gamma` | `0.1` | Weight of the shared-direction term |
| `n_sink` | `4` | Initial tokens that are always kept |
| `span_propagation` | `False` | Selective Span Propagation (SSP) at the layers stored in the calibration file |

SSP needs the tokenizer. If you don't pass `tokenizer=`, the press loads it from `model.name_or_path`. Token ids are
captured automatically during prefill, so the standard kvpress pipeline works unchanged.

Calibration files are not distributed with this repository; `checkpoints/` is ignored by git.

<a id="calibration"></a>

## ⚙️ Calibration

Calibration is done once per model checkpoint and takes two steps.

### Step 1: Estimating the Shared Direction

It uses 64 documents from each of English Wikipedia, C4 and CNN/DailyMail,
with up to 4,096 context tokens and 128 pseudo-future tokens per document:

```bash
fas-kv-calibrate --model Qwen/Qwen3-1.7B --output checkpoints/Qwen3-1.7B.safetensors
```

The output is a small `safetensors` file holding the unit directions `mu` (layers × KV heads × head_dim), the fitted
scales `beta`, and the SSP layer set. `FASKVPress.from_pretrained` also accepts a Hugging Face Hub repository id.

### Step 2: Selecting SSP Layers (Optional)

SSP is applied only at the layers where a word needs all of its subtokens in the cache. These layers are found once
per model with a small synthetic probe, and stored in the calibration file:

```bash
fas-kv-select-span-layers --model Qwen/Qwen3-1.7B --directions checkpoints/Qwen3-1.7B.safetensors \
    --output span_search/Qwen3-1.7B
```

<details>
<summary>How the search works</summary>

1. **Probe.** The context lists 20 records like `EMBER value ALPHA has code "embervex314"`. One aggregate question
   asks for four EMBER codes at once and four questions ask for one code each (paper Fig. 10). In every layer, 80% of
   the subtokens of these codes are removed from the cache (never the first subtoken). In the *intact* layers the
   codes are kept and the same number of tokens is removed from unrelated records instead, so every layer loses the
   same number of entries. A question is answered when the model, teacher-forced on its answer, predicts every
   removed subtoken; the score of a set of intact layers is the number of questions answered.
2. **Range search.** Every contiguous range of layers is tried as the intact set; the highest-scoring range with the
   fewest layers is kept.
3. **Subset search.** All subsets of the layers in that range are tried; the highest-scoring subset with the fewest
   layers becomes the SSP layer set.

</details>

The layers can also be given directly with `fas-kv-calibrate --span-layers 11,16,19,21`. `--output` saves the score
of every range and subset. With the default settings the search selects layers 11, 16, 19, 21 for Qwen3-1.7B and
5, 6, 8, 10, 13, 14 for Llama-3.2-1B-Instruct.

## 📊 Evaluation

The paper's numbers come from kvpress' own evaluation code. That code lives in the kvpress repository, not in the pip
package. We check it out at the paper's commit and register FAS-KV in it at runtime. The kvpress code itself is not
changed.

```bash
./eval/setup_kvpress_eval.sh        # clones kvpress@fa7a0dc into third_party/

# LongBench (one task per run), FAS-KV + SSP
python eval/run_eval.py --directions checkpoints/Qwen3-1.7B.safetensors --ssp \
    -- --config_file eval/configs/longbench.yaml --model Qwen/Qwen3-1.7B --data_dir narrativeqa --compression_ratio 0.7
# RULER 4K, FAS-KV
python eval/run_eval.py --directions checkpoints/Qwen3-1.7B.safetensors \
    -- --config_file eval/configs/ruler.yaml --model Qwen/Qwen3-1.7B --data_dir 4096 --compression_ratio 0.7
# Needle-in-a-Haystack
python eval/run_eval.py --directions checkpoints/Qwen3-1.7B.safetensors --ssp \
    -- --config_file eval/configs/needle_in_haystack.yaml --model Qwen/Qwen3-1.7B --compression_ratio 0.7

python eval/summarize.py results    # one mean score per benchmark, model, press and ratio
```

`eval/configs/longbench-v2.yaml` runs LongBench-V2 in the same way.

## 🙏 Acknowledgement

FAS-KV is built on [kvpress](https://github.com/NVIDIA/kvpress) by NVIDIA. We use its press interface, text-generation
pipeline and evaluation code for LongBench, RULER and Needle-in-a-Haystack. We thank the kvpress authors for making
them openly available.

## ✒️ Citation

If you use FAS-KV, please cite our paper:

```bibtex
@inproceedings{shijo2027faskv,
  title     = {A Shared Future-Attention Direction in Key Space for KV Cache Eviction},
  author    = {Shijo, Hikaru and Yoshihama, Yutaka},
  booktitle = {Proceedings of the 20th Conference of the European Chapter of the Association for Computational Linguistics},
  year      = {2027},
  url       = {https://arxiv.org/abs/2611.40486}
}
```

## 📜 License

This project is released under the [Apache License 2.0](LICENSE). kvpress, which FAS-KV imports and whose evaluation
code `eval/setup_kvpress_eval.sh` checks out into `third_party/`, is distributed under its own license (also Apache 2.0).
