"""Select the Selective Span Propagation (SSP) layers of a model.

SSP gives every token the maximum score of its lexical span, but only at a few layers ``L_span``. These are the layers
where a word needs *all* of its subtokens in the cache. We find them with a synthetic probe:

* The context is a list of records such as ``EMBER value ALPHA has code "embervex314"``. One aggregate question asks
  for four EMBER codes at once and four questions ask for one code each. The probe is fixed and identical for every
  model; it is stored in ``data/span_probe.json`` (paper Fig. 10) and can be replaced with ``--probe``.
* In every layer we remove most subtokens of the four target codes from the cache (``needle_drop_fraction``, the
  first subtoken is always kept). In the *intact* layers we keep the codes and instead remove the same number of
  tokens from unrelated records, so every layer drops the same number of entries.
* A question is answered when the model, teacher-forced on its answer, predicts every removed subtoken correctly
  (greedy). The score ``A`` of a set of intact layers is the number of questions answered. A question that the model
  misses even with every layer intact (e.g. the aggregate question for Llama-3.2-1B-Instruct) lowers ``A`` equally
  for every set, so it does not change the selection.

The search runs in two stages, both lexicographic maxima as in the paper (App. J.4):

1. **Range.** Every contiguous range ``[start, end)`` of layers is tried as the intact set:
   ``argmax (A, -(end - start))`` (ties: the higher worst-question log-probability).
2. **Subsets.** All ``2^n`` subsets of the ``n`` layers in that range are tried: ``argmax (A, -|S|)`` (ties: the
   higher worst-, then mean-question log-probability). This subset is the SSP layer set.

    fas-kv-select-span-layers --model Qwen/Qwen3-1.7B --output span_search/Qwen3-1.7B
    fas-kv-select-span-layers --model Qwen/Qwen3-1.7B --directions checkpoints/Qwen3-1.7B.safetensors

With ``--directions`` the selected layers are written into that calibration file, so ``FASKVPress`` uses them with
``span_propagation=True``. The layers can also be passed to ``fas-kv-calibrate --span-layers``.
"""

from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from kvpress import KVPressTextGenerationPipeline
from kvpress.presses.base_press import BasePress
from transformers import DynamicCache

# --------------------------------------------------------------------------- probe
DEFAULT_PROBE = Path(__file__).with_name("data") / "span_probe.json"  # the probe of the paper (Fig. 10)


def load_probe_spec(path: str | Path = DEFAULT_PROBE) -> dict:
    """Read a probe: ``context``, ``questions`` (``question``/``answer`` pairs), ``neutral_records`` and optionally
    ``targets`` (the codes whose subtokens are removed; default: the answers)."""
    spec = json.loads(Path(path).read_text())
    for key in ("context", "questions", "neutral_records"):
        if key not in spec:
            raise ValueError(f"{path}: missing {key!r}")
    return spec


@dataclass
class Probe:
    context_ids: torch.Tensor                 # (1, T)
    needle_drop: tuple[int, ...]             # removed in the layers that are not intact
    neutral_drop: tuple[int, ...]            # removed in the intact layers (same count)
    questions: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]  # question ids, answer ids, scored positions


def locate_span(tokenizer, ids: torch.Tensor, text: str) -> tuple[int, ...]:
    """Shortest token span of ``ids`` (shape (1, n)) whose decoding contains ``text``."""
    ids = ids[0].tolist()
    matches = []
    for start in range(len(ids)):
        for end in range(start + 1, min(len(ids), start + 16) + 1):
            if text in tokenizer.decode(ids[start:end], skip_special_tokens=False):
                matches.append(tuple(range(start, end)))
                break
    if not matches:
        raise RuntimeError(f"could not locate {text!r} in the tokenized probe")
    return min(matches, key=len)


def build_probe(
    pipe: KVPressTextGenerationPipeline,
    needle_drop_fraction: float = 0.8,
    max_context_tokens: int = 320,
    spec: dict | None = None,
) -> Probe:
    """Tokenize the probe (default: ``data/span_probe.json``) in kvpress' prompt format and choose the removed positions."""
    if not 0.0 < needle_drop_fraction < 1.0:
        raise ValueError("needle_drop_fraction must be strictly between 0 and 1")
    tokenizer, device = pipe.tokenizer, pipe.model.device
    spec = spec or load_probe_spec()
    context = spec["context"]
    questions = [(q["question"], q["answer"]) for q in spec["questions"]]
    # The codes whose subtokens are removed; by default the answers.  A question may ask for several codes at once
    # (the aggregate question of the paper), then its answer contains several targets.
    targets = spec.get("targets") or [answer for _, answer in questions]

    def preprocess(question: str) -> dict:
        return pipe.preprocess(context, questions=[question], answer_prefix="", max_context_length=max_context_tokens,
                               enable_thinking=False)

    context_ids = preprocess(questions[0][0])["context_ids"].to(device)

    # Remove a fraction of each code's subtokens, spread evenly, never the first one.
    needle_drop = []
    for code in targets:
        span = locate_span(tokenizer, context_ids, code)
        candidates = span[1:]
        n_drop = min(len(candidates), max(1, math.ceil(len(span) * needle_drop_fraction)))
        if n_drop == 1:
            needle_drop.append(candidates[len(candidates) // 2])
        else:
            needle_drop.extend(candidates[round(i * (len(candidates) - 1) / (n_drop - 1))] for i in range(n_drop))
    neutral = list(dict.fromkeys(p for record in spec["neutral_records"] for p in locate_span(tokenizer, context_ids, record)))
    if len(neutral) < len(needle_drop):
        raise RuntimeError(f"the neutral records have {len(neutral)} tokens, {len(needle_drop)} are needed")

    scored = []
    for question, answer in questions:
        question_ids = preprocess(question)["questions_ids"][0].to(device)
        answer_ids = tokenizer.encode(answer, add_special_tokens=False, return_tensors="pt").to(device)
        # The first subtoken of each code is never removed (and has a model-specific prior): score the rest of every
        # code the answer contains.
        positions = sorted({p for code in targets if code in answer for p in locate_span(tokenizer, answer_ids, code)[1:]})
        positions = torch.tensor(positions, device=device, dtype=torch.long)
        if positions.numel() == 0:
            raise RuntimeError(f"the answer {answer!r} has no target subtokens to score")
        scored.append((question_ids, answer_ids, positions))
    return Probe(context_ids, tuple(needle_drop), tuple(neutral[: len(needle_drop)]), scored)


# --------------------------------------------------------------------------- evaluation
@dataclass
class MatchedDropPress(BasePress):
    """Remove the needle positions, except in ``intact_layers`` where the neutral positions are removed instead."""

    needle_drop: tuple[int, ...] = ()
    neutral_drop: tuple[int, ...] = ()
    intact_layers: frozenset[int] = frozenset()

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        n = keys.shape[2]
        drop = set(self.neutral_drop if module.layer_idx in self.intact_layers else self.needle_drop)
        keep = torch.tensor([i for i in range(n) if i not in drop], device=keys.device, dtype=torch.long)
        index = keep.view(1, 1, -1, 1).expand(keys.shape[0], keys.shape[1], -1, keys.shape[3])
        return keys.gather(2, index).contiguous(), values.gather(2, index).contiguous()


@torch.inference_mode()
def evaluate(model, probe: Probe, intact_layers) -> dict:
    """Teacher-forced accuracy on the removed code subtokens with the given intact layers."""
    press = MatchedDropPress(probe.needle_drop, probe.neutral_drop, frozenset(intact_layers))
    cache0 = DynamicCache()
    with press(model):
        model.model(input_ids=probe.context_ids, past_key_values=cache0)
    T = probe.context_ids.shape[1]
    results = []
    for question_ids, answer_ids, positions in probe.questions:
        ids = torch.cat([question_ids, answer_ids], dim=1)
        position_ids = torch.arange(T, T + ids.shape[1], device=ids.device)[None]
        logits = model(input_ids=ids, past_key_values=copy.deepcopy(cache0), position_ids=position_ids,
                       use_cache=False).logits
        q, a = question_ids.shape[1], answer_ids.shape[1]
        logits = logits[:, q - 1: q + a - 1].float()
        logp = logits.log_softmax(-1).gather(-1, answer_ids[..., None])[..., 0][:, positions]
        correct = logits.argmax(-1)[:, positions] == answer_ids[:, positions]
        results.append((bool(correct.all()), int(correct.sum()), int(positions.numel()), float(logp.mean())))
    return {
        "layers": sorted(int(i) for i in intact_layers),
        "n_layers": len(intact_layers),
        "recovers": all(r[0] for r in results),
        "exact_questions": sum(r[0] for r in results),
        "correct_tokens": sum(r[1] for r in results),
        "scored_tokens": sum(r[2] for r in results),
        "worst_log_prob": min(r[3] for r in results),
        "mean_log_prob": sum(r[3] for r in results) / len(results),
    }


def search_range(model, probe: Probe, n_layers: int, log=print) -> tuple[dict | None, list[dict]]:
    """Stage 1: argmax over contiguous intact ranges of (A, -length) lexicographically, A = questions answered."""
    rows, total = [], n_layers * (n_layers + 1) // 2
    for width in range(1, n_layers + 1):
        for start in range(n_layers - width + 1):
            row = evaluate(model, probe, range(start, start + width))
            rows.append({"start": start, "end": start + width, **row})
            if len(rows) % 25 == 0 or len(rows) == total:
                log(f"range search: {len(rows)}/{total}")
    best = max(rows, key=lambda r: (r["exact_questions"], -r["n_layers"], r["worst_log_prob"])) if rows else None
    return best, rows


def search_subsets(model, probe: Probe, candidates: list[int], log=print) -> tuple[dict | None, list[dict]]:
    """Stage 2: argmax over subsets of ``candidates`` of (A, -|S|) lexicographically (ties: the higher worst, then
    mean, question log-probability)."""
    subsets = [s for k in range(len(candidates) + 1) for s in itertools.combinations(candidates, k)]
    rows = []
    for i, subset in enumerate(subsets, 1):
        rows.append(evaluate(model, probe, subset))
        if i % 25 == 0 or i == len(subsets):
            log(f"subset search: {i}/{len(subsets)}")
    rows.sort(key=lambda r: (-r["exact_questions"], r["n_layers"], -r["worst_log_prob"], -r["mean_log_prob"]))
    return (rows[0] if rows else None), rows


def select_span_layers(model, tokenizer, needle_drop_fraction: float = 0.8, max_context_tokens: int = 320,
                       max_candidates: int = 16, log=print, probe_spec: dict | None = None) -> dict:
    """Run both stages and return a summary; ``summary["span_layers"]`` is the selected layer set."""
    pipe = KVPressTextGenerationPipeline(model=model, tokenizer=tokenizer)
    spec = probe_spec or load_probe_spec()
    n_layers = int(model.config.get_text_config().num_hidden_layers)
    probe = build_probe(pipe, needle_drop_fraction, max_context_tokens, spec)
    controls = {"none_intact": evaluate(model, probe, ()), "all_intact": evaluate(model, probe, range(n_layers))}
    log(f"controls: none intact {controls['none_intact']['exact_questions']}/{len(probe.questions)} questions, "
        f"all intact {controls['all_intact']['exact_questions']}/{len(probe.questions)} questions")
    if controls["all_intact"]["exact_questions"] == 0:
        raise RuntimeError("the model answers none of the probe questions even with every layer intact")
    best_range, range_rows = search_range(model, probe, n_layers, log)
    if best_range is None:
        raise RuntimeError("the model has no layers")
    candidates = list(range(best_range["start"], best_range["end"]))
    log(f"stage 1 range: layers {best_range['start']}..{best_range['end'] - 1} "
        f"({best_range['exact_questions']}/{len(probe.questions)} questions)")
    if len(candidates) > max_candidates:
        raise RuntimeError(f"the range has {len(candidates)} layers (2^{len(candidates)} subsets); "
                           f"raise max_candidates to search it anyway")
    best_subset, subset_rows = search_subsets(model, probe, candidates, log)
    if best_subset is None:  # cannot happen: the range has at least one subset
        raise RuntimeError("no subset of the range was evaluated")
    return {
        "span_layers": best_subset["layers"],
        "n_model_layers": n_layers,
        "questions": [q["question"] for q in spec["questions"]],
        "needle_drop_fraction": needle_drop_fraction,
        "context_tokens": int(probe.context_ids.shape[1]),
        "removed_per_layer": len(probe.needle_drop),
        "controls": controls,
        "range": best_range,
        "subset": best_subset,
        "range_rows": range_rows,
        "subset_rows": subset_rows,
    }


# --------------------------------------------------------------------------- CLI
def _write_csv(rows: list[dict], path: Path) -> None:
    rows = [{k: (",".join(map(str, v)) if isinstance(v, list) else v) for k, v in r.items()} for r in rows]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", default=None, help="Directory for summary.json and the per-range/subset CSVs")
    parser.add_argument("--directions", default=None, help="Calibration file to store the selected layers in")
    parser.add_argument("--probe", default=str(DEFAULT_PROBE), help="Probe JSON (default: the paper's probe, Fig. 10)")
    parser.add_argument("--needle-drop-fraction", type=float, default=0.8)
    parser.add_argument("--max-context-tokens", type=int, default=320)
    parser.add_argument("--max-candidates", type=int, default=16, help="Largest range searched exhaustively")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).to(args.device).eval()
    summary = select_span_layers(model, tokenizer, args.needle_drop_fraction, args.max_context_tokens,
                                 args.max_candidates, log=lambda m: print(m, flush=True),
                                 probe_spec=load_probe_spec(args.probe))
    layers = summary["span_layers"]

    if args.output:
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        _write_csv(summary.pop("range_rows"), out / "ranges.csv")
        _write_csv(summary.pop("subset_rows"), out / "subsets.csv")
        (out / "summary.json").write_text(json.dumps({"model": args.model, **summary}, indent=2), encoding="utf-8")
    if args.directions:
        from fas_kv.directions import FASKVDirections

        FASKVDirections.load(args.directions).with_span_layers(layers).save(args.directions)
        print(f"stored span layers in {args.directions}")
    print(f"SSP layers: {','.join(map(str, layers))}")


if __name__ == "__main__":
    main()
