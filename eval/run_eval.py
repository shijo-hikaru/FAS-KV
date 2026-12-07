"""Run kvpress' official evaluation (LongBench / LongBench-V2 / RULER / Needle-in-a-Haystack) with FAS-KV.

kvpress ships its benchmark code in the repository (``evaluation/``), not in the pip package.
``eval/setup_kvpress_eval.sh`` checks it out at the commit used in the paper; this script registers FAS-KV in its
``PRESS_REGISTRY`` at runtime and then hands over to kvpress' unmodified command-line entry point.  Datasets, prompts,
greedy decoding and scorers are therefore exactly those of kvpress.

Example::

    python eval/run_eval.py --directions checkpoints/Qwen3-1.7B.safetensors --ssp \
        -- --config_file eval/configs/longbench.yaml --model Qwen/Qwen3-1.7B \
           --data_dir narrativeqa --compression_ratio 0.7

Arguments before ``--`` configure FAS-KV; everything after ``--`` is passed to kvpress' ``evaluate.py`` (see
``EvaluationConfig`` there).  The press is registered as ``fas_kv`` or ``fas_kv_ssp`` (override with
``--press-name``), and that name is used for kvpress' result directories.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KVPRESS_EVAL_DIR = REPO_ROOT / "third_party" / "kvpress" / "evaluation"


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    own, kvpress_args = (argv[: argv.index("--")], argv[argv.index("--") + 1 :]) if "--" in argv else (argv, [])

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--directions", required=True, help="FAS-KV directions file, directory or HF Hub repo")
    parser.add_argument("--gamma", type=float, default=0.1, help="Weight of the shared-direction term (paper: 0.1)")
    parser.add_argument("--ssp", action="store_true", help="Enable Selective Span Propagation")
    parser.add_argument("--press-name", default=None)
    parser.add_argument("--kvpress-eval-dir", default=os.environ.get("KVPRESS_EVAL_DIR", DEFAULT_KVPRESS_EVAL_DIR))
    args = parser.parse_args(own)

    eval_dir = Path(args.kvpress_eval_dir).resolve()
    if not (eval_dir / "evaluate.py").exists():
        sys.exit(f"kvpress evaluation code not found in {eval_dir}; run eval/setup_kvpress_eval.sh first.")
    sys.path.insert(0, str(eval_dir))

    import evaluate as kvpress_evaluate  # kvpress/evaluation/evaluate.py
    from fire import Fire

    from fas_kv import FASKVPress

    press = FASKVPress.from_pretrained(args.directions, gamma=args.gamma, span_propagation=args.ssp)
    press_name = args.press_name or ("fas_kv_ssp" if args.ssp else "fas_kv")
    # evaluate.py imports the registry by module name; register in that very dict.
    kvpress_evaluate.PRESS_REGISTRY[press_name] = press
    if not any(a.startswith("--press_name") for a in kvpress_args):
        kvpress_args += ["--press_name", press_name]

    Fire(kvpress_evaluate.CliEntryPoint, command=kvpress_args)


if __name__ == "__main__":
    main()
