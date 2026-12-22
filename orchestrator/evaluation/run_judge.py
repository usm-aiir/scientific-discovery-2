r"""Run one judge model on every item of a judge set and save its scores.

The score of an item is p_yes: how likely the model thinks the item helps answer the
question. score_judge.py then compares these scores with the labels. Running again with the
same --output continues where it stopped, and --reuse copies scores from an earlier run of
the same model and prompt. The questions are shared between all GPUs with enough free memory
(shared/devices.py).

    python -m orchestrator.evaluation.run_judge --judge-set <folder> --model <model folder> \
        --output <run folder> [--device cuda:0 cuda:1] [--limit 5] [--reuse <earlier run> ...]
"""

import argparse
import json
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from shared.devices import map_on_devices, model_memory, pick_devices

from ..relevance import (
    MAX_IMAGE_SIDE,
    MAX_ITEM_CHARS,
    PROMPT,
    WORKING_GB,
    RelevanceJudge,
)


def _score_items(judge, work):
    question, items = work
    return {key: judge.score(question, item) for key, item in items.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--judge-set", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device",
        nargs="+",
        help="One or more GPUs (default: all with enough free memory)",
    )
    parser.add_argument(
        "--limit", type=int, help="Questions per type, for a quick check"
    )
    parser.add_argument(
        "--reuse",
        type=Path,
        nargs="+",
        default=[],
        help="Earlier runs of the same model and prompt",
    )
    args = parser.parse_args(argv)
    devices = pick_devices(args.device, model_memory(args.model, WORKING_GB))

    args.output.mkdir(parents=True, exist_ok=True)
    out_file = args.output / "scores.jsonl"
    done = set()
    if out_file.exists():
        done = {
            json.loads(line)["query_id"]
            for line in out_file.read_text().splitlines()
            if line.strip()
        }
        print(f"Resuming: {len(done)} questions already scored")

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    protocol = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "judge_set": str(args.judge_set.resolve()),
        "model": str(args.model.resolve()),
        "device": " ".join(devices),
        "limit": args.limit,
        "prompt": PROMPT,
        "max_item_chars": MAX_ITEM_CHARS,
        "max_image_side": MAX_IMAGE_SIDE,
        "git_commit": commit,
        "score": "p_yes: next-token probability of yes against no",
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2))

    reused = {}
    for run in args.reuse:
        earlier = json.loads((run / "protocol.json").read_text())
        if (
            earlier["model"] != protocol["model"]
            or earlier["prompt"] != PROMPT
            or (earlier["max_item_chars"], earlier["max_image_side"])
            != (MAX_ITEM_CHARS, MAX_IMAGE_SIDE)
        ):
            raise SystemExit(
                "--reuse needs runs of the same model, prompt and item limits"
            )
        for line in (run / "scores.jsonl").open(encoding="utf-8"):
            record = json.loads(line)
            for key, value in record["scores"].items():
                if not value.get("reused"):
                    reused[(record["query_id"], key)] = value
    if args.reuse:
        protocol["reused_from"] = [str(run.resolve()) for run in args.reuse]
        (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2))

    per_type, todo, work = Counter(), [], []
    with (args.judge_set / "packages.jsonl").open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            qtype = record["question_type"]
            per_type[qtype] += 1
            if (args.limit and per_type[qtype] > args.limit) or record[
                "query_id"
            ] in done:
                continue
            items = {
                f"{modality}:{item['item_id']}": item
                for modality, result in record["package"]["modalities"].items()
                for item in result["items"]
            }
            # Scores to reuse are filled in here; the others stay None until judged.
            scores = {
                key: dict(reused[(record["query_id"], key)], reused=True)
                if (record["query_id"], key) in reused
                else None
                for key in items
            }
            todo.append((record["query_id"], qtype, scores))
            new = {key: items[key] for key, score in scores.items() if score is None}
            work.append((record["query"], new))

    start, n_items = time.time(), 0
    used, judged = map_on_devices(
        partial(RelevanceJudge, args.model), _score_items, work, devices
    )
    if used != devices:
        protocol["device"] = " ".join(used)
        (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    with out_file.open("a", encoding="utf-8") as out:
        for n, ((query_id, qtype, scores), new) in enumerate(zip(todo, judged), 1):
            scores.update(new)
            n_items += len(new)
            out.write(
                json.dumps(
                    {
                        "query_id": query_id,
                        "question_type": qtype,
                        "scores": scores,
                    }
                )
                + "\n"
            )
            out.flush()
            if n % 25 == 0:
                print(
                    f"  {n} questions, {n_items} items, "
                    f"{(time.time() - start) / max(n_items, 1):.2f} s/item",
                    flush=True,
                )
    print(f"Done -> {out_file}")


if __name__ == "__main__":
    main()
