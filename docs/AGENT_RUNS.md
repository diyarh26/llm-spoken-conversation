# Resume the A3 and A4 workshop runs

A3 (C3 in the code) uses two private agent views with the same checkpoint. A4 (C4)
uses those views with two different checkpoints. Both generate alternating turns.
The main architecture-versus-prompt comparison uses P0 through P2. P3 adds a
single sentence to P1 permitting a brief listener-only turn, matching the prompt
used in [Sham's Qwen C1/C2 runs](https://github.com/diyarh26/llm-spoken-conversation/pull/10).
Compare P3 with P1 as a separate listener test. A5 is a follow-up in which agents
decide when to speak and can listen while their partner is speaking.

| Owner | C3 (both) and C4 speaker A | C4 speaker B | Output slug |
| --- | --- | --- | --- |
| Diyar | `allenai/Olmo-3-7B-Instruct` | `Qwen/Qwen3.5-9B` | `olmo3-7b-instruct` |
| Sham | `Qwen/Qwen3.5-9B` | `google/gemma-4-31B-it` | `qwen35-9b` |
| Aleen | `google/gemma-4-31B-it` | `allenai/Olmo-3-7B-Instruct` | `gemma4-31b-it` |

## Pilot and production

On the Linux GPU host, update your branch from the shared `main` and follow the
[workshop setup](../README.md#quickstart). Run the block below inside tmux from
the repository root with the workshop Python environment active. Set
`OWNER` to your name from the table. The pilot uses the five development IDs.

```bash
OWNER=sham

run_agents() (
  set -euo pipefail
  phase=$1
  case "$OWNER" in
    diyar) slug=olmo3-7b-instruct ;;
    sham) slug=qwen35-9b ;;
    aleen) slug=gemma4-31b-it ;;
    *) echo "Unknown owner: $OWNER" >&2; exit 2 ;;
  esac

  report="_private/preflight-$OWNER.json"
  model_a=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["models"][0]["name"])' "$report")
  rev_a=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["models"][0]["revision"])' "$report")
  model_b=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["models"][1]["name"])' "$report")
  rev_b=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["models"][1]["revision"])' "$report")
  id_args=()
  case "$phase" in
    pilot)
      dev_ids=$(python -c 'from generation.sampling import load_dev_ids; print(",".join(map(str, load_dev_ids())))')
      id_args=(--ids "$dev_ids")
      out="_private/pilots/$slug"
      ;;
    production) out="data/generated_workshop/$slug" ;;
    *) echo "Use pilot or production" >&2; exit 2 ;;
  esac

  # On a two-GPU host, use these same settings for both phases if needed.
  c4_devices=()
  # c4_devices=(--device-a cuda:0 --device-b cuda:1)

  mkdir -p _private/logs
  log="_private/logs/$slug-agents-$phase.log"
  for prompt in P0 P1 P2 P3; do
    common=(--prompt "$prompt" --precision nf4 --thinking off --seed 20261115
      --out-root "$out" "${id_args[@]}")
    python -u generation/generate_c3.py --model "$model_a" --revision "$rev_a" \
      "${common[@]}" 2>&1 | tee -a "$log"
    python -u generation/generate_c4.py --model-a "$model_a" --revision "$rev_a" \
      --model-b "$model_b" --revision-b "$rev_b" "${c4_devices[@]}" \
      "${common[@]}" 2>&1 | tee -a "$log"
  done
)

python generation/preflight.py --owner "$OWNER" && run_agents pilot
```

Review the 40 pilot conversations before production. Check that both checkpoint
assignments are correct, the agents stay in their own speaker roles, and the saved
turns contain spoken text. Inspect empty outputs, retries, token-cap hits, and GPU
memory. Check that short acknowledgments are permitted in P3 and record what the
models actually do. If the pilot needs a different configuration, use a fresh
pilot output directory so the manifest preserves the identity of each run.

Use the same checkpoint revisions, code, environment, and device configuration
for production. In the same shell, run:

```bash
run_agents production
```

Production uses all 50 target IDs for each condition. Rerun the same command to
resume a stopped job. Keep one writer per output directory and preserve
`run_manifest.meta` for each condition.
To resume the pilot, use `run_agents pilot` with the existing preflight report.

## Validate and report

From the same shell, check all 400 production files:

```bash
python - "$OWNER" <<'PY'
import json
import sys
from pathlib import Path

from generation.cleaning import LABELS
from generation.preflight import OWNERS
from generation.runner import PROMPT_LEVELS
from generation.sampling import load_target_ids

owner = sys.argv[1]
slug = {"diyar": "olmo3-7b-instruct", "sham": "qwen35-9b", "aleen": "gemma4-31b-it"}[owner]
root = Path("data/generated_workshop") / slug
targets = set(load_target_ids())
model_a, model_b = OWNERS[owner]
for arch, second_model in (("C3", model_a), ("C4", model_b)):
    models = dict(zip(LABELS, (model_a, second_model), strict=True))
    for prompt in PROMPT_LEVELS:
        condition = f"{arch}-{prompt}"
        folder = root / condition
        manifest = json.loads((folder / "run_manifest.meta").read_text(encoding="utf-8"))
        paths = list(folder.glob("*.json"))
        assert {path.stem for path in paths} == {str(cno) for cno in targets}, condition
        for path in paths:
            record = json.loads(path.read_text(encoding="utf-8"))
            assert record["conversation_no"] == int(path.stem), path
            assert record["condition"] == condition and record["run_id"] == manifest["run_id"], path
            assert record["models"] == models, path
            assert len(record["turns"]) > record["seed_turns"], path
            assert all(turn[1].strip() for turn in record["turns"]), path
        print(condition, len(paths), "files checked")
PY
```

Preserve and report any failed cases for review. Include counts per condition,
the exact code and model revisions, the GPU environment, and the pilot and
production observations in your run report. Report P3 listener results alongside
the P1 comparison. Back up raw traces privately and submit the production files,
condition manifests, and run report on your own branch.
