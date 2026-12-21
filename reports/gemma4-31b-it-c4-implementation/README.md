# Gemma C4 reproducible runtime corrections

This assignment-specific adapter uses the frozen shared C4 conversation runner and preserves the repository's generation methodology. The shared source commit is `6793f6cdcb6c7aac1fbe545053f7c519bc8141ce`. Participant A remains `google/gemma-4-31B-it` at `842da3794eaa0b77d5f08bae87a17459d91ff475`. Participant B remains `allenai/Olmo-3-7B-Instruct` at `6e5971d9eba42665f5bd5a0fcf047f299ce1dccc`.

## Technical corrections

1. OLMo's original NF4/FP16 dual-model initialization produced overflow at the first self-attention output projection. The C4-specific BF16 adapter retains NF4 double quantization while changing OLMo's quantized compute and nonquantized floating-point model tensors to BF16. Gemma remains NF4/FP16.
2. Controlled tests found that Gemma-first initialization altered OLMo quantization-state checksums and produced incoherent generations. Reversing initialization preserved OLMo's state but caused Gemma's first sampling call to fail. Separate spawned Python processes, each with one visible physical GPU, resolved the observed initialization interference. The parent process retains all original shared C4 participant-view, turn extraction, retry and stopping logic. A synchronous private multiprocessing pipe transfers the unmodified messages, decoding arguments and response, verifying request and response hashes. Each worker receives the original conversation seed and maintains its own GPU RNG state. The runtime validates tensor placement, quantization state, logits and sampling probabilities. No coherence-directed changes were made.

## Files and reproducibility

- `isolated_c4.py` is the exact adapter used for the corrected pilot and production (SHA-256 `75e55e6c2fa84f8bb80cc95ff236e095678a13b82a335a9ef7d8bccde9d6dcaf`).
- `c4-olmo-bf16.py` preserves the deployed precision wrapper with Git's LF normalization. Its production file SHA-256 was `4b7f2453c3129406019aa98048d18b264e86b69f741b20f033a4ad401a9910ca`; the LF-normalized Git blob SHA-256 is `7f782d4add4d41bd30952fbdeec2b14dc1268914a0950071f9c18547c42477fc`.
- `probe.py` contains the same tensor inventory functions used by the production adapter. The unrelated one-conversation diagnostic entry point is omitted.
- `requirements-freeze.txt` records the actual packages. Install PyTorch 2.12.0 and torchvision 0.27.0 from the CUDA 12.6 wheel index before installing the other pinned packages, with Python 3.11. The production environment used two A40 48 GB GPUs and the pinned CUDA 12.6 PyTorch wheels.
- `make-coherent-inventory.py` recreates the startup reference from the pinned OLMo checkpoint in a separate process. It verifies the aggregate SHA-256 of the 1,253 tensor checksums against the production reference. The private tensor inventory and other diagnostics remain in the private backups.

From a clean checkout of the frozen source commit with the original SwDA archive extracted and verified, copy this implementation directory outside the shared source tree or into the gitignored private working area. Use an isolated environment with the pinned requirements. The following commands illustrate the production invocation on two A40s. Use a new private output directory for a reproduction and do not overwrite the released results.

```bash
export PYTHONPATH="$PWD"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
impl=/path/to/gemma4-31b-it-c4-implementation
work=$(mktemp -d)
CUDA_VISIBLE_DEVICES=1 python "$impl/make-coherent-inventory.py" --output "$work/coherent-inventory.json"
ids=$(python -c 'from generation.sampling import load_target_ids; print(",".join(map(str,load_target_ids())))')
for prompt in P0 P1 P2 P3; do
  attempt="$work/$prompt"
  mkdir "$attempt"
  cp "$impl"/isolated_c4.py "$impl"/c4-olmo-bf16.py "$impl"/probe.py "$work/coherent-inventory.json" "$attempt/"
  python -u "$attempt/isolated_c4.py" \
    --model-a google/gemma-4-31B-it --revision 842da3794eaa0b77d5f08bae87a17459d91ff475 \
    --model-b allenai/Olmo-3-7B-Instruct --revision-b 6e5971d9eba42665f5bd5a0fcf047f299ce1dccc \
    --device-a cuda:0 --device-b cuda:1 --precision nf4 --thinking off --seed 20261115 \
    --out-root "$work/outputs" --ids "$ids" --prompt "$prompt"
done
```

Each condition retains the original committed target IDs, model revisions, seed, P0–P3 prompts, temperature 0.8, top-p 0.95, top-k 0, min-p 0.0, two minimum and 512 maximum new tokens per call, repetition penalty 1.0, no-repeat n-gram size 0, sentence stopping off, and a 40-generated-turn safety ceiling. The original shared code remains unchanged. The condition manifests record the precision split and process isolation in the run identity. Private traces, licensed human excerpts, participant source transcripts and detailed diagnostics must remain outside public submission.

For the validated pilot and production findings, see [the Gemma run report](../gemma4-31b-it-run.md).
