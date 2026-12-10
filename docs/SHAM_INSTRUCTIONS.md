# Sham's instructions for the workshop generation runs

Your responsibility is **Qwen3.5-9B generation and output completeness**. We are extending the existing [llm-spoken-conversation repository](https://github.com/diyarh26/llm-spoken-conversation), keeping its paired topics, personas, prompts, and original results.

## A3 and A4 runs are open

A3 and A4 on the poster are C3 and C4 in the code. Start with the development pilot in the [shared agent run guide](AGENT_RUNS.md), then use the reviewed settings for production. A5, where two agents decide when to speak and can listen while the other speaks, is a separate follow-up.

Your C1/C2 Qwen batch is already in [PR #10](https://github.com/diyarh26/llm-spoken-conversation/pull/10). Use that batch for C1/C2 and continue with the agent conditions below.

## Your assignment

| Item | Your setting |
| --- | --- |
| Model | `Qwen/Qwen3.5-9B` |
| Active architectures | C3 and C4 |
| Prompt levels | P0 through P2 for the main comparison, P3 for the C3/C4 listener test |
| Production conversations | Existing 50 IDs in `generation/target_ids.json` |
| Production total | 400 new C3/C4 conversations |
| Development conversations | Existing five `dev_ids` in the same manifest |
| Branch | `sham/qwen35-generation` |
| Production output | `data/generated_workshop/qwen35-9b/` |
| Private pilot output | `_private/pilots/qwen35-9b/` |
| Run report to commit | `reports/qwen35-9b-run.md` |

C1 writes a whole call in one generation. C2 uses one writer to generate alternating turns. C3 gives each speaker an independent chat view using the same model. Their implementations already exist in `generation/generate_c1.py`, `generate_c2.py`, and `generate_c3.py`.

C4 pairings are now decided by the team:

| Owner | Pairing | ParticipantA | ParticipantB |
| --- | --- | --- | --- |
| Diyar | OLMo ↔ Qwen | OLMo 3 Instruct | Qwen3.5-9B |
| Sham | Qwen ↔ Gemma | Qwen3.5-9B | Gemma 4 31B Instruct |
| Aleen | Gemma ↔ OLMo | Gemma 4 31B Instruct | OLMo 3 Instruct |

Use `Qwen/Qwen3.5-9B` for both speakers in C3 and for ParticipantA in C4. Use `google/gemma-4-31B-it` for ParticipantB in C4. Keep the listed A/B order. C3 and C4 each have 150 main-comparison conversations and 50 P3 listener-test conversations. The directory slug identifies the assigned batch, and C4 records identify both models.

The commercial model and base-model test remain separate assignments.

## Before starting a paid generation run

The shared update now provides model selection, native model/processor loading, thinking-off controls, private raw-response traces, immutable model revisions, per-conversation seeds, atomic saves, and run manifests. The original released dataset is protected from new generation writes.

Local automated tests and CPU checks do not verify GPU memory, quantized loading, runtime, or generated conversation quality. Complete preflight and the development pilot for each architecture before its production run.

Each condition has a `run_manifest.meta` file. Resuming with a different model revision, precision, seed, source code, environment, input data, or decoding configuration fails rather than mixing results. Preserve this manifest with the condition files. Raw prompts/responses, including retries, are saved under `_private/generation_raw/<run_id>/`; back them up privately because P2 prompts contain licensed examples.


## 1. Connect your GitHub account

1. Sign in to your own GitHub account.
2. Your collaborator access is already arranged. Confirm you can open `diyarh26/llm-spoken-conversation` while signed in.
3. Open the repository and read `README.md`, `docs/methods.md`, and `prompts/PROMPT_EXAMPLES.md`.
4. Use your own branch. Do not push directly to `main`.

Except for the explicitly labelled local connection setup, the commands below are **Bash commands for the Linux RunPod terminal**, not Windows PowerShell commands.

## Connect your local Codex session to RunPod

This is the same SSH approach used for the earlier project. You do not need to give Codex your RunPod account login or an API key. Your own local Codex session can run SSH commands using the key on your own computer.

1. On your computer, run `ssh-keygen -t ed25519` only if you do not already have a suitable key. Do not overwrite an existing key.
2. Add the contents of the public key file `~/.ssh/id_ed25519.pub` to RunPod's SSH public keys. On Windows, print it in PowerShell with `Get-Content "$env:USERPROFILE\.ssh\id_ed25519.pub"`.
3. In RunPod, open your Pod's **Connect** panel and copy its **SSH over exposed TCP** command. This gives the current host, port, user, and key path. Use your own Pod's details; old project Pod addresses may no longer exist.
4. Test the copied command in your computer's terminal. It should open a shell on the Pod.
5. In your local Codex project chat, provide the connection command and the local key path, then give the task below. Keep the private key on your computer; do not paste its contents into chat.

Example connection command, with placeholders to replace:

```text
ssh root@POD_IP -p POD_PORT -i PATH_TO_YOUR_PRIVATE_KEY
```

Suggested first message to your own Codex session:

```text
Use my working SSH command below to connect to my RunPod Pod.
SSH command: [paste the command with my own host, port, and local key path]
Project path on the Pod: /workspace/llm-spoken-conversation
Read my assigned guide from this repository.
First check the connection, nvidia-smi, disk space, Git branch, and Python environment.
Prepare and run the assigned development pilots after preflight passes.
For C3/C4, use the shared instructions in docs/AGENT_RUNS.md.
Use my agreed spending limit. Keep long runs in tmux and preserve all completed files.
```

The Pod also needs its own GitHub authentication to clone/push; that is the separate setup in section 3 below. Do not copy a teammate's private SSH key to solve authentication.

If you prefer opening the remote project directly in the desktop app, follow the [official SSH-host connection flow](https://learn.chatgpt.com/docs/remote-connections#connect-to-an-ssh-host). That flow also requires installing/authenticating Codex on the remote host. The local-session SSH method above does not require that extra remote installation.

## 2. Prepare your RunPod workspace

RunPod access and spending limits are already arranged. Use the agreed budget, GPU, storage, and template. Use a CUDA/PyTorch template compatible with the shared environment. Keep work under the persistent mount, conventionally `/workspace`; verify the actual mount in your Pod configuration.

Use a network volume for files that must survive Pod termination. Container disk is temporary; a Pod volume is deleted on termination. A network volume still needs an off-Pod backup. See [RunPod storage options](https://docs.runpod.io/pods/storage/types).

Open the Pod's Connect panel. Use its web terminal, or copy its SSH connection command to your computer. The SSH key used to connect **to RunPod** is separate from the GitHub authentication configured below.

In the Pod terminal, check:

```bash
nvidia-smi
python --version
git --version
tmux -V
df -h /workspace
```

If a command is missing, have Diyar update the shared template/setup recipe. Record the selected template and GPU in your report. Do not assume closing the browser stops billing.

Qwen/Qwen3.5-9B is the post-trained checkpoint; use this exact model. The shared loader uses its native processor for text-only generation. Preflight checks the native template and the pilot verifies generation on your GPU.

Confirm and record its thinking/reasoning setting with Diyar. Only spoken dialogue should enter the conversation history and metrics. Preserve any reasoning separately in private raw diagnostics, and report leakage instead of silently deleting it. Do not let hidden reasoning consume the spoken-output budget without recording what happened.

## 3. Authenticate Git on the Pod and clone the repository

Configure GitHub SSH authentication on the Pod. Never copy someone else's private key.

First inspect whether your own key already exists:

```bash
ls -l ~/.ssh/id_ed25519.pub
```

If it does not exist, create it; replace the email with your own. Do not overwrite an existing key.

```bash
ssh-keygen -t ed25519 -C "YOUR_GITHUB_EMAIL"
```

Accept the default filename and use a passphrase. Then:

```bash
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519
cat ~/.ssh/id_ed25519.pub
```

Copy only the printed **public** key into GitHub → Settings → SSH and GPG keys → New SSH key. Keep the private key outside the repository.

```bash
ssh -T git@github.com
```

Verify GitHub's published host fingerprint if SSH asks about a new host: [GitHub fingerprints](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/githubs-ssh-key-fingerprints). Successful authentication says GitHub does not provide shell access; exit code 1 is normal for that successful test.

For a fresh workspace:

```bash
cd /workspace
git clone git@github.com:diyarh26/llm-spoken-conversation.git
cd llm-spoken-conversation
```

If the repository already exists, enter it instead of cloning over it. Check `git status` before pulling. Preserve any existing edits and do not use `git reset --hard`.

Pull the shared update from GitHub before starting your branch:

```bash
git switch main
git pull --ff-only origin main
git switch -c sham/qwen35-generation
git config user.name "Sham"
git config user.email "YOUR_GITHUB_EMAIL_OR_GITHUB_NOREPLY_EMAIL"
git remote -v
git status
git rev-parse HEAD
```

Replace the email placeholder. If your branch already exists, use `git switch sham/qwen35-generation` instead of `git switch -c`. Record the generation code commit before running. Do not pull or modify code during an active batch.

## 4. Install the agreed environment and verify the data

Use the shared `environment/workshop-requirements.txt` as the starting recipe. It pins PyTorch 2.12.0 with Torchvision 0.27.0, Transformers 5.12.1, Accelerate, and bitsandbytes. Choose CUDA wheels/image compatible with the RunPod driver; do not install CPU-only PyTorch on the Pod. The full GPU environment must still be frozen after the pilot. The original `environment/generation-lock.txt` records the earlier experiment.

Inside the agreed Python environment, install the project:

```bash
python -m pip install -r environment/workshop-requirements.txt
python -m pip install -e ".[generation,analysis,dev]"
python -c "import torch, torchvision; assert torch.cuda.is_available(), 'CUDA GPU unavailable'; print(torch.__version__, torchvision.__version__, torch.version.cuda)"
python -m pytest
```

This editable install is not a version lock. Save `python -m pip freeze` in private diagnostics and record the relevant versions in your report. If the tests fail, report the output before changing shared code. Existing CPU tests do not prove GPU/model compatibility.

If the model download requires authentication, use your own Hugging Face account and the approved client's interactive login. Do not paste tokens into scripts, command arguments, logs, or commits.

The public SwDA text archive is now included in the GitHub repository as `swda.zip`. Read [its source and license notices](SWDA_SOURCE.md). After cloning, extract it from the repository root:

```bash
python -m zipfile -e swda.zip data/switchboard
```

The resulting files must be at:

```text
data/switchboard/swda/swda-metadata.csv
data/switchboard/swda/.../sw_*.utt.csv
```

GitHub contains the archive; the extracted directory stays gitignored to avoid storing it twice. P2 reconstructs its examples from the extracted corpus and fails clearly when they are unavailable. Run this check from the repository root:

```bash
python - <<'PY'
from analysis.swda import load_metadata, fewshot_examples
from generation.sampling import load_manifest

manifest = load_manifest()
metadata = load_metadata()
ids = manifest["target_ids"] + manifest["dev_ids"]
assert len(manifest["target_ids"]) == 50
assert not set(manifest["target_ids"]) & set(manifest["dev_ids"])
assert all(cno in metadata for cno in ids), "Missing conversation metadata"
for cno in ids:
    examples = fewshot_examples(cno, k=2)
    assert len(examples) == 2, f"P2 examples missing for {cno}"
    assert all(e["text"].strip() for e in examples)
print("Metadata and two P2 examples are available for every target and dev ID.")
PY
```

Keep ad-hoc rendered prompts and raw diagnostics private. The included unmodified SwDA archive retains its upstream attribution and terms; do not relicense it under the project's generated-data license. Do not change or regenerate the sampling manifest.

Next check the actual checkpoint configs, native templates, and installed model-class support:

```bash
python generation/preflight.py --owner sham
```

This downloads small configuration/tokenizer/processor files, not model weights. It checks both assigned checkpoints and their native templates. GPU generation is checked in the pilot. Its private report `_private/preflight-sham.json` records immutable checkpoint revisions used by the commands below. Keep the same report from pilot through production; do not rerun it to silently change revisions mid-experiment.

## 5–7. Pilot, generate, and validate C3/C4

Use the [shared agent run guide](AGENT_RUNS.md) with `OWNER=sham`. Review the pilot with Diyar and record the production counts and model assignments in your run report. Your completeness check also covers Aleen’s outputs against the same 50 target IDs. Report missing IDs, wrong model identities, parsing failures, and token-cap hits. Preserve unusual conversations for review.

## 8. Write your run report and push your work

Create `reports/qwen35-9b-run.md` with:

- Your name and assignment.
- The exact generation code commit and model revision.
- Environment, GPU, precision, thinking/reasoning mode, and random-seed policy.
- All decoding values and conversation stopping rules.
- Pilot outcome, production counts per condition, and validation outcome.
- Runtime, observed memory, estimated/actual cost, and remaining problems.
- Retry/cap-hit summary and the location of privately backed-up raw diagnostics.

If some metadata was not recorded by the software, say so; do not invent it. Do not include Switchboard excerpts, tokens, or private keys.

After each completed condition, back up outputs off the Pod. When ready to submit, stage only your assigned outputs and report:

```bash
git status --short
git add data/generated_workshop/qwen35-9b/C3-P*/ data/generated_workshop/qwen35-9b/C4-P*/ reports/qwen35-9b-run.md
git diff --cached --stat
git diff --cached --name-only
git commit -m "data: add Sham's qwen35-9b workshop generation results"
git push -u origin sham/qwen35-generation
```

If you change shared code to fix a blocker, coordinate with Diyar and submit that fix separately. Do not stage everything with `git add -A`.

On GitHub, open a pull request from your branch into `main`. Include counts, code commit, model revision, environment, pilot/validation results, and known problems. Request Diyar's review. If a push is rejected, preserve your work and coordinate the branch update; do not force-push.

## 9. Finish the RunPod session

Confirm the generated files and report are backed up outside the Pod and pushed successfully. Keep restricted diagnostics in private storage. Then stop or terminate the GPU resource according to your storage setup. Check the RunPod dashboard: closing the terminal does not stop charges, and persistent storage can keep billing.

## Completion checklist

- [ ] GitHub collaborator access and your own authentication work.
- [ ] Shared code is pulled, CPU preflight passes, and the GPU pilot environment is verified.
- [ ] Metadata and two P2 examples pass the preflight check.
- [ ] Development pilot is reviewed and production settings are frozen.
- [ ] All eight C3/C4 conditions contain the same 50 production IDs.
- [ ] Your 400 new C3/C4 conversations pass validation and sample review.
- [ ] Your run report records versions, settings, failures, and cost.
- [ ] Outputs are backed up and a pull request is open.
- [ ] RunPod compute is shut down after backup.
- [ ] The 400 C3/C4 files pass the [shared agent validation](AGENT_RUNS.md#validate-and-report).

## References

- [Project methods](methods.md)
- [Original prompt examples](../prompts/PROMPT_EXAMPLES.md)
- [Assigned model card](https://huggingface.co/Qwen/Qwen3.5-9B)
- [RunPod storage documentation](https://docs.runpod.io/pods/storage/types)

