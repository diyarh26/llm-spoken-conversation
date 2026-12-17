# OLMo Base production report

## Switchboard source, attribution, and licensing

The Switchboard-derived prompts and caller metadata in the production JSONs originate from the published Switchboard Dialog Act Corpus (SwDA), as distributed by Christopher Potts. The research team did not originate these fields. This course project used the dataset for academic research to replicate prior work.

All applicable upstream attribution and licensing terms remain in effect for the SwDA-derived material, including the caller demographics embedded in the JSONs. The project's CC BY 4.0 notice for the generated dialogue does not override the upstream dataset's terms or grant additional rights in the source material.

See the [original SwDA source and download](https://compprag.christopherpotts.net/swda.html), the [upstream CC BY-NC-SA 3.0 notice](https://creativecommons.org/licenses/by-nc-sa/3.0/), and the [repository's SwDA attribution and source notes](../docs/SWDA_SOURCE.md) for provenance, citations, and preserved license notices.

All 100 production conversations completed on December 17, 2026. Each condition contains the same 50 committed production IDs. The Windows verified folder contains 100 original JSONs, 100 speaker-labelled transcripts, 100 complete raw traces, two condition manifests, and SHA-256 lists. All 49 original C2 JSONs matched the recovery archive byte for byte. The separate interrupted trace for C2-P1 ID 3573 is preserved under recovered-3090/C2-P1/raw_traces.

The original RTX 3090 launcher stopped after eight hours with exit code 124. It saved 49 C2-P1 conversations. CPU-only recovery verified the originals and the unfinished trace. The replacement A40 passed a 19,616-token preflight at 20.25 GiB peak reserved. The replacement reused the original manifest and produced only unfinished C2-P1 ID 3573 plus 50 C3-P1 conversations. The C2 resume phase took about 18 minutes including the probe. C3 generation took 81 minutes 40 seconds. The A40 highest sampled allocation was 25,037 MiB. The replacement exited cleanly after backup verification. Both Pods are stopped and their persistent disks remain attached.

The frozen AllenAI OLMo 3 7B Base revision was a81bae42db3975be1671e27b9c9a56da1a9f980f. The run kept the plain-transcript adapter, NF4 with FP16 compute, P1 views, condition-and-ID seed derivation, stopping, extraction, and decoding settings from the pilot.

| Condition | Counts | Turn-cap endings | Token-cap hits | Multi-turn emissions | Empty retries | Duplicate resamples |
|---|---:|---:|---:|---:|---:|---:|
| C2-P1 | 50 | 42 | 1034 | 558 | 11 | 2 |
| C3-P1 | 50 | 43 | 99 | 1921 | 1 | 156 |

One C2 conversation ended after an empty turn and was retained. Multi-turn emissions count recognized boundaries per generation attempt. Unrecognized labels can affect both saved turn lengths and the conversation history supplied to later turns. The matched OLMo Instruct provenance remains unavailable. This design compares Base/plain transcript with Instruct/chat in the broader study and cannot isolate instruction tuning alone.

RunPod posted $4.25 for the original RTX 3090 and $0.66 for the A40 when checked. The A40 was active approximately 2 hours 5 minutes, so its full running charge is estimated at about $1.25 including storage. Combined estimated spend at shutdown is about $5.50, subject to billing settlement and any additional stopped-storage charges. Team prepaid balance at the last check was $5.35.
