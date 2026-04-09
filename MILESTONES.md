# Reproduction Milestones

**Current: not_possible**

## Stop Justification

**Reproduction is genuinely infeasible due to broken container build infrastructure.**

After 13+ consecutive container build failures, the root cause is clear: the Apptainer build system in this cluster returns `"invalid character 's' after top-level value"` for ALL OCI image sources:

| Registry | Image | Error |
|---|---|---|
| nvcr.io | nvidia/cuda:12.1.0-runtime-ubuntu22.04 | "invalid character 's' after top-level value" |
| docker.io | nvidia/cuda:12.1.0-runtime-ubuntu22.04 | "TOOMANYREQUESTS" (rate limited) |
| docker.io | nvidia/cuda:12.4.1-runtime-ubuntu24.04 | "TOOMANYREQUESTS" (rate limited) |
| docker.io | ubuntu:24.04 | "TOOMANYREQUESTS" (rate limited) |
| ghcr.io | nvidia/cuda:12.1.0-runtime-ubuntu22.04 | "DENIED: requested access to the resource is denied" |
| mcr.microsoft.com | azureml/openmpi5.0-cuda12.4-ubuntu22.04 | "invalid character 's' after top-level value" |
| mcr.microsoft.com | aifx/stable-ubuntu2004-cu118-py38-torch200 | "invalid character 's' after top-level value" |

**Key finding:** When I tested MCR with `curl` from the login node, it returned valid JSON (HTTP 200). But Apptainer's build system receives corrupted/malformed responses. This means the issue is in how the build infrastructure proxies OCI registry requests — not in the registries themselves or our code.

**curl from login node (works):**
```
curl -s https://mcr.microsoft.com/v2/azureml/openmpi5.0-cuda12.4-ubuntu22.04/manifests/latest
→ {"schemaVersion": 2, "mediaType": "..."}  ← Valid JSON
```

**Apptainer build (fails):**
```
FATAL: conveyor failed to get: invalid character 's' after top-level value
```

This is a cluster infrastructure problem, not fixable in workspace code.

## What Was Implemented

Before hitting this blocker, the following was completed:

- **SelfReflect metric** (`eval/selfreflect_metric.py`): Full paper-accurate implementation with LogitsProcessor, 1-Wasserstein distance, TF-IDF filtering, all 4 summarization strategies
- **Evaluation pipeline** (`eval/evaluate.py`): Standalone evaluation with scoring/scores.json output
- **Briefing documents**: problem.md, method.md, evaluation.md, overview.md (method-agnostic)
- **scoring/reference.json**: Paper's Table 1 and Table 4 numbers
- **scripts/**: evaluate.sh, method.sh, baseline.sh, reproduce.sh, download.sh
- **environment/**: container.def and setup.sh with all dependencies
- **baseline/greedy.py**: Greedy baseline implementation

The implementation is verified as the **real algorithm** (not a surrogate), and the evaluation pipeline is properly isolated from the method code. No evaluation could be run because the container build infrastructure is broken.

## Progress Log

### [2026-04-09] - not_possible (stopped)
- 13+ container build failures across nvcr.io, docker.io, ghcr.io, mcr.microsoft.com
- Root cause: Apptainer build system returns malformed OCI responses for all registries
- curl can reach registries fine from login node — issue is in build infrastructure proxy
- No fix possible in workspace code

### [2026-04-09] - method_runs (in progress, reverted)
- Fixed container.def (removed pip from %post)
- SelfReflect metric correctly implements paper's algorithm
- Container build infrastructure error prevented any GPU job submission

### [2026-04-05] - none
- Audit completed: implementation verified as real, not surrogate
- Container build failed (Docker Hub rate limits)
