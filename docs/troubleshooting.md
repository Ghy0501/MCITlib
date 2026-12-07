# Runtime checks and troubleshooting

Run `mcitlib doctor` in the environment for the method and backbone. Use the same paths or video node binding as your training or evaluation command.

| Symptom | Check and action |
| --- | --- |
| Missing package or version mismatch | Use the matching pinned requirements from `envs/`; keep ModalPrompt and Transformers 4.37 runtimes separate. |
| Tokenizer raises `LlamaConverter requires the protobuf library` | Install `protobuf==3.20.3` (included in `envs/image-common.txt`) and re-run `mcitlib doctor`. |
| `bitsandbytes` 8-bit ops fail with `cublasLt` error on newer GPUs | `bitsandbytes==0.41.0` 8-bit kernels do not support all `sm_89`/`sm_90` operations; default MCITlib LoRA configs use `bf16` (`--bf16 True`) and are unaffected. |
| `cannot preserve effective batch size ... with N GPUs` | Pick a GPU count via `--gpus` that divides the effective batch size shown in the error message (for example 1, 2, 4, or 8 GPUs for effective batch 16/32/64). |
| flash-attention cannot load CUDA libraries | Check the installed wheel, CUDA runtime, and library search path in the actual training environment. |
| Data loading raises `AF_UNIX path too long` | Keep `TMPDIR` short enough for multiprocessing's additional socket names. Use a private short directory under `/tmp`, or a short private alias to project-owned temporary storage. |
| The FlashAttention source build is killed while compiling | Set `MAX_JOBS=1` in the build shell and retry the pinned installation. If compilation reports a CUDA version mismatch, check the toolkit selected by `nvcc` against the Torch wheel in that environment. |
| A video worker tries to fetch a vision tower from the Hub in offline mode | Check the local tower paths in both the model view's `config.json` and `models.<backbone>.towers` in the node binding. See [video model setup](video-runtime.md). |
| Video CLI rejects `--validation-fixes` or `--paths` | Pass `--video-node` with the video node JSON. Remove the image-specific options from the command. |
| CL-VISTA scoring cannot connect to the judge socket | Start the judge on the same host using the worker’s runtime root. Wait for `judge_ready`, then submit the unscored predictions as described in [video scoring](video-runtime.md). |
| MLLM-ACL Math reports a missing judge credential | Export `OPENAI_API_KEY` for the default judge in the shell used for doctor and scoring. For a local judge, check the `LOCAL_LLM` model name, endpoint and required credentials. See the [environment example](../.env.example). |
| Evaluation cannot import `openai` | Install the scoring dependency in the interpreter used by that evaluation command. |
| DeepSpeed reports repeated gradient reduction in OLoRA | Use the default non-reentrant checkpoint scope and verify actual checkpoint calls. Keep the intended global batch and orthogonal loss. |
| Parameter or projection shape mismatch | Match backbone, expert count, prompt dimensions, and checkpoint configuration; use partition-aware loading under ZeRO-3. |
| A task label cannot be parsed | Use the registered task order and labels; do not interpret a task name as an integer. |
| A tuner is missing in a fresh process | Register its tuner and state-dict hooks before importing and loading model entries. |
| SEFE merge fails generation configuration validation | Greedy merges set the ignored `temperature` and `top_p` values to `1.0` before saving. Check the remaining generation settings if validation still fails; sampling-enabled settings are preserved. |
| SEFE InternVL evaluation fails to load an automatically mapped vision tower | In the pinned Transformers 4.37 environment, SEFE maps complete InternViT encoder layers and loads the vision tower in FP16. Check the resolved device map and available GPU memory. |
| DISCO/HiDe statistics are empty after reload | Verify prototype, anchor, feature, and boundary state was saved; evaluate a checkpoint containing that state. |
| Generation repeatedly rebuilds expert weights | Use the default builder and generation scope; check evaluation and gradient mode. |
| GPU memory is insufficient | Reduce microbatch and increase accumulation to preserve effective batch. Inspect auxiliary preparation separately from main training. |
| KeepLoRA image preparation exceeds device capacity | Check the doctor memory estimate for the selected backbone. Extraction holds dense model and gradient buffers on each preparation GPU. The image doctor recommends at least 70 GiB per device and checks a model-specific lower bound on InternVL. |
| Replay or router input is missing | Generate the auxiliary data and check its mappings. Replay answers must be task QA, not router expert letters. |
| MR-LoRA scores look like individual experts | Check the explicit `UCIT_router` or `DCL_router` source and question-ID joins. |
| A result matrix has missing cells | Inspect job status, per-step logs, merge inputs, scorer output, and completion markers before aggregating. |

For method-specific checks, see [training behavior](training_entry_repairs.md), [image implementation contracts](llava_implementation.md) and [MR-LoRA routed evaluation](configuration.md#mr-lora-routed-image-evaluation).

When reporting an issue, include the method, backbone, benchmark, task, environment, exact failing command, and the first relevant error from its log.
