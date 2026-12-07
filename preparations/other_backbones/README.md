# Offline preparation assets

The video SMoLoRA workers load instruction embeddings from `assets/Video-LLaVA/smolora/ins_emb_multi.pkl` and `assets/VideoLLaMA2/smolora/ins_emb_multi.pkl` in this directory. Keep the directory structure when preparing a checkout for either worker.

The scripts in `tools/` generate sample data and historical offline configuration inventories. For current dataset paths, node bindings, training and evaluation commands, use the [benchmark inputs](../../docs/benchmark-inputs.md) and [video runtime guide](../../docs/video-runtime.md).
