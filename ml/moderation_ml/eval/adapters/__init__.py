"""Benchmark adapters (spec 12). Heavy libraries are imported only when a model is loaded."""

from pathlib import Path

SYSTEMS = ("ours", "baseline", "detoxify", "llama_guard_3", "shieldgemma")


def build_adapter(
    name: str,
    *,
    artifact: Path | None = None,
    hub_id: str | None = None,
    device: str = "cpu",
    load_in_8bit: bool = False,
    shieldgemma_prompt: Path | None = None,
):
    if name in ("ours", "baseline"):
        if artifact is None:
            raise ValueError(f"--artifact is required for {name}")
        from moderation_ml.eval.adapters.ours import OursAdapter

        return OursAdapter(name, "onnx" if name == "ours" else "tfidf", artifact)
    if name == "detoxify":
        from moderation_ml.eval.adapters.detoxify_adapter import DetoxifyAdapter

        return DetoxifyAdapter(device=device)
    if name == "llama_guard_3":
        from moderation_ml.eval.adapters.llama_guard import LlamaGuardAdapter

        return LlamaGuardAdapter(
            hub_id=hub_id or LlamaGuardAdapter.DEFAULT_HUB_ID, load_in_8bit=load_in_8bit
        )
    if name == "shieldgemma":
        if shieldgemma_prompt is None:
            raise ValueError(
                "--shieldgemma-prompt is required (template and policies from the model card)"
            )
        from moderation_ml.eval.adapters.shieldgemma import ShieldGemmaAdapter, load_prompt_file

        template, policies = load_prompt_file(shieldgemma_prompt)
        return ShieldGemmaAdapter(
            template, policies, hub_id=hub_id or ShieldGemmaAdapter.DEFAULT_HUB_ID
        )
    raise ValueError(f"unknown system {name!r}; choose from {', '.join(SYSTEMS)}")
