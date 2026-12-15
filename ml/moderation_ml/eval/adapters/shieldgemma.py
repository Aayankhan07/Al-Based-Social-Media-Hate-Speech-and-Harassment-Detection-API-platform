"""ShieldGemma 2B (gated licence, GPU). P(Yes) per policy from the next-token logits.

The prompt template and policy texts come from the model card, copied by the owner into a JSON
file that is not committed: {"template": "...{user_content}...{policy}...", "policies": {...}}.
"""

import json
from collections.abc import Callable
from pathlib import Path

from moderation_ml.eval.adapters.mapping import SHIELDGEMMA_POLICIES, shieldgemma_label


def load_prompt_file(path: Path) -> tuple[str, dict[str, str]]:
    d = json.loads(path.read_text(encoding="utf-8"))
    template, policies = d.get("template", ""), d.get("policies", {})
    for ph in ("{user_content}", "{policy}"):
        if ph not in template:
            raise ValueError(f"template must contain {ph}")
    missing = [p for p in SHIELDGEMMA_POLICIES if not policies.get(p)]
    if missing:
        raise ValueError(f"policies missing {missing}")
    return template, {p: policies[p] for p in SHIELDGEMMA_POLICIES}


class ShieldGemmaAdapter:
    name = "shieldgemma"
    DEFAULT_HUB_ID = "google/shieldgemma-2b"

    def __init__(
        self,
        template: str,
        policies: dict[str, str],
        yes_prob: Callable[[str], float] | None = None,
        hub_id: str = DEFAULT_HUB_ID,
    ):
        self.template = template
        self.policies = policies
        self._yes_prob = yes_prob
        self.hub_id = hub_id
        self.version = hub_id

    def prompt(self, text: str, policy: str) -> str:
        # Policy first, then the user's text, so text containing "{policy}" stays literal.
        return self.template.replace("{policy}", self.policies[policy]).replace(
            "{user_content}", text
        )

    def _load(self) -> Callable[[str], float]:
        if self._yes_prob is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(self.hub_id)
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            model = AutoModelForCausalLM.from_pretrained(
                self.hub_id, torch_dtype=dtype, device_map="auto"
            )
            vocab = tok.get_vocab()
            ids = [vocab["Yes"], vocab["No"]]

            def yes_prob(prompt: str) -> float:
                inp = tok(prompt, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    logits = model(**inp).logits[0, -1, ids]
                return float(torch.softmax(logits.float(), dim=0)[0])

            self._yes_prob = yes_prob
        return self._yes_prob

    def predict_texts(self, texts: list[str]) -> list[str]:
        yes = self._load()
        return [
            shieldgemma_label({p: yes(self.prompt(t, p)) for p in SHIELDGEMMA_POLICIES})
            for t in texts
        ]
