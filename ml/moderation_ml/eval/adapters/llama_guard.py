"""Llama Guard 3 8B (gated licence, GPU). The prompt is the tokenizer's chat template."""

from collections.abc import Callable

from moderation_ml.eval.adapters.mapping import llama_guard_label


class LlamaGuardAdapter:
    name = "llama_guard_3"
    DEFAULT_HUB_ID = "meta-llama/Llama-Guard-3-8B"

    def __init__(
        self,
        generate: Callable[[str], str] | None = None,
        hub_id: str = DEFAULT_HUB_ID,
        load_in_8bit: bool = False,
        max_new_tokens: int = 10,
    ):
        self._generate = generate
        self.hub_id = hub_id
        self.version = hub_id
        self.load_in_8bit = load_in_8bit
        self.max_new_tokens = max_new_tokens
        self.errors = 0

    def _load(self) -> Callable[[str], str]:
        if self._generate is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(self.hub_id)
            kw: dict = {"device_map": "auto"}
            if self.load_in_8bit:
                from transformers import BitsAndBytesConfig

                kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            else:
                kw["torch_dtype"] = torch.float16
            model = AutoModelForCausalLM.from_pretrained(self.hub_id, **kw)

            def generate(text: str) -> str:
                chat = [{"role": "user", "content": text}]
                ids = tok.apply_chat_template(chat, return_tensors="pt", return_dict=False).to(
                    model.device
                )
                with torch.no_grad():
                    out = model.generate(
                        input_ids=ids,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=False,
                        pad_token_id=tok.eos_token_id,
                    )
                return tok.decode(out[0][ids.shape[-1] :], skip_special_tokens=True)

            self._generate = generate
        return self._generate

    def predict_texts(self, texts: list[str]) -> list[str]:
        gen = self._load()
        out = []
        for t in texts:
            try:
                out.append(llama_guard_label(gen(t)))
            except ValueError:
                # DECISION: unparseable output counts as neutral and is reported in parse_errors.
                self.errors += 1
                out.append("neutral")
        return out
