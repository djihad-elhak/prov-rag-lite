"""Language-model wrapper: greedy generation and log-probability scoring of a fixed response.

`score()` is the primitive reused by leave-one-out in M3: log P(response | prompt) token by token.
The response is re-tokenised from its text, so every scoring call (full context or with a
passage removed) sees exactly the same response tokens.

torch and transformers are imported lazily: the rest of the package runs without them.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Protocol

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TokenScores:
    tokens: tuple[str, ...]
    logprobs: tuple[float, ...]
    offsets: tuple[tuple[int, int], ...]  # char span of each token in the response
    n_prompt_tokens: int

    @property
    def total(self) -> float:
        return float(sum(self.logprobs))

    def span_logprob(self, char_start: int, char_end: int) -> float:
        """Sum over tokens overlapping [char_start, char_end) of the response (for claims, M3)."""
        return float(
            sum(lp for lp, (s, e) in zip(self.logprobs, self.offsets) if s < char_end and e > char_start)
        )


class LanguageModel(Protocol):
    name: str

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int) -> tuple[str, float | None]:
        """Greedy answer and its log-probability under the decoder (None if unavailable)."""
        ...

    def score(self, messages: list[dict[str, str]], response: str) -> TokenScores: ...


class HFModel:
    """A Hugging Face causal LM with a chat template."""

    def __init__(
        self,
        name: str,
        revision: str | None = None,
        dtype: str = "float16",
        device: str = "auto",
        chat_template_kwargs: dict[str, Any] | None = None,
        seed: int = 0,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(seed)
        self.torch = torch
        self.name = name
        self.chat_template_kwargs = chat_template_kwargs or {}
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        # transformers >= 4.56 takes `dtype`; older versions take `torch_dtype`.
        import transformers

        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        dtype_kw = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
        self.model = AutoModelForCausalLM.from_pretrained(
            name, revision=revision, **{dtype_kw: getattr(torch, dtype)}
        ).to(device)
        self.model.eval()
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos]) - {None}
        if self.tokenizer.eos_token_id is not None:
            self.eos_ids.add(self.tokenizer.eos_token_id)
        logger.info("loaded %s on %s (%s)", name, device, dtype)

    def prompt_ids(self, messages: list[dict[str, str]]) -> list[int]:
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **self.chat_template_kwargs
        )
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int) -> tuple[str, float | None]:
        from transformers import GenerationConfig

        torch = self.torch
        prompt = self.prompt_ids(messages)
        ids = torch.tensor([prompt], device=self.device)
        # A fresh GenerationConfig: plain greedy, no repetition penalty from the model's defaults.
        gen_cfg = GenerationConfig(
            do_sample=False,
            max_new_tokens=max_new_tokens,
            eos_token_id=sorted(self.eos_ids),
            pad_token_id=self.tokenizer.pad_token_id or min(self.eos_ids),
            output_logits=True,
            return_dict_in_generate=True,
        )
        with torch.no_grad():
            out = self.model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                generation_config=gen_cfg,
            )
        new = out.sequences[0, len(prompt):].tolist()
        total = 0.0
        for step, tok in enumerate(new):
            if tok in self.eos_ids:
                break
            logits = out.logits[step][0].float()
            total += float(torch.log_softmax(logits, dim=-1)[tok])
        keep = []
        for tok in new:
            if tok in self.eos_ids:
                break
            keep.append(tok)
        text = self.tokenizer.decode(keep, skip_special_tokens=True)
        return text, total

    def score(self, messages: list[dict[str, str]], response: str) -> TokenScores:
        torch = self.torch
        prompt = self.prompt_ids(messages)
        enc = self.tokenizer(response, add_special_tokens=False, return_offsets_mapping=True)
        resp = enc["input_ids"]
        if not resp:
            return TokenScores((), (), (), len(prompt))
        ids = torch.tensor([prompt + resp], device=self.device)
        with torch.no_grad():
            logits = self.model(ids).logits[0, len(prompt) - 1 : len(prompt) + len(resp) - 1].float()
        lp = torch.log_softmax(logits, dim=-1)
        target = torch.tensor(resp, device=self.device).unsqueeze(1)
        token_lp = lp.gather(1, target).squeeze(1).tolist()
        return TokenScores(
            tokens=tuple(self.tokenizer.convert_ids_to_tokens(resp)),
            logprobs=tuple(float(x) for x in token_lp),
            offsets=tuple(tuple(o) for o in enc["offset_mapping"]),
            n_prompt_tokens=len(prompt),
        )


def load_model(
    name: str,
    revision: str | None = None,
    dtype: str = "float16",
    device: str = "auto",
    chat_template_kwargs: dict[str, Any] | None = None,
    seed: int = 0,
) -> HFModel:
    return HFModel(name, revision, dtype, device, chat_template_kwargs, seed)
