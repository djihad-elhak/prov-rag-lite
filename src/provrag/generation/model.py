"""Language-model wrapper: greedy generation and log-probability scoring of a fixed response.

`score()` is the primitive reused by leave-one-out in M3: log P(response | prompt) token by token.
The response is re-tokenised from its text, so every scoring call (full context or with a
passage removed) sees exactly the same response tokens.

torch and transformers are imported lazily: the rest of the package runs without them.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Protocol

logger = logging.getLogger(__name__)

# A completed final-answer line: some content containing a digit, then a newline.
FINAL_LINE_RE = re.compile(r"final answer\s*[:\-][^\n]*\d[^\n]*(?=\n)", re.IGNORECASE)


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
        num_threads: int | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(seed)
        if num_threads:
            torch.set_num_threads(num_threads)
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
        text, scores = self.generate_scored(messages, max_new_tokens)
        return text, scores.total

    def generate_scored(
        self, messages: list[dict[str, str]], max_new_tokens: int
    ) -> tuple[str, TokenScores]:
        """Greedy answer with the decoder's per-token log-probabilities (no offsets)."""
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
                stopping_criteria=self._final_answer_stop(len(prompt)),
            )
        new = out.sequences[0, len(prompt):].tolist()
        keep: list[int] = []
        for tok in new:
            if tok in self.eos_ids:
                break
            keep.append(tok)
        # Cut after the completed 'Final answer:' line: the shortest token prefix that covers it.
        full = self.tokenizer.decode(keep, skip_special_tokens=True)
        m = FINAL_LINE_RE.search(full)
        if m:
            target = m.end()
            for k in range(1, len(keep) + 1):
                if len(self.tokenizer.decode(keep[:k], skip_special_tokens=True)) >= target:
                    keep = keep[:k]
                    break
        token_lp = [
            float(torch.log_softmax(out.logits[step][0].float(), dim=-1)[tok])
            for step, tok in enumerate(keep)
        ]
        text = self.tokenizer.decode(keep, skip_special_tokens=True)
        scores = TokenScores(
            tokens=tuple(self.tokenizer.convert_ids_to_tokens(keep)),
            logprobs=tuple(token_lp),
            offsets=(),
            n_prompt_tokens=len(prompt),
        )
        return text, scores

    def _final_answer_stop(self, prompt_len: int):
        """Stop as soon as a 'Final answer: <...>' line is complete (saves decoding time)."""
        from transformers import StoppingCriteria, StoppingCriteriaList

        torch, tokenizer = self.torch, self.tokenizer

        class FinalAnswerStop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                text = tokenizer.decode(input_ids[0, prompt_len:], skip_special_tokens=True)
                done = FINAL_LINE_RE.search(text) is not None
                return torch.full((input_ids.shape[0],), done, dtype=torch.bool)

        return StoppingCriteriaList([FinalAnswerStop()])

    def _response_enc(self, response: str) -> tuple[list[int], tuple[tuple[int, int], ...]]:
        enc = self.tokenizer(response, add_special_tokens=False, return_offsets_mapping=True)
        return enc["input_ids"], tuple(tuple(o) for o in enc["offset_mapping"])

    def _gather(self, logits, resp: list[int]) -> tuple[float, ...]:
        """log-probs of resp given logits whose row k predicts resp[k]."""
        torch = self.torch
        lp = torch.log_softmax(logits.float(), dim=-1)
        target = torch.tensor(resp, device=self.device).unsqueeze(1)
        return tuple(float(x) for x in lp.gather(1, target).squeeze(1).tolist())

    def score_variants(
        self,
        base_messages: list[dict[str, str]],
        variants: list[list[dict[str, str]]],
        response: str,
    ) -> tuple[TokenScores, list[TokenScores]]:
        """Score `response` under the base prompt and under each variant prompt.

        One full pass on base prompt + response; each variant then reuses the base key-value
        cache up to its first differing token and only runs the rest. Mathematically identical
        to calling score() on each prompt (up to float rounding); much cheaper when variants
        differ late in the prompt (leave-one-out, substitution).
        """
        import copy

        torch = self.torch
        resp, offsets = self._response_enc(response)
        base_prompt = self.prompt_ids(base_messages)
        base_ids = base_prompt + resp
        with torch.no_grad():
            out = self.model(torch.tensor([base_ids], device=self.device), use_cache=True)
        n0 = len(base_prompt)
        base = TokenScores(
            tokens=tuple(self.tokenizer.convert_ids_to_tokens(resp)),
            logprobs=self._gather(out.logits[0, n0 - 1 : n0 + len(resp) - 1], resp),
            offsets=offsets,
            n_prompt_tokens=n0,
        )
        cache = out.past_key_values
        del out
        results = []
        for messages in variants:
            vprompt = self.prompt_ids(messages)
            vids = vprompt + resp
            common = 0
            for a, b in zip(base_ids, vids):
                if a != b:
                    break
                common += 1
            start = min(common, len(vprompt) - 1)  # must recompute the last prompt position
            c = copy.deepcopy(cache)
            # Negative crop = number of tokens to remove; accepted by old and new transformers.
            c.crop(start - c.get_seq_length())
            with torch.no_grad():
                o = self.model(
                    torch.tensor([vids[start:]], device=self.device),
                    past_key_values=c,
                    use_cache=True,
                )
            first = len(vprompt) - 1 - start  # row predicting resp[0]
            results.append(
                TokenScores(
                    tokens=base.tokens,
                    logprobs=self._gather(o.logits[0, first : first + len(resp)], resp),
                    offsets=offsets,
                    n_prompt_tokens=len(vprompt),
                )
            )
        return base, results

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
    num_threads: int | None = None,
) -> HFModel:
    return HFModel(name, revision, dtype, device, chat_template_kwargs, seed, num_threads)
