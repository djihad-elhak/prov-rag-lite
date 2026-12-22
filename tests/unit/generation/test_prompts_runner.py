import pytest

from provrag.generation.model import TokenScores
from provrag.generation.prompts import build_messages
from provrag.generation.review import loose_answer_match, review, summarise, to_markdown
from provrag.generation.runner import model_slug, output_path, run_generation, select_contexts
from provrag.schemas import Context, Generation, GenerationConfig, Passage
from provrag.utils.io import read_jsonl


def ctx(item="A-1", split="dev", gold=0.2):
    return Context(
        item_id=item, split=split, n=3, question="what is the growth?",
        passages=(
            Passage("P1", "text_4", "text", "costs were 7 .", False),
            Passage("P2", "text_0", "text", "revenue was 120 in 2020 .", True),
            Passage("P3", "text_1", "text", "revenue was 100 in 2019 .", True),
        ),
        gold_program="subtract(120, 100), divide(#0, 100)", gold_answer=gold, strategy="overlap",
    )


class FakeModel:
    name = "fake/Fake-1B"

    def __init__(self):
        self.calls = 0

    def generate(self, messages, max_new_tokens):
        self.calls += 1
        return "Revenue rose from 100 to 120 [P2][P3]. That is 20.0% [P2].\nFinal answer: 20.0%", -3.0

    def score(self, messages, response):
        return TokenScores(("a", "b"), (-1.0, -2.0), ((0, 1), (1, 2)), 50)

    def generate_scored(self, messages, max_new_tokens):
        text, _ = self.generate(messages, max_new_tokens)
        return text, TokenScores(("a", "b", "c"), (-1.0, -1.5, -0.5), (), 50)


def cfg(tmp_path, **kw):
    return GenerationConfig(
        model_name="fake/Fake-1B", revision=None, dtype="float32", device="cpu",
        chat_template_kwargs={}, max_new_tokens=64, prompt_version="v1", seed=13,
        contexts=("x.jsonl",), split="dev", limit=None, output_dir=str(tmp_path), **kw,
    )


def test_messages_list_all_passages_with_ids():
    msgs = build_messages(ctx())
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    last = msgs[-1]["content"]
    assert "[P1] costs were 7 ." in last and "[P3] revenue was 100 in 2019 ." in last
    assert last.endswith("Question: what is the growth?")


def test_messages_exclude_keeps_other_ids():
    last = build_messages(ctx(), exclude=frozenset({"P2"}))[-1]["content"]
    assert "[P2]" not in last and "[P1]" in last and "[P3]" in last


def test_unknown_prompt_version():
    with pytest.raises(ValueError):
        build_messages(ctx(), "v9")


def test_select_contexts():
    cs = [ctx("a", "dev"), ctx("b", "eval"), ctx("c", "dev")]
    assert [c.item_id for c in select_contexts(cs, "dev", None)] == ["a", "c"]
    assert [c.item_id for c in select_contexts(cs, "all", 2)] == ["a", "b"]
    with pytest.raises(ValueError):
        select_contexts(cs, "test", None)


def test_output_path_and_slug():
    assert model_slug("Qwen/Qwen3-4B-Instruct-2507") == "Qwen3-4B-Instruct-2507"
    p = output_path("out", "data/interim/contexts/finqa_lite_v1_n6.jsonl", "Qwen/Qwen3-4B", "v1")
    assert p.name == "finqa_lite_v1_n6__Qwen3-4B__v1.jsonl"


def test_run_is_resumable(tmp_path):
    model, out = FakeModel(), tmp_path / "gen.jsonl"
    contexts = [ctx("a"), ctx("b")]
    assert run_generation(model, contexts, cfg(tmp_path), out, "abc123") == 2
    assert run_generation(model, contexts + [ctx("c")], cfg(tmp_path), out, "abc123") == 1
    assert model.calls == 3
    rows = list(read_jsonl(out))
    assert [r["item_id"] for r in rows] == ["a", "b", "c"]
    g = Generation.from_dict(rows[0])
    assert g.response_logprob == -3.0 and g.generation_logprob == -3.0
    assert g.git_commit == "abc123" and g.model == "fake/Fake-1B" and len(g.context_hash) == 64


def test_decoder_scores_skip_rescoring(tmp_path):
    out = tmp_path / "gen.jsonl"
    run_generation(FakeModel(), [ctx("a")], cfg(tmp_path, rescore=False), out, "abc")
    g = Generation.from_dict(next(read_jsonl(out)))
    assert g.logprob_source == "decoder"
    assert g.response_tokens == ("a", "b", "c") and g.response_logprob == -3.0


def test_select_contexts_offset():
    cs = [ctx("a"), ctx("b"), ctx("c"), ctx("d")]
    assert [c.item_id for c in select_contexts(cs, "dev", 2, offset=1)] == ["b", "c"]


def test_non_finite_scores_stop_the_run(tmp_path):
    class NanModel(FakeModel):
        def score(self, messages, response):
            return TokenScores(("a",), (float("nan"),), ((0, 1),), 5)

    with pytest.raises(FloatingPointError):
        run_generation(NanModel(), [ctx("a")], cfg(tmp_path), tmp_path / "g.jsonl", "abc")
    assert not (tmp_path / "g.jsonl").exists()


def test_old_records_default_to_rescore():
    d = Generation(
        context_id="a#n3", item_id="a", n=3, context_hash="h", model="m", prompt_version="v1",
        decoding={}, response="r", response_tokens=("r",), token_logprobs=(-1.0,),
        response_logprob=-1.0, generation_logprob=-1.0, n_prompt_tokens=5, seconds=1.0,
        seed=13, git_commit="c",
    ).to_dict()
    del d["logprob_source"]
    assert Generation.from_dict(d).logprob_source == "rescore"


def test_review_and_report(tmp_path):
    out = tmp_path / "gen.jsonl"
    run_generation(FakeModel(), [ctx("a")], cfg(tmp_path), out, "abc")
    g = Generation.from_dict(next(read_jsonl(out)))
    r = review(ctx("a"), g)
    assert r.parses and r.cites_gold and not r.cites_distractor and r.correct
    s = summarise([r])
    assert s["parse_rate"] == 1.0 and s["loose_accuracy"] == 1.0
    assert "## a#n3 (dev)" in to_markdown([r], "t")
    with pytest.raises(ValueError):
        review(ctx("other"), g)


@pytest.mark.parametrize("value, gold, ok", [
    (20.0, 0.2, True), (0.2, 0.2, True), (34.0, 0.34011, True), (25.0, 0.2, False),
    (None, 0.2, False), (1.0, "yes", False), (0.0, 0.0, True),
])
def test_loose_answer_match(value, gold, ok):
    assert loose_answer_match(value, gold) is ok
