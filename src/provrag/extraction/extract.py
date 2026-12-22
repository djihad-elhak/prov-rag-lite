"""Claims with quantity tuples for one generated answer."""
from __future__ import annotations

from provrag.extraction.claims import segment_claims
from provrag.extraction.quantities import extract_quantities
from provrag.schemas import Claim


def entity_of(item_id: str) -> str:
    """Company ticker from a FinQA id such as 'AOS/2004/page_11.pdf-2'."""
    return item_id.split("/")[0]


def extract_claims(context_id: str, item_id: str, response: str) -> list[Claim]:
    claims = []
    for k, (s, e, cites) in enumerate(segment_claims(response)):
        text = response[s:e]
        quantities, calcs = extract_quantities(text, offset=s, entity=entity_of(item_id))
        claims.append(
            Claim(
                claim_id=f"{context_id}#c{k}",
                context_id=context_id,
                item_id=item_id,
                index=k,
                text=text,
                char_start=s,
                char_end=e,
                citations=cites,
                quantities=quantities,
                calculations=calcs,
            )
        )
    return claims
