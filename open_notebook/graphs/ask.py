import asyncio
import operator
from typing import Annotated, Any, Callable, Dict, List, Optional

from ai_prompter import Prompter
from langchain_core.output_parsers.pydantic import PydanticOutputParser
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from open_notebook.ai.provision import provision_langchain_model
from open_notebook.domain.notebook import text_search, vector_search
from open_notebook.exceptions import (
    ExternalServiceError,
    IncompleteGenerationError,
    OpenNotebookError,
)
from open_notebook.utils import clean_thinking_content
from open_notebook.utils.error_classifier import classify_error
from open_notebook.utils.text_utils import ThinkingStreamFilter, extract_text_content

# Results pulled from each retriever before fusion. Both lists are ranked, so
# the fusion sees a reasonable candidate pool without over-fetching.
VECTOR_RESULTS = 10
TEXT_RESULTS = 10
# How many fused results reach the answer prompt. Kept at 10 to match the
# vector-only behaviour this replaced (vector_search's own `results` arg).
FUSED_RESULTS = 10
# RRF damping constant from the original paper. 60 is the standard value; it
# flattens the influence of top ranks just enough that a document found by
# *both* retrievers outranks one that merely tops a single list.
RRF_K = 60

# Output budget shared by the three Ask stages (strategy, per-search answers,
# final synthesis). Matches chat and transformations. The previous 2000 cap
# silently truncated answers in token-dense languages and left reasoning
# models with no budget for the visible answer after their thinking (#1221).
ASK_MAX_TOKENS = 8192


class SubGraphState(TypedDict):
    question: str
    term: str
    instructions: str
    results: list  # ranked search hits handed to the answer prompt
    answer: str
    ids: list  # Added for provide_answer function
    notebook_ids: list  # Notebook scope forwarded from ThreadState (#574, #87)


class Search(BaseModel):
    term: str
    instructions: str = Field(
        description="Tell the answeting LLM what information you need extracted from this search"
    )


class Strategy(BaseModel):
    reasoning: str
    searches: List[Search] = Field(
        default_factory=list,
        description="You can add up to five searches to this strategy",
    )


class ThreadState(TypedDict):
    question: str
    strategy: Strategy
    answers: Annotated[list, operator.add]
    final_answer: str
    # Optional notebook scope: when non-empty, every search the strategy fans
    # out runs only against sources/notes linked to these notebooks (#574, #87).
    notebook_ids: list


async def call_model_with_messages(state: ThreadState, config: RunnableConfig) -> dict:
    try:
        parser: PydanticOutputParser[Strategy] = PydanticOutputParser(
            pydantic_object=Strategy
        )
        system_prompt = Prompter(prompt_template="ask/entry", parser=parser).render(  # type: ignore[arg-type]
            data=state  # type: ignore[arg-type]
        )
        model = await provision_langchain_model(
            system_prompt,
            config.get("configurable", {}).get("strategy_model"),
            "tools",
            max_tokens=ASK_MAX_TOKENS,
            structured=dict(type="json"),
        )
        # model = model.bind_tools(tools)
        # First get the raw response from the model
        ai_message = await model.ainvoke(system_prompt)

        # Clean the thinking content from the response
        message_content = extract_text_content(ai_message.content)
        cleaned_content = clean_thinking_content(message_content)

        # Parse the cleaned JSON content
        strategy = parser.parse(cleaned_content)

        # A reasoning model that spends its whole budget thinking returns a
        # syntactically valid strategy with blank search terms. Drop those and
        # fail loudly when nothing usable remains, instead of running empty
        # vector searches and answering "no documents found".
        strategy.searches = [s for s in strategy.searches if s.term.strip()]
        if not strategy.searches:
            raise ExternalServiceError(
                "The strategy model returned no search terms for this question. "
                "This usually means the model spent its output budget on reasoning "
                "or returned an empty response. Pick a different strategy model in "
                "the Ask page's advanced model options, or rephrase the question."
            )

        return {"strategy": strategy}
    except OpenNotebookError:
        raise
    except Exception as e:
        error_class, user_message = classify_error(e)
        raise error_class(user_message) from e


async def trigger_queries(state: ThreadState, config: RunnableConfig):
    return [
        Send(
            "provide_answer",
            {
                "question": state["question"],
                "instructions": s.instructions,
                "term": s.term,
                "notebook_ids": state.get("notebook_ids") or [],
                # "type": s.type,
            },
        )
        for s in state["strategy"].searches
    ]


def _normalize(result: Dict[str, Any], found_by: str) -> Optional[Dict[str, Any]]:
    """Give both retrievers' hits one shape for the prompt.

    vector_search returns `matches` (the matched chunk bodies); text_search
    returns `content` (a highlighted snippet). The prompt renders each result
    dict wholesale, so without this the model would see two different schemas
    in the same list.
    """
    rid = result.get("id")
    if rid is None:
        return None
    matches = result.get("matches")
    if matches is None:
        content = result.get("content")
        matches = [content] if content else []
    elif isinstance(matches, str):
        matches = [matches]
    return {
        "id": str(rid),
        "parent_id": str(result["parent_id"]) if result.get("parent_id") else None,
        "title": result.get("title"),
        "matches": matches,
        "found_by": found_by,
    }


def _rrf_fuse(
    ranked_lists: List[List[Dict[str, Any]]], limit: int
) -> List[Dict[str, Any]]:
    """Reciprocal Rank Fusion over already-ranked result lists.

    Fuses on rank rather than score: cosine similarity (~0..1, clustered near
    the top) and BM25 relevance (unbounded) are not comparable, so any
    score-based merge needs a per-query normalisation that is itself unstable.
    RRF needs no tuning and rewards documents both retrievers agree on.
    """
    scores: Dict[str, float] = {}
    seen: Dict[str, Dict[str, Any]] = {}
    for results in ranked_lists:
        for rank, item in enumerate(results):
            key = item["id"]
            scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + rank + 1)
            if key not in seen:
                seen[key] = item
            else:
                # Prefer whichever record actually carries chunk bodies.
                if not seen[key]["matches"] and item["matches"]:
                    seen[key] = item
                seen[key]["found_by"] = "both"
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [{**seen[key], "score": round(score, 6)} for key, score in ordered[:limit]]


async def _hybrid_search(
    term: str, notebook_ids: Optional[List[str]]
) -> List[Dict[str, Any]]:
    """Run vector and text retrieval concurrently, then fuse with RRF.

    A failure in either retriever degrades to the other rather than failing the
    turn: text search is a recall bonus, and vector search supplies the chunk
    bodies, so losing either should cost quality rather than the answer. Both
    failing is a real outage and is re-raised.
    """
    # gather(return_exceptions=True) yields either a result or the exception,
    # so the elements are Any; bind them explicitly rather than letting mypy
    # try (and fail) to reconcile the two calls' signatures.
    gathered = await asyncio.gather(
        vector_search(term, VECTOR_RESULTS, True, True, notebook_ids=notebook_ids),
        text_search(term, TEXT_RESULTS, True, True, notebook_ids=notebook_ids),
        return_exceptions=True,
    )
    vector_res: Any = gathered[0]
    text_res: Any = gathered[1]

    ranked: List[List[Dict[str, Any]]] = []
    errors: List[BaseException] = []
    for res, found_by in ((vector_res, "vector"), (text_res, "text")):
        if isinstance(res, BaseException):
            errors.append(res)
            continue
        normalized = [_normalize(r, found_by) for r in (res or [])]
        ranked.append([r for r in normalized if r])

    if not ranked:
        # Both retrievers failed — surface it instead of answering from nothing.
        raise errors[0]

    return _rrf_fuse(ranked, FUSED_RESULTS)


async def provide_answer(state: SubGraphState, config: RunnableConfig) -> dict:
    try:
        payload = state
        # Hybrid retrieval: vector (semantic) fused with text (lexical). Text
        # search matches exact terms vector search misses — book titles,
        # identifiers, proper nouns — and needs no embeddings, so it also
        # carries notebooks that have not finished vectorising yet.
        results = await _hybrid_search(state["term"], state.get("notebook_ids") or None)
        if len(results) == 0:
            return {"answers": []}
        payload["results"] = results
        ids = [r["id"] for r in results]
        payload["ids"] = ids
        system_prompt = Prompter(prompt_template="ask/query_process").render(
            data=payload  # type: ignore[arg-type]
        )
        model = await provision_langchain_model(
            system_prompt,
            config.get("configurable", {}).get("answer_model"),
            "tools",
            max_tokens=ASK_MAX_TOKENS,
        )
        ai_message = await model.ainvoke(system_prompt)
        ai_content = clean_thinking_content(extract_text_content(ai_message.content))
        if not ai_content.strip():
            # Nothing left after stripping thinking content — an empty partial
            # answer only pollutes the final synthesis.
            return {"answers": []}
        return {"answers": [ai_content]}
    except OpenNotebookError:
        raise
    except Exception as e:
        error_class, user_message = classify_error(e)
        raise error_class(user_message) from e


def _stream_writer() -> Callable[[Any], None]:
    """Return LangGraph's custom stream writer, or a no-op outside a run.

    get_stream_writer() raises RuntimeError when there is no runnable context —
    which is the case whenever this node is invoked directly (tests, and any
    future caller that runs the node standalone). Streaming is an enhancement,
    so degrade to discarding deltas rather than failing the answer.
    """
    try:
        return get_stream_writer()  # type: ignore[no-any-return]
    except Exception:
        return lambda _payload: None


async def write_final_answer(state: ThreadState, config: RunnableConfig) -> dict:
    try:
        system_prompt = Prompter(prompt_template="ask/final_answer").render(data=state)  # type: ignore[arg-type]
        model = await provision_langchain_model(
            system_prompt,
            config.get("configurable", {}).get("final_answer_model"),
            "tools",
            max_tokens=ASK_MAX_TOKENS,
        )

        # Stream the synthesis so callers can render tokens as they arrive —
        # this node is the last thing to run, so without it the client waits
        # for the entire pipeline before seeing a single character. Emitted as
        # "custom" stream events; a caller that doesn't subscribe sees the same
        # single final_answer it always did.
        writer = _stream_writer()
        think_filter = ThinkingStreamFilter()
        raw_parts: List[str] = []
        streamed = False

        try:
            async for chunk in model.astream(system_prompt):  # type: ignore[attr-defined]
                delta = extract_text_content(chunk.content)
                if not delta:
                    continue
                raw_parts.append(delta)
                clean_delta = think_filter.feed(delta)
                if clean_delta:
                    streamed = True
                    writer({"type": "final_answer_delta", "content": clean_delta})
            tail = think_filter.feed("", final=True)
            if tail:
                streamed = True
                writer({"type": "final_answer_delta", "content": tail})
        except Exception:
            # No usable astream — a provider without streaming support, or a
            # non-chat model. Only safe to fall back while nothing has been
            # emitted: once the caller holds partial text, a second full call
            # would contradict what it already has, so re-raise instead.
            if streamed:
                raise

        # An `astream` that yields nothing at all without raising (a test
        # double, or a provider that quietly ignores the call) is treated as
        # "no streaming support" — otherwise the answer would silently come
        # back empty. Produce it the blocking way instead.
        if not raw_parts:
            ai_message = await model.ainvoke(system_prompt)
            raw_parts = [extract_text_content(ai_message.content)]

        if streamed:
            writer({"type": "final_answer_delta_end"})

        final_content = clean_thinking_content("".join(raw_parts))
        # Upstream's guard (merged 2026-10-04): an empty final answer is an error,
        # not a blank reply. Checked on the CLEANED text so a reasoning-only reply
        # that cleaning empties is caught too, not just a literally blank one.
        if not final_content.strip():
            raise IncompleteGenerationError(
                "The final answer model returned an empty response. Try again, or "
                "pick a different final answer model in the Ask page's advanced "
                "model options."
            )
        return {"final_answer": final_content}
    except OpenNotebookError:
        raise
    except Exception as e:
        error_class, user_message = classify_error(e)
        raise error_class(user_message) from e


agent_state = StateGraph(ThreadState)
agent_state.add_node("agent", call_model_with_messages)
agent_state.add_node("provide_answer", provide_answer)
agent_state.add_node("write_final_answer", write_final_answer)
agent_state.add_edge(START, "agent")
agent_state.add_conditional_edges("agent", trigger_queries, ["provide_answer"])
agent_state.add_edge("provide_answer", "write_final_answer")
agent_state.add_edge("write_final_answer", END)

graph = agent_state.compile()
