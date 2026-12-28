"""The agent as a LangGraph state graph.

    plan -> search -> answer -> check -+-> end
              ^                        |
              +------- rewrite <-------+   at most `retries` times

`plan` and `retries` can each be switched off, so every part can be measured alone. With both off
the graph does what `Answerer` does. The model only chooses search queries. It has no other tool,
so text inside a document cannot make it do anything else.
"""

import itertools
import time
from dataclasses import dataclass, field, replace
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from ..llm import LLM, LLMError
from ..rag.answer import Answer, Answerer, Search
from ..rag.passages import Passage
from .prompts import PLAN, REWRITE, TECHNICAL, Plan, Queries, rewrite_prompt

MAX_QUERIES = {"plan": 3, "rewrite": 2}


class State(TypedDict):
    question: str
    queries: list[str]  # to run next
    tried: list[str]
    passages: list[Passage]  # what the next answer is written from
    answer: Answer | None
    problems: list[str]
    retries: int
    steps: list[dict]  # what happened, for the trace


@dataclass
class Outcome:
    answer: Answer
    problems: list[str]
    tried: list[str]
    retries: int
    steps: list[dict] = field(default_factory=list)

    @property
    def shown(self) -> bool:
        return self.answer.supported


def interleave(rankings: list[list[Passage]], limit: int) -> list[Passage]:
    """First of each list, then second of each, without repeats."""
    chosen: dict[str, Passage] = {}
    for tier in itertools.zip_longest(*rankings):
        for p in tier:
            if p and len(chosen) < limit:
                chosen.setdefault(p.chunk_id, p)
    return list(chosen.values())


def tidy(queries: list[str], tried: list[str], limit: int) -> list[str]:
    """Without blanks, repeats and queries that were tried, whatever the model returned."""
    seen = {q.casefold().strip() for q in tried}
    kept = []
    for query in (q.strip() for q in queries):
        if query and query.casefold() not in seen:
            seen.add(query.casefold())
            kept.append(query)
    return kept[:limit]


class Agent:
    """`k` passages go into the first answer. A retry adds up to `extra` new ones, so that what
    was already found is not lost. `technical` adds a search in technical words when a question
    uses everyday ones; `complete` and `checklist` are explained in `Answerer`."""

    def __init__(
        self,
        search: Search,
        llm: LLM,
        reviewer: LLM | None = None,
        plan: bool = True,
        retries: int = 1,  # a second retry gained 1 of 120 answers, see docs/step-7-agent.md
        k: int = 8,
        extra: int = 6,
        technical: bool = False,
        complete: bool = False,
        checklist: bool = False,
    ):
        self.search, self.llm, self.k, self.extra = search, llm, k, extra
        self.use_plan, self.max_retries = plan, retries
        self.technical = technical
        self.answerer = Answerer(search, llm, k, reviewer, complete, checklist)
        self.graph = self._build()

    def _build(self):
        graph = StateGraph(State)
        for name in ("plan", "find", "write", "rewrite"):
            graph.add_node(name, getattr(self, name))
        graph.add_edge(START, "plan")
        graph.add_edge("plan", "find")
        graph.add_edge("find", "write")
        graph.add_conditional_edges("write", self.next_step, {"rewrite": "rewrite", "end": END})
        # No new query means that searching again would find the same passages.
        graph.add_conditional_edges(
            "rewrite", lambda s: "find" if s["queries"] else "end", {"find": "find", "end": END}
        )
        return graph.compile()

    def _queries(
        self, system: str, user: str, tried: list[str], step: str, schema: type[Queries] = Queries
    ) -> tuple[list, dict]:
        """Queries from the model. If it fails, the agent goes on without them."""
        try:
            reply = self.llm.generate(system, user, schema)
        except LLMError as e:
            return [], {"step": step, "error": str(e)}
        queries = tidy(reply.output.queries, tried, MAX_QUERIES[step])
        return queries, {
            "step": step,
            "queries": queries,
            **({"technical": reply.output.technical} if schema is Plan else {}),
            "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens,
            "seconds": reply.seconds,
        }

    def plan(self, state: State) -> dict:
        if not self.use_plan:
            return {"queries": [state["question"]]}
        system, schema = (PLAN + TECHNICAL, Plan) if self.technical else (PLAN, Queries)
        user = f"Question: {state['question']}"
        queries, step = self._queries(system, user, [], "plan", schema)
        # The question itself is always searched too, in case the split loses something.
        queries = [state["question"]] if len(queries) < 2 else [state["question"], *queries]
        queries += tidy([step.get("technical", "")], queries, 1)
        return {"queries": queries, "steps": [*state["steps"], step]}

    def find(self, state: State) -> dict:
        started = time.perf_counter()
        limit = self.k if not state["passages"] else self.extra
        rankings = [self.search.search(q, self.k) for q in state["queries"]]
        have = {p.chunk_id for p in state["passages"]}
        new = interleave([[p for p in r if p.chunk_id not in have] for r in rankings], limit)
        step = {
            "step": "search",
            "queries": state["queries"],
            "found": [p.chunk_id for p in new],
            "seconds": time.perf_counter() - started,
        }
        return {
            "passages": [*state["passages"], *new],
            "tried": [*state["tried"], *state["queries"]],
            "queries": [],
            "steps": [*state["steps"], step],
        }

    def write(self, state: State) -> dict:
        answer = self.answerer.ask_over(state["question"], state["passages"])
        problems = answer.problems if answer.answered else ["the passages lack the answer"]
        if answer.answered and not answer.citations:
            problems = [*problems, "no valid citation"]
        step = {
            "step": "answer",
            "answer": answer.text,
            "answered": answer.answered,
            "problems": problems,
            "passages": len(state["passages"]),
            "input_tokens": answer.input_tokens,
            "output_tokens": answer.output_tokens,
            "seconds": answer.llm_seconds,
        }
        return {"answer": answer, "problems": problems, "steps": [*state["steps"], step]}

    def next_step(self, state: State) -> str:
        again = state["problems"] and state["retries"] < self.max_retries
        return "rewrite" if again else "end"

    def rewrite(self, state: State) -> dict:
        user = rewrite_prompt(
            state["question"],
            state["tried"],
            state["answer"].text,
            state["problems"],
            state["passages"],
        )
        queries, step = self._queries(REWRITE, user, state["tried"], "rewrite")
        steps = [*state["steps"], step]
        return {"queries": queries, "retries": state["retries"] + 1, "steps": steps}

    def ask(self, question: str) -> Outcome:
        start = State(
            question=question,
            queries=[],
            tried=[],
            passages=[],
            answer=None,
            problems=[],
            retries=0,
            steps=[],
        )
        # Every round has 3 nodes. The limit is a second guard, besides `retries`.
        end = self.graph.invoke(start, {"recursion_limit": 6 + 3 * self.max_retries})
        # The time of all rounds, not only the last. As in Answerer, the review is not counted.
        times = {True: 0.0, False: 0.0}
        for step in end["steps"]:
            times[step["step"] == "search"] += step.get("seconds", 0)
        answer = replace(end["answer"], search_seconds=times[True], llm_seconds=times[False])
        return Outcome(answer, end["problems"], end["tried"], end["retries"], end["steps"])
