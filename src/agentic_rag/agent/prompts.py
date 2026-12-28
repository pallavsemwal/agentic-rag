"""What the agent asks the language model, apart from the answer and the review themselves."""

from pydantic import BaseModel, Field

from ..rag.passages import Passage

PLAN = """\
You plan the searches for a question about NASA technical reports and standards. The search \
engine returns passages that match one query by keywords and by meaning.

- If one passage could hold the whole answer, return the question unchanged as the only query.
- If the question needs facts about several items, documents or revisions, return one query for \
each, at most 3. Each query must be understandable alone: repeat the names, numbers and \
conditions it needs.
- Never answer the question, and never add a name, number or document that it does not contain."""

TECHNICAL = """

"technical": if the question uses everyday words where a NASA report or standard would use \
technical ones, write the whole question once more as a query in those technical words. Change \
only the wording, not what is asked. If the question already uses technical words, leave it \
empty."""

REWRITE = """\
A search did not find everything that is needed to answer a question about NASA technical \
reports and standards. Write 1 or 2 new queries that look for what is missing.

- The attempt, its problem and the documents found so far are given. Do not repeat a query \
that was tried.
- Ask for one missing fact per query, and name the item, document or revision it is about.
- If everyday words were used, try the technical words that a report or standard would use.
- These are queries, not answers. Do not state a value that you expect to find."""


class Queries(BaseModel):
    queries: list[str] = Field(description="Search queries, most important first")


class Plan(Queries):
    technical: str = Field(description="The question in technical words, or empty")


def rewrite_prompt(
    question: str, tried: list[str], answer: str, problems: list[str], passages: list[Passage]
) -> str:
    found = "\n".join(f"- {h}" for h in dict.fromkeys(p.heading for p in passages))
    return (
        f"Question: {question}\n\nQueries tried:\n"
        + "\n".join(f"- {q}" for q in tried)
        + f"\n\nAttempted answer: {answer}\nProblem: {'; '.join(problems)}\n\n"
        + f"Passages found so far:\n{found or '- none'}"
    )
