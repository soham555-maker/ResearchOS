"""
Live end-to-end smoke test — the Day 5 milestone check.

Runs four questions chosen to exercise one behavior each, at temperature 0.0
so transcripts are comparable across runs:

  1. table-grounding : the answer's number must come from the BLEU table
                       chunk, cited with a page
  2. pair precision  : a same-topic-pair question (BERT vs Transformer) must
                       cite the right paper of the pair
  3. text grounding  : a plain conceptual question, cited
  4. refusal         : an out-of-corpus question must be declined, not
                       answered from the model's own training data

This script needs a live GROQ_API_KEY (free: https://console.groq.com/keys,
paste into .env — see .env.example). It makes exactly 4 API calls.

What to check BY HAND in each transcript (this is inspection, not assertion —
see test_rag.py's docstring for why the two are split):
  - numbers copied from the cited block, not invented
  - each [n] actually supports the claim it's attached to
  - no phantom-citation warnings
  - transcript 4 refuses instead of explaining Raft from memory

Run:  python smoke_rag.py
Then paste the best transcripts into docs/rag.md §"transcripts".
"""

from engine.rag import GenerationConfig, answer, make_client, print_result
from engine.retrieval import load_default_retriever

QUESTIONS = [
    ("table-grounding",
     "What BLEU score did the Transformer achieve on the WMT 2014 "
     "English-to-German translation task?"),
    ("pair precision",
     "How does BERT's masked language model pre-training objective work?"),
    ("text grounding",
     "How does layer normalization differ from batch normalization?"),
    ("refusal",
     "How does the Raft consensus algorithm elect a leader after a node "
     "failure?"),
]


def main():
    client = make_client()  # fails with instructions if the key is missing
    print("Loading index + embedding model...")
    retriever = load_default_retriever()
    config = GenerationConfig(temperature=0.0)  # reproducible transcripts

    for i, (label, question) in enumerate(QUESTIONS, start=1):
        print("\n" + "#" * 74)
        print(f"# {i}/4  [{label}]  {question}")
        print("#" * 74)
        result = answer(question, retriever, client, config)
        print_result(result)

    print("\n" + "=" * 74)
    print("Smoke run complete. Review the four transcripts against the "
          "checklist in this file's docstring.")


if __name__ == "__main__":
    main()
