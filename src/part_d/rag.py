from pyexpat.errors import messages
import sys
from pathlib import Path

sys.path.append(
    str(Path(__file__).resolve().parents[2])
)

import os
import pandas as pd
import chromadb

from chromadb.utils import embedding_functions
def chunk_text(text, size=400, overlap=60):

    chunks = []

    step = size - overlap

    start = 0

    while start + overlap < len(text):

        chunks.append(
            text[start:start + size]
        )

        start += step

    return chunks
import os

policy_dir = "../../data/policies"

for file_name in sorted(os.listdir(policy_dir)):

    with open(
        os.path.join(policy_dir, file_name),
        "r",
        encoding="utf-8"
    ) as f:

        text = f.read()

    chunks = chunk_text(text)

    print(
        file_name,
        len(chunks)
    )
client = chromadb.Client()

embedding_fn = (
    embedding_functions.ONNXMiniLM_L6_V2()
)

collection = client.create_collection(
    name="policies",
    metadata={"hnsw:space": "cosine"},
    embedding_function=embedding_fn
)
documents = []
ids = []
metadatas = []

for file_name in sorted(os.listdir(policy_dir)):

    with open(
        os.path.join(policy_dir, file_name),
        "r",
        encoding="utf-8"
    ) as f:

        text = f.read()

    chunks = chunk_text(text)

    for i, chunk in enumerate(chunks):

        documents.append(chunk)

        ids.append(
            f"{file_name}_{i}"
        )

        metadatas.append(
            {
                "source": file_name,
                "chunk": i
            }
        )

collection.add(
    documents=documents,
    ids=ids,
    metadatas=metadatas
)

print("Chunks stored:", len(ids))
def retrieve(query, k=3):

    result = collection.query(
        query_texts=[query],
        n_results=k
    )

    rows = []

    for metadata, doc, distance in zip(
        result["metadatas"][0],
        result["documents"][0],
        result["distances"][0]
    ):

        rows.append(
            {
                "source": metadata["source"],
                "similarity": round(
                    1 - distance,
                    3
                ),
                "text": doc
            }
        )

    return rows
results = retrieve(
    "Can I get a refund for a failed recharge?"
)

for r in results:

    print(
        r["source"],
        r["similarity"]
    )
eval_df = pd.read_csv(
    "../../data/raw/policy_eval.csv"
)

print(eval_df.columns.tolist())
print(eval_df.head())
answerable = eval_df[
    eval_df["expected_file"].notna()
].copy()

top3_hits = 0
top1_hits = 0

for _, row in answerable.iterrows():

    results = retrieve(
        row["question"]
    )

    top3_sources = [
        r["source"]
        for r in results
    ]

    if row["expected_file"] in top3_sources:
        top3_hits += 1

    if results[0]["source"] == row["expected_file"]:
        top1_hits += 1

print("Top-3 Hits:", top3_hits)
print("Top-1 Hits:", top1_hits)
answerable_scores = []
unanswerable_scores = []

for _, row in eval_df.iterrows():

    results = retrieve(row["question"])

    top1_similarity = results[0]["similarity"]

    if pd.isna(row["expected_file"]):
        unanswerable_scores.append(top1_similarity)
    else:
        answerable_scores.append(top1_similarity)

print(
    "Answerable:",
    min(answerable_scores),
    max(answerable_scores)
)

print(
    "Unanswerable:",
    unanswerable_scores
)
from llm_client import call_llm

THRESHOLD = 0.32


def answer(question):

    results = retrieve(question)

    top1_similarity = results[0]["similarity"]
    print("Top similarity:", top1_similarity)


    if top1_similarity < THRESHOLD:

        return {
            "answer":
                "I don't have enough information to answer that.",
            "sources": []
        }

    context = ""

    for r in results:

        context += (
            f"[{r['source']}]\n"
            f"{r['text']}\n\n"
        )

    messages = [
    {
        "role": "system",
        "content": """POLICY ASSISTANT

Answer using ONLY the context below.
If the answer is not in the context,
say you do not have enough information.
"""
    },
    {
        "role": "user",
        "content":
            f"CONTEXT:\n{context}\n"
            f"QUESTION:\n{question}"
    }
]
    print(messages[1]["content"][-300:])
    print(messages[0]["content"])
    print("=" * 50)
    print(messages[1]["content"][:1000])
    response = call_llm(messages)

    return {
        "answer": response,
        "sources": [
            r["source"]
            for r in results
        ]
    }
print(
    answer(
        "Can I get a refund for a failed recharge?"
    )
)
rows = []

for _, row in eval_df.iterrows():

    results = retrieve(row["question"])

    top1_source = results[0]["source"]
    top1_similarity = results[0]["similarity"]

    rows.append({
        "question": row["question"],
        "expected_file": row["expected_file"],
        "top1_source": top1_source,
        "top1_similarity": top1_similarity
    })

rag_eval = pd.DataFrame(rows)

print(rag_eval.head())
eval_rows = []

for _, row in eval_df.iterrows():

    results = retrieve(row["question"])

    top1_source = results[0]["source"]
    top1_similarity = results[0]["similarity"]

    eval_rows.append({
        "question": row["question"],
        "expected_file": row["expected_file"],
        "top1_source": top1_source,
        "top1_similarity": top1_similarity,
        "hit_at_3": (
            row["expected_file"]
            in [r["source"] for r in results]
            if pd.notna(row["expected_file"])
            else None
        )
    })

rag_eval = pd.DataFrame(eval_rows)

rag_eval.to_csv(
    "../../outputs/rag_eval.csv",
    index=False
)

print("rag_eval.csv created")
print(rag_eval.shape)