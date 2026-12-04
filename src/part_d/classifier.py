import sys
from pathlib import Path

sys.path.append(
    str(Path(__file__).resolve().parents[2])
)

import pandas as pd
import mock_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm_client import call_llm
tickets = pd.read_csv(
    "../../data/raw/tickets.csv"
)

tickets = tickets[
    tickets["text"] != "..."
].copy()

print(len(tickets))
def llm_fn(prompt_value):

    messages = []

    for msg in prompt_value.to_messages():

        role_map = {
            "system": "system",
            "human": "user",
            "ai": "assistant"
        }

        messages.append({
            "role": role_map[msg.type],
            "content": msg.content
        })

    return call_llm(messages)


weak_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "TICKET CLASSIFIER. Classify the ticket."),
    ("human", "{ticket}")
])

weak_chain = (
    weak_prompt
    | llm_fn
    | StrOutputParser()
)
mock_llm.reset()

result = weak_chain.invoke(
    {
        "ticket": tickets.iloc[0]["text"]
    }
)

print(result)
strong_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """TICKET CLASSIFIER

You are a ticket classification assistant.

Classify the ticket into exactly one label:

billing
signal
plan_change
cancellation

Respond with ONLY the label.

Do not explain.
Do not create new labels.
"""
    ),
    ("human", "{ticket}")
])

strong_chain = (
    strong_prompt
    | llm_fn
    | StrOutputParser()
)
result = strong_chain.invoke(
    {
        "ticket": tickets.iloc[0]["text"]
    }
)

print(result)
valid_labels = {
    "billing",
    "signal",
    "plan_change",
    "cancellation"
}

mock_llm.reset()

predictions = []

for ticket in tickets["text"]:
    pred = strong_chain.invoke(
        {"ticket": ticket}
    ).strip()

    predictions.append(pred)

valid_count = sum(
    p in valid_labels
    for p in predictions
)

correct = (
    pd.Series(predictions).reset_index(drop=True)
    == tickets["true_category"].reset_index(drop=True)
).sum()

print("Valid:", valid_count)
print("Correct:", correct)
print(
    "Accuracy:",
    round(correct / len(tickets) * 100, 2)
)

few = pd.read_csv(
    "../../data/raw/few_shot_examples.csv"
)

examples = ""

for _, row in few.iterrows():

    examples += (
        f"Ticket: {row['text']}\n"
        f"Label: {row['label']}\n\n"
    )

few_shot_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        f"""TICKET CLASSIFIER

You are a ticket classification assistant.

Classify the ticket into exactly one label:

billing
signal
plan_change
cancellation

Respond with ONLY the label.
Do not explain.
Do not create new labels.

{examples}
"""
    ),
    ("human", "{ticket}")
])

few_shot_chain = (
    few_shot_prompt
    | llm_fn
    | StrOutputParser()
)

mock_llm.reset()

few_predictions = []
examples = "\n\n".join(
    [
        f"Ticket: {row['text']}\nLabel: {row['label']}"
        for _, row in few.iterrows()
    ]
)
few["text"] = few["text"].astype(str).str.replace("<br>", " ", regex=False)
tickets["text"] = (
    tickets["text"]
    .astype(str)
    .str.replace("<br>", " ", regex=False)
)

for i, ticket in enumerate(tickets["text"][:10]):

    pred = few_shot_chain.invoke(
        {"ticket": ticket}
    ).strip()

    #print(i, pred)
    #print(examples[:500])
    #print("Example count:", len(few))


    few_predictions.append(pred)

#print("TEST FEW SHOT")

result = few_shot_chain.invoke(
    {"ticket": tickets.iloc[0]["text"]}
)

print(result)

mock_llm.reset()

few_predictions = []

for ticket in tickets["text"]:

    pred = few_shot_chain.invoke(
        {"ticket": ticket}
    ).strip()

    few_predictions.append(pred)

few_correct = sum(
    p == t
    for p, t in zip(
        few_predictions,
        tickets["true_category"]
    )
)

print("Few-shot Correct:", few_correct)

print(
    "Few-shot Accuracy:",
    round(
        few_correct / len(tickets) * 100,
        2
    )
)
output = pd.DataFrame({
    "ticket_id": tickets["ticket_id"],
    "true_category": tickets["true_category"],
    "zero_shot": predictions,
    "few_shot": few_predictions
})

output.to_csv(
    "../../outputs/ticket_classification.csv",
    index=False
)

print("ticket_classification.csv created")