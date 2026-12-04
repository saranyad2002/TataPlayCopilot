import sys
import json
from pathlib import Path
from typing import Optional, Literal

sys.path.append(
    str(Path(__file__).resolve().parents[2])
)

import pandas as pd
import mock_llm

from pydantic import BaseModel, Field, ValidationError

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from llm_client import call_llm

class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(
        ge=1,
        le=5
    )

    wants_refund: bool
    print("TEST 1")

obj = TicketRecord(
    subscriber_id="TP001",
    category="billing",
    urgency="3",
    wants_refund=True
)

print(obj)
print(type(obj.urgency))
print("\nTEST 2")

try:

    TicketRecord(
        subscriber_id="TP001",
        category="billing",
        urgency=9,
        wants_refund=False
    )

except ValidationError as e:

    for err in e.errors():

        print("FIELD:", err["loc"])
        print("TYPE :", err["type"])
        print("\nTEST 3")

try:

    TicketRecord(
        subscriber_id="TP001",
        category="refund",
        urgency=3,
        wants_refund=True
    )

except ValidationError as e:

    for err in e.errors():

        print("FIELD:", err["loc"])
        print("TYPE :", err["type"])
parser = PydanticOutputParser(
pydantic_object=TicketRecord
)

print(
    parser.get_format_instructions()[:300]
)
def llm_fn(prompt_value):

    messages = []

    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    for msg in prompt_value.to_messages():

        messages.append({
            "role": role_map[msg.type],
            "content": msg.content
        })

    return call_llm(messages)
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """TICKET EXTRACTOR

{format_instructions}
"""
    ),
    ("human", "{ticket}")
]).partial(
    format_instructions=
    parser.get_format_instructions()
)

chain = (
    prompt
    | llm_fn
    | parser
)
tickets = pd.read_csv(
    "../../data/raw/tickets.csv"
)

mock_llm.reset()

result = chain.invoke(
    {
        "ticket": tickets.iloc[0]["text"]
    }
)

print(result)
tickets = pd.read_csv(
    "../../data/raw/tickets.csv"
)

print(len(tickets))
from langchain_core.exceptions import OutputParserException
def extract_ticket(ticket_text):

    conversation = [
        {
            "role": "system",
            "content":
                "TICKET EXTRACTOR\n\n"
                + parser.get_format_instructions()
        },
        {
            "role": "user",
            "content": ticket_text
        }
    ]

    for attempt in range(3):

        try:

            response = call_llm(conversation)

            record = parser.parse(response)

            return (
                record,
                attempt + 1,
                "valid"
            )

        except OutputParserException as e:

            if attempt == 2:

                return (
                    None,
                    3,
                    "manual_review"
                )

            conversation.append({
                "role": "assistant",
                "content": response
            })

            conversation.append({
                "role": "user",
                "content": f"VALIDATION ERROR: {str(e)}"
            })
mock_llm.reset()

results = []

for _, row in tickets.iterrows():

    record, attempts, status = extract_ticket(
        row["text"]
    )

    results.append({
        "ticket_id": row["ticket_id"],
        "status": status,
        "attempts": attempts,
        "record": (
            record.model_dump()
            if record
            else None
        )
    })

print("Processed:", len(results))

first_attempt = sum(
    r["status"] == "valid" and r["attempts"] == 1
    for r in results
)

one_retry = sum(
    r["status"] == "valid" and r["attempts"] == 2
    for r in results
)

manual_review = sum(
    r["status"] == "manual_review"
    for r in results
)

print("First Attempt:", first_attempt)
print("After Retry:", one_retry)
print("Manual Review:", manual_review)

import json

with open(
    "../../outputs/ticket_extractions.jsonl",
    "w",
    encoding="utf-8"
) as f:

    for row in results:

        f.write(
            json.dumps(row)
            + "\n"
        )

print("ticket_extractions.jsonl created")