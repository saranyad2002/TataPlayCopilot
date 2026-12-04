import sys
from pathlib import Path

sys.path.append(
    str(Path(__file__).resolve().parents[2])
)
import mock_llm

from llm_client import call_llm

mock_llm.reset()

response = call_llm(
    [
        {
            "role": "user",
            "content": "Hello"
        }
    ]
)

print(response)