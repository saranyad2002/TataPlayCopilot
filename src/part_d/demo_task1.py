import sys
from pathlib import Path

sys.path.append(
    str(Path(__file__).resolve().parents[2])
)

import mock_llm

from llm_client import call_llm

mock_llm.reset()

success = 0

for i in range(30):
    call_llm(
        [
            {
                "role": "user",
                "content": f"hello {i}"
            }
        ]
    )
    success += 1

print("Successful calls:", success)
print("Total post calls:", mock_llm._state["calls"])