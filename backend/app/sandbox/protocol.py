"""One JSON message per line, both ways. Runs inside the sandbox."""

import json
import sys
from collections.abc import Callable
from typing import Any


class Refused(Exception):
    """The file cannot be read, for a reason worth telling the person."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def serve(operations: dict[str, Callable[..., Any]]) -> None:
    # Libraries sometimes print. Only answers may reach the real output.
    answers, sys.stdout = sys.stdout, sys.stderr
    for message in sys.stdin:
        request = json.loads(message)
        try:
            answer = {"ok": operations[request["operation"]](**request["details"])}
        except Refused as refused:
            answer = {"refused": {"code": refused.code, "message": refused.message}}
        except MemoryError:
            answer = {
                "refused": {"code": "too_much_memory", "message": "This page is too large to open."}
            }
        except Exception as error:
            answer = {"failed": type(error).__name__}
        answers.write(json.dumps(answer) + "\n")
        answers.flush()
