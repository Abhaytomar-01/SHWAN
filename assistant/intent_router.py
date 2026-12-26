
import re


class IntentRouter:

    def __init__(self, registry):

        self.registry = registry

        self.intent_patterns = {

            "get_time": [
                r"\bwhat time is it\b",
                r"\bcurrent time\b",
                r"\btell me the time\b",
                r"\btime right now\b",
                r"\bwhat's the time\b",
                r"\bwhat is the time\b",
                r"\bcurrent date and time\b",
            ],

            "exit": [
                r"\bi want to exit\b",
                r"\bi want to quit\b",
                r"\bexit shwan\b",
                r"\bclose shwan\b",
                r"\bquit shwan\b",
                r"\bshut down shwan\b",
                r"\bterminate shwan\b",
                r"\bplease exit\b",
                r"\bplease quit\b",
                r"\bi am done for now\b",
                r"\blet me leave\b",
            ]
        }

    def recognize(self, user_input):

        if not isinstance(user_input, str):
            return None

        text = user_input.lower().strip()

        # Avoid exiting when the user is discussing or rejecting exit.
        exit_negations = [
            r"\bdon't exit\b",
            r"\bdo not exit\b",
            r"\bdon't quit\b",
            r"\bdo not quit\b",
            r"\bnot ready to exit\b",
            r"\bwhat happens if i exit\b",
            r"\bwhat happens when i exit\b",
        ]

        if any(re.search(pattern, text) for pattern in exit_negations):
            return None

        for tool_name, patterns in self.intent_patterns.items():

            if tool_name == "exit":
                for pattern in patterns:
                    if re.search(pattern, text):
                        return {
                            "intent": "exit"
                        }

                continue

            if not self.registry.exists(tool_name):
                continue

            for pattern in patterns:

                if re.search(pattern, text):
                    return {
                        "intent": "tool",
                        "tool_name": tool_name,
                        "arguments": {}
                    }

        return None
