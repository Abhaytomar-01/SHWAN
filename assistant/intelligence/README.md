# SHWAN Intelligence Engine v1

This package adds a bounded model-assisted planning and orchestration layer.

## Runtime flow

1. `assistant.main` handles explicit commands and the lightweight `IntentRouter` first.
2. Personal-memory questions remain on the existing local memory path.
3. Other natural-language requests enter `SHWANCore.process_message()`.
4. `TaskPlanner` asks the local Ollama model for strict JSON: either a normal response or a short tool plan.
5. `parse_plan()` validates the plan shape, step count, argument object shape, and JSON-safe values.
6. `ToolSelector` exposes only registered tool definitions. The model cannot create or register tools.
7. The trusted engine checks each proposed tool against the real registry and permission manager. Non-safe actions go through the existing terminal approval flow; the model cannot mint approval grants.
8. `ActionEngine` performs the existing argument validation and execution.
9. Execution stops on the first rejected, unapproved, or failed step.
10. `ResponseGenerator` summarizes only the execution records returned by the Action Engine.

## Limits and boundaries

- Maximum plan length: 5 steps.
- Conversation context: last 12 messages, with each message truncated to 4,000 characters.
- Ollama HTTP requests are restricted to loopback addresses.
- Only `/api/chat` is used by this layer.
- No arbitrary Python, shell, or dynamic code execution is exposed.
- The LLM has no database or memory-engine access.
- Model output is untrusted input and is validated before dispatch.
- The current engine executes a prevalidated sequence in order; it does not yet re-plan based on intermediate tool output.
- Tool handlers must themselves enforce safe filesystem, network, and operating-system boundaries as those tools are added.

## Configuration

`SHWANCore(chat_model=CHAT_MODEL)` selects the Ollama chat model. `SHWANCore(ollama_client=fake_client)` supports deterministic tests and future provider adapters.

Run tests from the project root:

```bash
python -m unittest -v tools.test_registry tools.test_approval tools.test_action_engine assistant.intelligence.test_intelligence
```
