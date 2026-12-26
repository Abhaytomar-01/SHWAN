# Applying SHWAN Intelligence Engine v1

This patch was prepared against the `shwan-source.zip` source snapshot supplied for review.

## Before applying

From the SHWAN project root, make a source backup (do not include the private memory database in any upload):

```bash
mkdir -p /tmp/shwan-pre-intelligence-backup
cp assistant/core.py assistant/main.py /tmp/shwan-pre-intelligence-backup/
```

## Apply

Extract `shwan-intelligence-v1.zip` into the SHWAN project root and allow it to replace `assistant/core.py` and `assistant/main.py`. It adds `assistant/intelligence/` and `assistant/intelligence/test_intelligence.py`.

The archive intentionally does not contain or modify `memory/`, your database, backups, credentials, `.venv`, or the existing `tools/` implementation.

## Verify

Run from the SHWAN project root with your virtual environment active:

```bash
python -m py_compile assistant/main.py assistant/core.py assistant/intelligence/*.py
python -m unittest -v tools.test_registry tools.test_approval tools.test_action_engine assistant.intelligence.test_intelligence
```

Expected result for this source snapshot: **47 tests pass**.

Then start SHWAN:

```bash
python -m assistant.main
```

Try a normal conversational request first, then:

```text
what time is it?
```

The lightweight router should handle the time request directly. Other natural-language requests are passed through the Intelligence Engine and local Ollama model.

## Current v1 boundaries

- The engine supports a maximum of five planned steps.
- The model can only propose tools already registered in `ToolRegistry`.
- The trusted Core validates every proposed tool and its arguments through the existing Action Engine.
- Restricted and sensitive actions use the existing explicit terminal approval prompts.
- Execution stops after the first rejected, unapproved, or failed step.
- Intermediate tool results are recorded and included in the final response, but v1 does not yet dynamically re-plan later steps based on earlier results.
- No shell execution, arbitrary Python execution, voice interface, browser automation, or computer-use tools are added in this milestone.
