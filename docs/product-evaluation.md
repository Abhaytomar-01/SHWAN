# Product evaluation and task scheduling

## Tasks

Say or type `Add a task to study Python due tomorrow every week`.
Daily and weekly tasks create their next occurrence when marked done.
An overdue series advances to the next date on or after today.
Reopening and completing the same occurrence does not create another successor.

Use `What's coming up?` for the next seven days including today,
`What's due this week?` for the rest of the current calendar week,
or `What's due next week?` for Monday through Sunday of the following week.
Undated tasks and overdue tasks remain available through their existing views.

## Voice evaluation

Use a locally recorded, uncompressed 16-bit PCM WAV and its expected transcript.

    python -m assistant.evaluate voice sample.wav --reference "Hey Shwan what time is it" --language en

The command reports speech detection, transcription, elapsed time and word error
rate (lower is better). A value above 1 is possible when extra words are inserted.
The supplied recording is not modified. Compare several recordings in quiet and
noisy conditions before drawing conclusions.

## Model latency

With Ollama running and the models installed, run

    SHWAN_ROUTING=on python -m assistant.evaluate models --models llama3.2:3b gemma4:12b --repeats 2

Only configured model names are accepted. Runs are sequential through SHWAN's
model manager. The first run may include loading time. Results report elapsed
time and response length, which do not measure answer quality. Compare answers
separately using the same prompts.

## Adaptive selection

Within a running session, two observed fast-model failures in the same broad
category within five minutes can route later requests in that category to the
heavy model. A successful fast response clears the category's failure count.
Manual model selection still takes precedence. Counters reset when SHWAN exits.
