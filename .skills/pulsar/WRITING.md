# Writing for the human

This binds every text a person reads: the report, a question in `ready-for-human`, a pull request description, a milestone, the title and body of an issue, and what a pulsar skill says to the user. The person reads it once, in the morning, with no memory of your session. Text between agents (records, claims) follows `.skills/pulsar/RECORD.md`.

The style is Simplified Technical English (ASD-STE100), relaxed on one point: **a simple sentence must not cost a fact.** The rules below make text quick to read. They never make it less exact.

## Sentences

- One fact or one instruction in each sentence. 20 words at most.
- Active voice, present tense: "The test fails on empty input", not "a failure was observed".
- One word for one thing. A name you used stays the same to the end.
- Say the thing itself: the number, the file, the command, the exact error line. "Some tests fail" hides what "3 of 41 tests fail, all in `tests/test_io.py`" shows.
- Words that carry no fact come out: "basically", "in order to", "it is worth noting".

## Exact before simple

- A technical term stays: `race condition`, `squash-merge`, the name of a function. Do not swap it for a plain word that means less.
- When a sentence of 20 words cannot hold the fact, write two sentences. Do not drop the half that did not fit.
- A cause, a condition or a limit is part of the fact: "fails when the file is empty", not "fails sometimes".
- What you did not check, say: "not run on Python 3.13". A reader takes silence for "checked".
- If a short version would lead the person to a wrong decision, it is too short.

## Shape

- The conclusion comes first. The first line answers "what happened?" or "what do you need from me?".
- Three or more parallel items are a list. Each item is one line.
- A paragraph is three sentences at most.
- A detail stays, one level down: after the line it supports, or behind its `#<n>` or link. Short does not mean vague.
- A question to the human names the options and what each one costs. It can be answered in one line.

## Before you send

A hook counts what can be counted: words in a sentence, sentences in a paragraph. It leaves out code, tables, links and quotes. It sends a text back twice at most, and it cannot tell whether a text is clear.

Read the text as the person will. Each line must still mean something to someone who did not see your session. A label you invented while working is replaced by what it stands for.
