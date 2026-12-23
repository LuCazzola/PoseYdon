# Writing for the human

This binds every text a person reads: the report, a question, a pull request, a milestone, an issue, and what a pulsar skill says. The person reads it once, in the morning, and did not see your session. Text between agents follows `.skills/pulsar/RECORD.md`.

The style is Simplified Technical English (ASD-STE100), with one exception: **a simple sentence must not cost a fact.**

## Sentences

- One fact or one instruction in each. 20 words at most.
- Active voice, present tense: "The test fails on empty input", not "a failure was observed".
- One word for one thing, to the end.
- Say the thing itself: the number, the file, the command, the exact error line. "Some tests fail" hides what "3 of 41 tests fail, all in `tests/test_io.py`" shows.
- Take out words with no fact: "basically", "in order to", "it is worth noting".

## Exact before simple

- A technical term stays: `race condition`, `squash-merge`, the name of a function.
- When 20 words cannot hold the fact, write two sentences. Do not drop the half that did not fit.
- A cause, a condition or a limit is part of the fact: "fails when the file is empty", not "fails sometimes".
- Say what you did not check: "not run on Python 3.13". A reader takes silence for "checked".

## Shape

- The conclusion comes first: "what happened?" or "what do you need from me?".
- Three or more parallel items are a list, one line each. A paragraph is three sentences at most.
- A detail stays, one level down: after the line it supports, or behind its `#<n>` or link.
- A question gives its context, and says what follows from each option.

## Before you send

A hook counts the words in a sentence and the sentences in a paragraph. It cannot tell whether a text is clear. So read it as the person will. Replace each label that you invented while you worked by what it stands for.
