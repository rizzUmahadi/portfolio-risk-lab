"""Ask the Lab: a Claude-powered assistant that answers only from numbers the
app has already calculated, and a code-based checker that verifies them.

    facts.py   risk results -> numbered facts (F1, F2, ...)
    ask.py     the prompt and the Claude call (the client is passed in)
    check.py   pulls every number out of an answer and matches it to a fact

Claude writes, code verifies: the model never gets the last word on a number.
Nothing here calls the network unless you pass it a real Anthropic client.
"""
