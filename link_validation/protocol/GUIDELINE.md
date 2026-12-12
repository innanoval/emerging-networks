# Annotation guideline: is this paper–concept link correct?

*For annotators. Version 0.2, 1 December 2026. About 30–40 seconds per link.*

## Your task

An automatic tool linked each paper to a Wikipedia concept. Using **only the title and abstract shown**, decide whether the text refers to **this concept itself**.

For each row you see:
- the paper's title and abstract;
- the concept's name, English label, aliases (other names listed by Wikidata) and a one-line description;
- a link to the concept's Wikipedia page.

Open the page when you are unsure what the concept is.

**Work alone, don't discuss rows with the other annotator, and don't look anything up about the paper itself.**

## The three answers

| Answer | Choose it when | Then also fill in |
|---|---|---|
| **correct** | The text refers to this concept: by its name, a plural or other inflection, one of the listed aliases, or an abbreviation that the text defines or that is clear in context. A single brief mention is enough. | **Supporting phrase**: copy the words that refer to the concept |
| **wrong** | The text refers to something else, or plainly does not mention the concept (see the cases below). | **Note**: a few words on what the text actually means |
| **cannot_tell** | The text is there but can't settle it, e.g. an ambiguous acronym that is never expanded, in a record with only a title. | **Note**: what is missing |

Use **cannot_tell** sparingly. If the text clearly does or clearly doesn't refer to the concept, choose *correct* or *wrong*, even if the link feels unimportant.

## Decision rules

| Situation | Answer | Example |
|---|---|---|
| Name, alias or inflection | correct | "driverless cars" → *Self-driving car* (alias) |
| Abbreviation, defined or clear in context | correct | "LLMs" in an abstract about chatbots → *Large language model* |
| Same word, different meaning | wrong | "students' attention in class" → *Attention (machine learning)* |
| Related but different concept | wrong | "Markov random fields" → *Markov chain* |
| Related concept, **and** the concept itself is also referred to | correct | "Markov chain Monte Carlo… re-running the Markov chain" → *Markov chain* |
| Broader concept only | wrong | "autonomous vehicles and mobile robots in logistics" → *Self-driving car* |
| Narrower concept or a named instance only | wrong | "ResNet-50" alone → *Convolutional neural network* |
| Concept implied but never referred to | wrong | a paper on image classifiers that never mentions neural networks → *Artificial neural network* |
| Ambiguous, and the context can't resolve it | cannot_tell | title only: "A CNN approach to news retrieval" → *Convolutional neural network* |

**Aliases come from Wikidata and decide synonyms.** If a phrase is listed as an alias, treat it as the concept's name. If it isn't listed, judge whether it is a standard name for the same thing, not just a related idea.

## Practical notes

- About a third of papers have **no abstract**. Judge from the title alone. That often means *cannot_tell*, but not always: "Large language models for code review" is clearly *correct* for *Large language model*.
- Long abstracts are cut at 6,000 characters and marked "[...]". Judge from what is shown.
- Non-English concept names are shown as they are. Use the Wikipedia link to understand them.
- If a row is broken (garbled text, empty title and abstract), choose *cannot_tell* and write "broken input" in the note.
- Keep going at a steady pace. If you are stuck on a row for over a minute, choose your best answer and add a note.

## Calibration

Before the real sheet, both annotators label the same 20 practice rows. They then compare answers with the coordinator and settle any rule that was unclear. Rules added in this session are appended below, with the date.

### Rules added during calibration

*(none yet)*
