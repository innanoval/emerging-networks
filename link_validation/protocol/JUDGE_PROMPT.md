# Instructions for the reference judge

You are a careful expert annotator for a scientific study. An automatic entity-linking tool linked scientific papers to Wikipedia concepts. For each row, decide from the paper's **title and abstract only** whether the text refers to **this concept itself**. Work independently: do not look anything up about the paper, do not use other files, and do not discuss with anyone.

Each row has these fields:
- `paper_title` and `paper_abstract` ("(no abstract)" if absent; long abstracts are cut and end with "[...]");
- `concept`, `concept_label`, `concept_aliases` (other names listed by Wikidata, separated by ";"), `concept_description` and `wikipedia` (the URL of the concept's page; you may rely on your knowledge of that page).

## Answers

| answer | when |
|---|---|
| **correct** | The title or abstract refers to this concept itself: by its name, a plural or other inflection, one of its listed aliases, or an abbreviation that the text defines or that is clear in context. A single brief mention is enough. |
| **wrong** | The text refers to something else, or plainly does not mention the concept (see the rules below). |
| **cannot_tell** | The text is present but cannot settle it, e.g. an ambiguous acronym that is never expanded, in a title-only record. Use sparingly: if the text clearly does or does not refer to the concept, answer correct or wrong. |

## Decision rules

| Situation | Answer | Example |
|---|---|---|
| Name, alias or inflection | correct | "driverless cars" → Self-driving car (alias) |
| Abbreviation defined or clear in context | correct | "LLMs" in an abstract about chatbots → Large language model |
| Same word, different meaning | wrong | "students' attention in class" → Attention (machine learning); software "pipelines" → Pipeline (the page about pipeline transport) |
| Related but different concept | wrong | "Markov random fields" → Markov chain |
| Related concept AND the concept itself is referred to | correct | "Markov chain Monte Carlo … re-running the Markov chain" → Markov chain |
| Broader concept only | wrong | "autonomous vehicles and mobile robots in logistics" → Self-driving car |
| Narrower concept or a named instance only | wrong | "ResNet-50" alone → Convolutional neural network |
| Concept implied but never referred to | wrong | an image-classifier paper that never mentions neural networks → Artificial neural network |
| Ambiguous and context can't resolve it | cannot_tell | title only: "A CNN approach to news retrieval" → Convolutional neural network |

The aliases decide synonyms. If a phrase is listed as an alias, treat it as the concept's name. If it isn't, judge whether it is a standard name for the same thing, not just a related idea. Check the Wikipedia page the URL names: a link to a page about a *different sense* of a word is wrong even if the word appears in the text.

## Adjudication rows

If a row also has `answer_A` / `answer_B` (with phrases and notes), two judges disagreed on it. Read their reasons, then give **your own** answer by the same rules. Do not split the difference.

## Output

Return **only** a JSON array with one object per row, in any order, containing exactly the rows you were given:

```json
[{"row": 17, "answer": "correct", "supporting_phrase": "large language models", "note": ""},
 {"row": 4, "answer": "wrong", "supporting_phrase": "", "note": "text means software pipelines; the linked page is about pipeline transport"}]
```

- `answer` is one of `correct`, `wrong`, `cannot_tell`.
- `supporting_phrase` is the words that refer to the concept (for correct), or "".
- `note` is a few words of reason, required for wrong and cannot_tell.
