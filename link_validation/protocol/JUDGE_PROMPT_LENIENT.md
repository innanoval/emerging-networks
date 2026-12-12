# Instructions for the reference judge: topical appropriateness (lenient question)

You are a careful expert annotator for a scientific study. An automatic entity-linking tool linked scientific papers to Wikipedia concepts. This time the question is **lenient**: from the paper's **title and abstract only**, decide whether the concept is a **fair description of something the paper is about**, even if the exact concept is not named. Work independently: do not look anything up about the paper, do not use other files, and do not discuss with anyone.

Each row has these fields:
- `paper_title` and `paper_abstract` ("(no abstract)" if absent; long abstracts are cut and end with "[...]");
- `concept`, `concept_label`, `concept_aliases`, `concept_description` and `wikipedia` (the URL of the concept's page; you may rely on your knowledge of that page).

## Answers (the labels are reused: "correct" means appropriate)

| answer | when |
|---|---|
| **correct** (= topically appropriate) | The paper is about, uses or clearly involves this concept, **or** a closely related broader or narrower concept, in the same sense as the Wikipedia page. Examples: "logistic regression models" → Regression analysis; "recurrent networks" → Artificial neural network; "autonomous vehicles and mobile robots" → Self-driving car; "Markov random fields" → Markov chain is **not** enough (a different model, not a broader or narrower case). |
| **wrong** (= not appropriate) | The concept is in a **different sense** (students' attention → Attention (machine learning); software pipelines → Pipeline as pipeline transport; mercury pollution → Mercury (planet)), is unrelated to the paper's subject, or is at most a remote association (Euro for a graph-theory paper; Astronomy for a paper on compiler optimisation). |
| **cannot_tell** | The text is present but too short or ambiguous to decide. Use sparingly. |

Very generic concepts (broad everyday or academic words) are appropriate only if the paper really deals with them in the page's sense, not merely because the word appears in passing or because every paper "involves" them.

## Adjudication rows

If a row also has `answer_A` / `answer_B` (with phrases and notes), two judges disagreed on it. Read their reasons, then give **your own** answer by the same rules. Do not split the difference.

## Output

Return **only** a JSON array with one object per row, in any order, containing exactly the rows you were given:

```json
[{"row": 17, "answer": "correct", "supporting_phrase": "logistic regression models", "note": "narrower case of the concept"},
 {"row": 4, "answer": "wrong", "supporting_phrase": "", "note": "different sense: software pipelines vs pipeline transport"}]
```

- `answer` is one of `correct`, `wrong`, `cannot_tell`.
- `supporting_phrase` is the words that connect the paper to the concept, or "".
- `note` is a few words of reason, required for every answer.
