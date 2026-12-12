"""Frozen study settings (SPEC v0.2). Changing the wording changes PROMPT_SHA256, which is logged with every run."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROJECT = Path("d:/Users/Inna/Desktop/Emerging Networks")          # read-only
EDGES = PROJECT / "data_processed/kg/edges_paper_concept.parquet"
FRAMES = ROOT / "frames"
SAMPLES = ROOT / "samples"
REFERENCE_LABELS = ROOT / "reference_labels"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
CACHE = ROOT / "code/cache"

SEED = 20261201

# --------------------------------------------------------------------------- judgement task (SPEC §3)
QUESTION_KEY = "link"
LABELS = ["correct", "wrong", "cannot_tell"]
INSTRUCTIONS = (
    "An automatic entity-linking tool linked this scientific paper to the concept described in the state "
    "(name, English label, aliases, description). Judge ONLY from the paper title and abstract whether the "
    "text refers to this concept itself, in the sense described.")
CRITERIA = {
    "correct": (
        "The title or abstract refers to this concept itself: by its name, an inflection (e.g. plural), one of "
        "its listed aliases, or a standard abbreviation that the text defines or that is unambiguous in "
        "context. A brief mention is enough. Also correct when the text names a related concept AND refers "
        "to this concept itself (e.g. 'Markov chain Monte Carlo ... re-running the Markov chain' for "
        "Markov chain)."),
    "wrong": (
        "The text refers to something else: a different meaning of the same word (e.g. students' attention "
        "for 'Attention (machine learning)'), a related but distinct concept (e.g. Markov random field or "
        "Markov decision process for 'Markov chain'), a broader concept (e.g. 'autonomous vehicles and mobile "
        "robots' for 'Self-driving car'), or only a narrower concept or named instance (e.g. 'ResNet' alone for "
        "'Convolutional neural network'); or the text plainly does not refer to the concept."),
    "cannot_tell": (
        "The text is present but cannot settle the question, for example an ambiguous acronym that is never "
        "expanded in a title-only record. Do not use this when the text clearly does or does not refer to "
        "the concept."),
}
PERMUTED_ORDER = ["cannot_tell", "wrong", "correct"]   # run 3 on S0 (order sensitivity)


def prompt_sha256():
    blob = json.dumps({"key": QUESTION_KEY, "labels": LABELS, "instructions": INSTRUCTIONS, "criteria": CRITERIA},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf8")).hexdigest()


# --------------------------------------------------------------------------- models (SPEC §6.1)
CANDIDATES = {
    # model id: (maker, open_weights)
    "typesafe/jev-1.14": ("TypeSafe", False),
    "openai/gpt-6-luna-decisions": ("OpenAI", False),
    "google/gemini-decision-1": ("Google", False),
    "microsoft/microsoft-decision-1.1": ("Microsoft", False),
    "liquid/d1.3-ultra": ("Liquid AI", False),
    "perplexity/pplx-decider-v1.2": ("Perplexity", True),
    "baseten/bison-1": ("Baseten", True),
    "cloudflare/clef": ("Cloudflare", True),
}
PROVIDER_PREFS = {"allow_fallbacks": False}

# --------------------------------------------------------------------------- budget (SPEC §9)
# The study key has a server-side limit of $50 with a DAILY reset, which we cannot change (no account access).
# The study cap is therefore enforced by keyguard.py against OpenRouter's own usage counter (SPEC §9, v0.2.2).
STUDY_CAP = 10.0          # total for the whole study, measured by the server's usage counter since the baseline
GLOBAL_CAP = 10.0         # same cap, measured by the client's own journal (second, independent layer)
KEY_LIMIT_MAX = 50.0      # accept this key's server-side limit ...
KEY_ALLOW_RESET = True    # ... although it resets daily; keyguard.py makes up for it
PHASE_CAPS = {"preflight": 0.50,   # covers the worst case of one web search per request (2 candidates price it)
"selection": 1.0, "selection_ext": 0.5, "main": 6.0, "confirm": 1.0}

# --------------------------------------------------------------------------- design (SPEC §5, §7, §8)
S0_STRATA = [("R0", 100), ("H1", 30), ("H2", 30), ("H3", 20), ("H4", 20)]   # drawn in this order, disjoint
S0_H4_POOL = 600
S0_MIN_REFERENCE_WRONG = 30
S0_MIN_MODEL_DISAGREEMENTS = 20
S1_R1, S1_A1_PER_CONCEPT, S1_M1 = 2000, 30, 2000
S2_CELLS = {"R1": {"correct": 100, "wrong": 30, "unresolved": 10},
            "A1": {"correct": 50, "wrong": 20, "unresolved": 10},
            "M1": {"correct": 50, "wrong": 20, "unresolved": 10}}
S2_DOUBLE_SHARE = 0.20
GATES = {"coverage": 0.90, "recall_wrong": 0.60, "fpr": 0.10, "repeatability": 0.90}
FLAG_H0_ERROR, FLAG_BH_Q, FLAG_CONFIRM_MAX, FLAG_CONFIRM_PANEL_N, FLAG_CONFIRM_REFERENCE_N = 0.10, 0.10, 10, 100, 10
N_BOOT = 2000
