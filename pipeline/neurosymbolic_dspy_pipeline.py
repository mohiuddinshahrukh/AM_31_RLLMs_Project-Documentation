import os
import re
import random
import pickle
from dataclasses import dataclass

import pandas as pd
import dspy
import clingo
from tqdm import tqdm

# -----------------------------
# Config
# -----------------------------
DATA_PATH = os.path.join("data", "../data/train_core.csv")  #
MODEL_NAME = "gpt-4o-mini"  # GPT model; keep it cheap/fast for compile
TRAIN_N = 200  # keep small first; raise later (e.g., 500, 1000)
DEV_N = 200
SEED = 56

# OUTPUT_COMPILED_PATH = "compiled_translator.pkl"
RESULTS_PATH = "dev_results.csv"


# -----------------------------
# Helpers
# -----------------------------
def set_seed(seed: int):
    random.seed(seed)


def normalize_asp(code: str) -> str:
    """
    Light normalization to reduce trivial syntax issues.
    We do NOT try to "fix" logic, only avoid formatting pitfalls.
    """
    if code is None:
        return ""
    code = code.strip()

    # Remove common Markdown fences if the model outputs them
    code = re.sub(r"^```[a-zA-Z]*\s*", "", code)
    code = re.sub(r"\s*```$", "", code)

    return code.strip()


def clingo_syntax_ok(asp_code: str) -> bool:
    """
    Returns True if clingo can parse+ground the program without error.
    This checks *syntactic validity* (and basic grounding), not semantic correctness.
    """
    asp_code = normalize_asp(asp_code)
    if not asp_code:
        return False

    try:
        ctl = clingo.Control()
        ctl.add("base", [], asp_code)
        ctl.ground([("base", [])])
        return True
    except Exception:
        return False


@dataclass
class Result:
    valid: bool
    output: str


# -----------------------------
# DSPy program
# -----------------------------
class TextToASP(dspy.Signature):
    """Translate a natural-language instruction into valid ASP code for clingo."""
    description: str = dspy.InputField()

    asp_code: str = dspy.OutputField(
        desc=(
            "Return ONLY valid Clingo ASP code.\n"
            "Rules must follow standard ASP syntax.\n"
            "Constraints must use the form ':- body.'\n"
            "Do not repeat ':-' twice in a rule.\n"
            "Preserve predicate arity exactly as described in the question.\n"
            "Terminate every rule with a period.\n"
            "Preserve whether arguments are quoted strings or unquoted atoms exactly as described.\n"
            "Do not remove or add quotation marks. E.g: :-assign(6,'florence') is the same as :-assign(6,florence). therefore dont add the quotes\n"
            "Do not add spaces in the final output, there is no need for you to format the code."
        )
    )


class Translator(dspy.Module):
    def __init__(self):
        super().__init__()
        # ChainOfThought helps, but we still want final output to be pure ASP.
        self.gen = dspy.ChainOfThought(TextToASP)

    def forward(self, description: str):
        pred = self.gen(description=description)
        pred.asp_code = normalize_asp(pred.asp_code)
        return pred


# -----------------------------
# Metric
# -----------------------------
def asp_validity_metric(example, pred, trace=None) -> bool:
    return clingo_syntax_ok(getattr(pred, "asp_code", ""))


# -----------------------------
# Data loading
# -----------------------------
def load_examples(csv_path: str, n_rows: int):
    df = pd.read_csv(csv_path)

    # Shuffle for randomness
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    df = df.head(n_rows)

    examples = []
    for _, row in df.iterrows():
        ex = dspy.Example(
            description=str(row["question"]),
            asp_code=str(row["answer"])
        ).with_inputs("description")
        examples.append(ex)
    return examples


# -----------------------------
# Evaluation
# -----------------------------
def evaluate(program: dspy.Module, dataset, save_path=None):
    rows = []
    valid_count = 0
    exact_count = 0

    for ex in tqdm(dataset, desc="Evaluating", leave=False):
        pred = program(description=ex.description)

        pred_code = normalize_asp(pred.asp_code)
        gold_code = normalize_asp(ex.asp_code)

        valid = clingo_syntax_ok(pred_code)
        exact = canonicalize(pred_code) == canonicalize(gold_code)

        valid_count += int(valid)
        exact_count += int(exact)

        rows.append({
            "question": ex.description,
            "gold_asp": gold_code,
            "predicted_asp": pred_code,
            "syntactically_valid": valid,
            "exact_match": exact
        })

    df = pd.DataFrame(rows)

    if save_path is not None:
        df.to_csv(save_path, index=False)

    validity = valid_count / len(dataset)
    exact_match = exact_count / len(dataset)

    return validity, exact_match, df


def canonicalize(code: str) -> str:
    code = normalize_asp(code)

    # Collapse whitespace
    code = re.sub(r"\s+", " ", code)

    # Remove spaces around punctuation
    code = re.sub(r"\s*([(),:-])\s*", r"\1", code)

    # --- Normalize comparison operators ---
    # Handle multi-character operators first
    code = re.sub(r"\s*!=\s*", "!=", code)
    code = re.sub(r"\s*<=\s*", "<=", code)
    code = re.sub(r"\s*>=\s*", ">=", code)

    # Then single-character operators
    code = re.sub(r"\s*=\s*", "=", code)
    code = re.sub(r"\s*<\s*", "<", code)
    code = re.sub(r"\s*>\s*", ">", code)

    # ---- Variable Canonicalization ----
    variables = re.findall(r'\b[A-Z][A-Za-z0-9_]*\b', code)

    mapping = {}
    counter = 1

    for var in variables:
        if var not in mapping:
            mapping[var] = f"V{counter}"
            counter += 1

    for var, replacement in mapping.items():
        code = re.sub(rf'\b{var}\b', replacement, code)

    return code.strip()


# -----------------------------
# Main
# -----------------------------
def main():
    set_seed(SEED)

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set in your environment.")

    # Configure DSPy LM (two common ways; whichever exists in your dspy version will work)
    lm = None
    try:
        # Some DSPy versions expose OpenAI directly
        lm = dspy.OpenAI(model=MODEL_NAME, api_key=api_key)
    except Exception:
        # Fallback: many setups support LM(<provider/model>) style
        # If your DSPy uses a different naming, adjust this string.
        lm = dspy.LM(f"openai/{MODEL_NAME}", api_key=api_key)

    dspy.settings.configure(lm=lm)

    # Load small subsets first (your CSV is huge; do not start with all of it)
    trainset = load_examples(DATA_PATH, TRAIN_N)
    devset = load_examples(DATA_PATH, TRAIN_N + DEV_N)[TRAIN_N:]

    print(f"Loaded train={len(trainset)} dev={len(devset)} from {DATA_PATH}")

    # Baseline (uncompiled)
    base_program = Translator()

    base_valid, base_exact, base_df = evaluate(base_program, devset)
    print(f"Baseline validity@dev: {base_valid:.3f}")
    print(f"Baseline exact_match@dev: {base_exact:.3f}")

    # Compile with BootstrapFewShot
    teleprompter = dspy.teleprompt.BootstrapFewShot(
        metric=asp_validity_metric,
        max_bootstrapped_demos=8
    )

    compiled_program = teleprompter.compile(base_program, trainset=trainset)

    compiled_valid, compiled_exact, compiled_df = evaluate(
        compiled_program,
        devset,
        save_path=RESULTS_PATH
    )

    print(f"Compiled validity@dev: {compiled_valid:.3f}")
    print(f"Compiled exact_match@dev: {compiled_exact:.3f}")
    print(f"Saved detailed results to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
