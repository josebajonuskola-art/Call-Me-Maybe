*This project has been created as part of the 42 curriculum by juskola-.*

## Description

**Call Me Maybe** is a Python tool that translates natural language requests into structured, machine-executable JSON function calls. While Large Language Models excel at understanding human intent, compact models like `Qwen/Qwen3-0.6B` are notoriously unreliable at generating strict data formats through prompting alone. The main goal of this project is to guarantee 100% syntactically valid and schema-compliant JSON outputs from a 0.6B parameter model without relying on external structured-generation frameworks.

To achieve this deterministic reliability, the application combines strict schema validation with a custom token-by-token constrained decoding pipeline built on top of `llm_sdk`. All input function schemas, test queries, and generated results are validated through Pydantic models to enforce type safety across the entire workflow. During generation, the decoder intercepts the raw logits at each step, maps token IDs against the model's vocabulary, and masks invalid candidates to negative infinity (`-inf`) so the model can only select existing function names and values matching the expected parameter types (`number`, `integer`, `string`, or `boolean`). By injecting fixed JSON structural elements directly into the token stream and restricting model inference strictly to valid semantic choices, the system eliminates parsing errors and ensures every output adheres to the required schema.

## Instructions

### Prerequisites
- **Python:** Version `3.10` or higher.
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/) installed and available in your `PATH`.
- **Project Structure:** Ensure the `llm_sdk/` directory is placed at the root of the repository alongside `src/`, `pyproject.toml`, and `uv.lock`.

### Installation
Clone the repository and install all required dependencies (`pydantic`, `numpy`, SDK runtime dependencies, and development linters) into a local `.venv` virtual environment using the `Makefile`:

```bash
make install
```

This command runs `uv sync`, reproducing the exact dependency environment specified in `pyproject.toml` and `uv.lock`.

### Execution & CLI Path Parsing
The application uses Python's built-in `argparse` module to parse optional command-line flags that define the input and output file paths. If no flags are provided, the program defaults to reading from `data/input/` and writing to `data/output/`:

| Flag | Default Path | Description |
| :--- | :--- | :--- |
| `--functions_definition` | `data/input/functions_definition.json` | Path to the JSON file containing the available function schemas. |
| `--input` | `data/input/function_calling_tests.json` | Path to the JSON file containing the natural language test prompts. |
| `--output` | `data/output/function_calls.json` | Destination path where the generated JSON function calls will be saved. |

#### Running with Default Paths
To run the tool using the default `data/input/` and `data/output/` directories:

```bash
make run
# Or directly via uv:
uv run python -m src
```

#### Passing Custom Directories and File Paths
You can point the program to any custom directory or filename (using relative or absolute paths) by passing the CLI flags directly to `uv run python -m src`:

```bash
uv run python -m src \
  --functions_definition custom_dir/my_functions.json \
  --input custom_dir/my_prompts.json \
  --output custom_output/results.json
```

If you want to pass custom paths through `make run`, pass them inside the `ARGS` variable so `make` forwards them to Python instead of interpreting the `--` flags itself:

```bash
make run ARGS="--functions_definition custom_dir/my_functions.json --input custom_dir/my_prompts.json --output custom_output/results.json"
```

**Path & Directory Handling:**
- **Input validation:** Both input paths are verified before model initialization. Missing files, unreadable permissions, invalid JSON syntax, or schema mismatches are caught gracefully and reported to `stderr` without crashing.
- **Automatic output directory creation:** If the target directory specified in `--output` does not exist yet (such as `data/output/` on a fresh clone), the program creates all missing parent directories automatically before writing the output file.

### Makefile Commands
The `Makefile` automates environment setup, execution, debugging, cleanup, and static code analysis:

| Command | Action | Description |
| :--- | :--- | :--- |
| `make install` | `uv sync` | Creates `.venv` and installs all runtime and development dependencies. |
| `make run` | `uv run python3 -m src $(ARGS)` | Executes the main module, optionally forwarding CLI arguments via `ARGS`. |
| `make debug` | `uv run python3 -m pdb src` | Launches the application inside Python's interactive debugger (`pdb`). |
| `make clean` | `find . -type d ... -exec rm -rf {} +` | Removes `__pycache__`, `.mypy_cache`, and `.pytest_cache` directories. |
| `make fclean` | `clean` + `rm -rf .venv` | Removes all cache artifacts as well as the `.venv` virtual environment. |
| `make lint` | `flake8 .` & `mypy .` (standard flags) | Checks PEP 8 style compliance and static type annotations (`--warn-any`, `--warn-unused-ignores`, `--ignore-missing-imports`, `--disallow-untyped-defs`, `--check-untyped-defs`). |
| `make lint-strict` | `flake8 .` & `mypy . --strict` | Runs `flake8` alongside `mypy` in full `--strict` type-checking mode. |

## Resources

### Technical References & Documentation
- **Qwen3 Architecture & Model Documentation:** [Qwen3 Technical Report (arXiv:2505.09388)](https://huggingface.co/papers/2505.09388) and the [Qwen3 Model Collection on Hugging Face](https://huggingface.co/collections/Qwen/qwen3) — Reference documentation for `Qwen/Qwen3-0.6B`, its vocabulary structure, and ChatML prompt formatting (`<|im_start|>`, `<|im_end|>`).
- **Subword & Byte-Level BPE Tokenization:** [Hugging Face Tokenizer Summary](https://huggingface.co/docs/transformers/v4.43.3/tokenizer_summary) and [Neural Machine Translation of Rare Words with Subword Units (Sennrich et al., 2016)](https://arxiv.org/abs/1508.07909) — Classic references explaining Byte-Pair Encoding (BPE), byte-to-unicode mapping (such as `Ġ` for leading spaces and `Ċ` for newlines), and vocabulary indexing (`vocab.json`).
- **Constrained Decoding & Logit Manipulation:** [Controlling your LLM: Deep Dive into Constrained Generation](https://medium.com/@docherty/controlling-your-llm-deep-dive-into-constrained-generation-1e561c736a20) — Overview of token-by-token logit masking (`-inf`) to enforce deterministic syntax and schema constraints during autoregressive generation.
- **Data Validation & Python Tooling:**
  - [Pydantic v2 Documentation](https://pydantic.dev/docs/validation/dev/get-started/) — Used for strict schema validation of input function definitions, test prompts, and output function calls.
  - [Astral `uv` Documentation](https://docs.astral.sh/uv/) — Package and virtual environment management (`uv sync`, `uv run`).
  - [Python `argparse` Official Documentation](https://docs.python.org/3/library/argparse.html) — Command-line interface and file path argument parsing.

### Use of AI
AI tools were used as a learning and conceptual support assistant throughout the development of this project, primarily focused on understanding the inner workings of tokenization and autoregressive inference:

- **Understanding the Tokenizer (Primary Use):** AI was used extensively to clarify how text is converted into numerical token IDs and back—specifically how Byte-Level BPE splits words into subwords, and how special whitespace markers (`Ġ`, `Ċ`) are represented inside `vocab.json`. Understanding this subword segmentation proved especially valuable when implementing constrained decoding, as it revealed that vocabulary tokens often come prefixed with JSON punctuation such as `:` or `"` (e.g., `:"` or `"a`), which directly impacts how candidate tokens are filtered and masked.
- **Documentation:** Assisted in structuring, translating, and refining the English technical explanations in this `README.md`.

All source code, state-machine logic, Pydantic schemas, and test suites were written, reviewed, and validated manually to ensure full understanding and compliance with project requirements.

## Algorithm Explanation

The constrained decoding engine bridges natural language understanding and deterministic JSON generation by intercepting the autoregressive token-selection loop of `Qwen/Qwen3-0.6B` through the public `Small_LLM_Model` interface (`encode()`, `get_logits_from_input_ids()`, `get_path_to_vocab_file()`, and `decode()`)[cite: 2, 6]. Rather than letting the model generate free-form text and parsing it afterward, structural and schema rules are enforced token by token before any token is committed to the sequence[cite: 1, 2].

### 1. Vocabulary Inversion & Token Pre-Filtering
At startup, the decoder reads the model's `vocab.json` file once and inverts the `dict[str, int]` mapping into an in-memory `dict[int, str]` lookup table, enabling $O(1)$ translation from logit indices to token strings[cite: 6]. To account for Byte-Level BPE representation, token strings are inspected with awareness of whitespace markers (`Ġ` for leading spaces, `Ċ` for newlines) and subword tokens prefixed with JSON punctuation such as `:` or `"`[cite: 1, 2]. Instead of scanning all ~151,936 vocabulary entries on every inference step, valid token IDs are grouped into reusable candidate subsets at initialization (such as function-name character tokens, decimal digits, and printable non-breaking string tokens)[cite: 1].

### 2. Hybrid Structural Injection
Because the outer JSON structure (`{"prompt": "...", "name": "...", "parameters": {...}}`) and the parameter keys of every defined function are known deterministically from the input schemas, the decoder injects fixed JSON boilerplate directly into the token stream (`input_ids`)[cite: 1, 2]:
- **Header injection:** Before inference starts for a test query, `{"prompt": <json.dumps(prompt)>, "name": "` is encoded and appended to the prompt token IDs[cite: 1].
- **Key & delimiter injection:** Once the function name is selected, `", "parameters": {` and each expected parameter key (`"<param_name>": `) are injected directly, along with field separators (`, `) and the closing brace (`}`)[cite: 1].

This hybrid strategy reserves neural network inference strictly for semantic decisions: choosing which function matches the user's intent and extracting the corresponding argument values[cite: 1].

### 3. Phase-Based State Machine & `-inf` Logit Masking
Dynamic generation is governed by a state machine (`Phase.NAME`, `Phase.PARAMETERS`, `Phase.FINISHED`)[cite: 1]:
- **`Phase.NAME`:** At each step, `get_logits_from_input_ids()` returns raw preference scores for the entire vocabulary[cite: 2, 6]. All token IDs whose text would deviate from a valid prefix of any function name in `functions_definition.json` (or prematurely close the string before a full name is formed) have their logits set to `float("-inf")`[cite: 1, 2]. The highest-scoring valid candidate is chosen via `np.argmax()` and appended to `input_ids` until a complete function name and closing quote `"` are produced[cite: 1].
- **`Phase.PARAMETERS`:** After identifying the chosen function's schema, the decoder iterates sequentially over its defined parameters (`expected_parameters_list`) and enforces type-specific constraints via `-inf` masking[cite: 1, 2]:
  - **`number` / `integer` / `float`:** Allows an optional leading `-` when empty, digits `0-9`, a single decimal point `.` (for `number` and `float` once at least one digit exists), and unlocks the closing delimiter (`,` if more parameters follow, or `}` for the final parameter) only once a valid numeric value is formed[cite: 1].
  - **`string`:** Allows valid printable characters (escaping internal quotes and backslashes safely) until the model selects the closing `"` token[cite: 1, 2].
  - **`boolean`:** Restricts token transitions exclusively to valid prefixes of `true` or `false`, followed by `,` or `}`[cite: 1, 2].
- **`Phase.FINISHED`:** Once all parameters are closed with `}`, the assembled JSON string is parsed with `json.loads()` and validated against the output schema[cite: 1, 7].

---

## Design Decisions

- **Strict Pydantic Boundary Validation:** Input definitions (`FunctionDefinition`), test queries (`FunctionCallingTest`), and generated tool calls (`FunctionCallOutput`) are validated using Pydantic `BaseModel` schemas with `extra="forbid"` to guarantee type safety and reject malformed fields early[cite: 5]. Meanwhile, the inner decoding loop operates on plain NumPy arrays and Python primitives to avoid per-token serialization overhead[cite: 1].
- **Defensive Error Handling:** Custom exception types (`FileError`, `ModelError`) wrap file I/O, JSON decoding, schema validation, and model initialization[cite: 7]. All exceptions—including `KeyboardInterrupt`—are caught cleanly in `__main__.py`, printing clear diagnostics to `stderr` and exiting with non-zero status codes rather than unhandled tracebacks[cite: 2, 7].
- **Zero External Generation Libraries:** Built strictly on top of `llm_sdk`, `numpy`, `pydantic`, and the Python standard library (`argparse`, `json`, `enum`, `os`), ensuring full compliance with project restrictions and complete transparency over token-level masking[cite: 1, 2, 7].

---

## Performance Analysis

- **JSON Validity (100%):** Because structural syntax is injected deterministically and schema-breaking tokens are masked to `-inf` prior to selection, 100% of generated outputs are syntactically valid, parseable JSON objects with exact keys (`prompt`, `name`, `parameters`) and compliant argument types[cite: 1, 2].
- **Semantic Accuracy (>90%):** Across the benchmark test suite—spanning arithmetic addition, square roots, greetings, string reversal, and three-argument regular expression substitutions—the decoder consistently achieves 91%–100% accuracy (10/11 to 11/11 test cases), surpassing the 90% requirement on a 0.6B parameter model[cite: 1, 2].
- **Execution Speed (~5–15 seconds):** Inverting `vocab.json` once at startup and pre-filtering candidate token ID groups reduces per-step logit masking from ~151,936 Python string checks to a few dozen array lookups[cite: 1, 6]. A full run—including model weight initialization and inference across all prompts—completes in roughly 5 to 15 seconds on standard hardware, well within the 5-minute threshold[cite: 1, 2].

---

## Challenges Faced

- **Vocabulary Scan Bottleneck:** Iterating over all ~151,936 logits in pure Python or calling `llm.decode([i])` inside the inner token loop initially caused severe slowdowns[cite: 1]. Pre-computing `dict[int, str]` once at load time and pre-grouping valid token IDs (`digit_ids`, `string_ids`, `name_candidate_ids`) for NumPy indexing eliminated the bottleneck[cite: 1].
- **Unescaped Quotes & Backslashes in Strings:** Input prompts containing nested double quotes (such as `"Replace all numbers in "Hello 34 I'm 233 years old" with NUMBERS"`) broke `json.loads()` when interpolated raw into the JSON template[cite: 1]. Serializing string fields with `json.dumps()` resolved quote and escape-sequence collisions automatically[cite: 1].
- **Token Stream Synchronization (`self.prompt` vs. `self.answer`):** Re-encoding already-written headers or parameter strings into `self.prompt`—or omitting opening quotes/braces before parameter prediction—corrupted the context seen by `Qwen/Qwen3-0.6B`, leading to repeated digit loops (`2`, `22`, `222`) or degraded argument accuracy on multi-parameter functions[cite: 1]. Enforcing strict 1-to-1 synchronization between the token ID list (`self.prompt`) and the string buffer (`self.answer`) stabilized context tracking across multi-argument calls[cite: 1].
- **Numeric & Subword Edge Cases:** Supporting negative values (`-`), floating-point decimals (`.`), closing numbers with `,` or `}` instead of `"`, iterating over full multi-character parameter names, and accounting for BPE tokens prefixed with `Ġ`, `:`, or `"` required explicit boundary checks in `is_viable_token()` so closing delimiters are only unlocked once a complete, valid value exists[cite: 1, 2].

---

## Testing Strategy

- **Functional & Edge-Case Prompt Suite:** Validated against diverse prompts covering integer and float values, negative numbers, multi-word strings, prompts containing embedded double quotes, and multi-parameter functions (`fn_substitute_string_with_regex` requiring `source_string`, `regex`, and `replacement`)[cite: 1, 2].
- **Output Schema Verification:** Every generated call is parsed with `json.loads()` and validated through Pydantic (`FunctionCallOutput`) to verify exact key structure, absence of trailing commas or extra prose, and strict type matching (`number`, `string`, `boolean`)[cite: 1, 2, 5].
- **CLI & Fault-Tolerance Testing:** Tested unrecognized flags (`--outpust`), missing flag arguments (`--input`), unexpected positional arguments, missing files, malformed JSON inputs, and schema mismatches to confirm graceful `stderr` error reporting without crashes[cite: 2].
- **Static Type & Style Checking:** Verified PEP 8 compliance, docstrings, and strict type safety across all modules using `make lint` (`flake8 .` and `mypy .`)[cite: 2].

---

## Example Usage

### 1. Sample Input Files

**`data/input/functions_definition.json`**
```json
[
  {
    "name": "fn_add_numbers",
    "description": "Add two numbers together and return their sum.",
    "parameters": {
      "a": { "type": "number" },
      "b": { "type": "number" }
    },
    "returns": { "type": "number" }
  },
  {
    "name": "fn_reverse_string",
    "description": "Reverse a string and return the reversed result.",
    "parameters": {
      "s": { "type": "string" }
    },
    "returns": { "type": "string" }
  }
]
```

**`data/input/function_calling_tests.json`**
```json
[
  { "prompt": "What is the sum of 2 and 3?" },
  { "prompt": "Reverse the string 'hello'" }
]
```

### 2. Running the Program
```bash
# Run with default input/output paths
uv run python -m src

# Or specify custom paths
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
```

### 3. Generated Output (`data/output/function_calls.json`)
```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {
      "a": 2.0,
      "b": 3.0
    }
  },
  {
    "prompt": "Reverse the string 'hello'",
    "name": "fn_reverse_string",
    "parameters": {
      "s": "hello"
    }
  }
]
```

### 4. Error Handling Example
```bash
$ uv run python -m src --input data/input/non_existent.json
FileError: Input file 'data/input/non_existent.json' does not exist or cannot be opened.
```