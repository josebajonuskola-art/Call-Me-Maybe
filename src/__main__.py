from src.classes.errors import FileError, ModelError
from src.classes.constrained_decoding import ConstrainedDecoding
import sys
import os
import json

from llm_sdk.llm_sdk import Small_LLM_Model
from src.parse import (
    parsing,
    check_files,
    verify_funcs_tests,
    verify_funcs_defs
)


def build_vocab_strings(llm: Small_LLM_Model) -> list[str]:
    with open(llm.get_path_to_vocab_file()) as f:
        vocab: dict[str, int] = json.load(f)

    strings = [""] * (max(vocab.values()) + 1)
    for idx in vocab.values():
        strings[idx] = llm.decode([idx])

    return strings


def main() -> None:

    arguments = parsing()

    try:

        funcs_defs: list[dict[str, str]] = (
            check_files(arguments.functions_definition))
        funcs_tests: list[dict[str, str]] = check_files(arguments.input)
        verified_func_defs = verify_funcs_defs(funcs_defs)
        verify_funcs_tests(funcs_tests)
        func_names = [f.name for f in verified_func_defs]

        llm: Small_LLM_Model = Small_LLM_Model()

        i = 0
        answer = []

        functions = ""
        for func_def in funcs_defs:
            functions += json.dumps(func_def)

        common_ai_string = (
            f"Available functions:\n{functions}")

        ai_string = llm.encode(common_ai_string)[0].tolist()
        vocab_string = build_vocab_strings(llm)

        for func_test in funcs_tests:

            value = json.dumps(func_test["prompt"])
            prompt = ai_string + llm.encode(f"{value}")[0].tolist()
            json_result = ConstrainedDecoding(llm, func_test, funcs_defs,
                                              func_names, list(prompt),
                                              vocab_string)
            answer.append(json.loads
                          (json_result.generate_answer(i, len(funcs_tests))))

            print(answer)
            i += 1

        os.makedirs("data/output", exist_ok=True)
        with open("data/output/function_calls.json", "w") as f:
            json.dump(answer, f, indent=2)

    except FileError as e:
        print(f"FileError: {e}", file=sys.stderr)
        sys.exit(1)

    except ModelError as e:
        print(f"ModelError: {e}", file=sys.stderr)
        sys.exit(1)

    except ModuleNotFoundError as e:
        print(f"ModuleNotFoundError: {e}", file=sys.stderr)
        sys.exit(1)

    """except Exception as e:
        print(f"GenericError: {e}", file=sys.stderr)
        sys.exit(1)

    except KeyboardInterrupt:
        print("KeyboardInterrupt: A keyboard interrupt has ocurred",
              file=sys.stderr)
        sys.exit(1)"""


if __name__ == "__main__":
    main()
