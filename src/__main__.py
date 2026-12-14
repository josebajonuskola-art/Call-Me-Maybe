from src.classes.errors import FileError, ModelError
from src.classes.constrained_decoding import ConstrainedDecoding
import sys
import os
import json

from llm_sdk import Small_LLM_Model
from src.parse import (
    parsing,
    check_files,
    verify_funcs_tests,
    verify_funcs_defs
)


def main() -> None:
    """Parse inputs, run constrained decoding, and export JSON results."""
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
        functions = "\n".join(json.dumps(f) for f in funcs_defs)

        common_ai_string = (
            "You are a function-calling assistant. Given a user request, "
            "choose the function that best fulfils it and fill in its "
            "parameters.\nRules for the parameter values:\n"
            "- Copy only the value itself, never the words around it. "
            "If the request says 'on the X database', the database "
            "is 'X'. If it says 'Format template: X', the template is X.\n"
            "- Never invent values that are not in the request.\n"
            "- Write regular expressions as a regex pattern, not as a "
            f"description.\n\nAvailable functions:\n{functions}\n\n"
            )

        ai_string = llm.encode(common_ai_string)[0].tolist()

        for func_test in funcs_tests:
            prompt = ai_string + llm.encode(
                f"User request: {func_test['prompt']}"
                "\nFunction call as JSON:\n")[0].tolist()

        for func_test in funcs_tests:

            value = json.dumps(func_test["prompt"])
            prompt = ai_string + llm.encode(f"{value}")[0].tolist()
            json_result = ConstrainedDecoding(llm, func_test, funcs_defs,
                                              func_names, prompt)
            actual_function_call = json.loads(json_result.generate_answer
                                              (i, len(funcs_tests)))
            print(f"Function call: {actual_function_call}")
            answer.append(actual_function_call)

            i += 1

        os.makedirs("data/output", exist_ok=True)
        with open(arguments.output, "w") as f:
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

    except Exception as e:
        print(f"GenericError: {e}", file=sys.stderr)
        sys.exit(1)

    except KeyboardInterrupt:
        print("KeyboardInterrupt: A keyboard interrupt has ocurred",
              file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
