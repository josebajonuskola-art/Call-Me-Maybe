from src.classes.errors import FileError, ModelError
from src.classes.constrained_decoding import ConstrainedDecoding
import sys
import os
import json
import torch

from llm_sdk.llm_sdk import Small_LLM_Model
from src.parse import parsing, check_files, verify_funcs_tests, verify_funcs_defs
from src.tokenize import process_prompt



def main() -> None:

    arguments = parsing()

    #try:

    funcs_defs: list[dict[str | str]] = check_files(arguments.functions_definition)
    funcs_tests: list[dict[str | str]] = check_files(arguments.input)
    verified_func_defs = verify_funcs_defs(funcs_defs)
    verified_func_tests = verify_funcs_tests(funcs_tests)
    func_names = [f.name for f in verified_func_defs]
    #print(func_names)

    llm: Small_LLM_Model = Small_LLM_Model()
    
    i = 0
    answer = []
    
    functions = ""
    for func_def in funcs_defs:
        functions += json.dumps(func_def)
    #print(functions)
    
    common_ai_string = (
        #"<|im_start|>system\n"
        #"You are a function-calling assistant. Choose the ONE function whose "
        #"description best matches the request and extract its arguments from the "
        #"request. Answer only with a JSON object.\n\n"
        f"Available functions:\n{functions}"#<|im_end|>\n"
        )
    
    ai_string = llm.encode(common_ai_string)[0].tolist()
    
    for func_test in funcs_tests:
        
        prompt = process_prompt(llm, ai_string, func_test)
        json_result = ConstrainedDecoding(llm, func_test, funcs_defs, func_names, prompt)
        answer.append(json.loads(json_result.generate_answer(i, len(funcs_tests))))
        i += 1
    
    os.makedirs("data/output", exist_ok=True)
    with open("data/output/function_calls.json", "w") as f:
        json.dump(answer, f, indent=2)

    """except FileError as e:
        print(f"FileError: {e}", file=sys.stderr)
        sys.exit(1)

    except ModelError as e:
        print(f"ModelError: {e}", file=sys.stderr)
        sys.exit(1)

    except Exception as e:
        print(f"GenericError: {e}", file=sys.stderr)
        sys.exit(1)

    except KeyboardInterrupt as e:
        print("KeyboardInterrupt: A keyboard interrupt has ocurred", file=sys.stderr)
        sys.exit(1)"""


if __name__ == "__main__":
    main()
