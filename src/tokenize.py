import json

from llm_sdk.llm_sdk import Small_LLM_Model
from src.classes.errors import ModelError
from src.classes.pydantic import FunctionDefiniton, FunctionCallingTest

def process_prompt(llm: Small_LLM_Model, ai_string, func_test: [FunctionCallingTest]) -> None:

    value = json.dumps(func_test["prompt"])

    #print(value)
    ai_string += llm.encode(
        #"<|im_start|>user\n"
        f"{value}"#<|im_end|>\n"
        #"<|im_start|>assistant\n"
        #"<think>\n\n</think>\n\n"
    )[0].tolist()

    return (ai_string)
