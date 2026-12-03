from __future__ import annotations
import numpy as np
import json

from enum import Enum
from llm_sdk.llm_sdk import Small_LLM_Model
from typing import Any


class Phase(Enum):
    NAME = "name"
    PARAMETERS = "parameters"


class ConstrainedDecoding():

    def __init__(self, llm: Small_LLM_Model, func_test: dict[str, str],
                 funcs_defs: list[dict[str, Any]], func_defs_names: list[str],
                 prompt: list[int], vocab_strings: list[str]) -> None:
        self.llm = llm
        self.func_test = func_test
        self.funcs_defs = funcs_defs
        self.func_defs_names = func_defs_names
        self.prompt = prompt
        self.vocab_strings = vocab_strings
        self.phase = Phase.NAME
        self.answer = f'{{\n"prompt": {self.get_prompt_def()},\n"name": "'
        self.func_name = ""
        self.added_parameters = 0
        self.parameter = ""
        self.expected_parameters_list: list[str] = []
        self.func_parameters: dict[str, int | float | str] = {}

    def get_prompt_def(self) -> str:
        for k, v in self.func_test.items():
            return (json.dumps(v))
        return (v)

    def logit_to_word(self, index: int) -> str:
        if index < len(self.vocab_strings):
            return self.vocab_strings[index]
        return ""

    def is_part_of_func_name(self, candidate: str) -> bool:

        for func_name in self.func_defs_names:

            if (func_name.startswith(self.func_name + candidate)
                    and candidate != ""):
                return (True)

        return (False)

    def is_func_name(self, string: str) -> bool:

        for func_name in self.func_defs_names:

            if func_name == string:
                return (True)

        return (False)

    def get_function_parameter_types(self) -> None:

        for func_def in self.funcs_defs:

            if func_def["name"] == self.func_name:

                parameters_type_list: list[str] = []

                for keys, values in func_def["parameters"].items():

                    self.expected_parameters_list.append(keys)

                    for value_key, value_type in values.items():
                        parameters_type_list.append(values[value_key])

                for i in range(0, len(self.expected_parameters_list)):
                    prm_type = self.expected_parameters_list[i]
                    self.func_parameters[prm_type] = (parameters_type_list[i])

    def check_parameters_format(self, param_index: int) -> None:

        if (param_index != len(self.expected_parameters_list) - 1
                and self.parameter[-1] == ","):
            self.parameter += " "

        elif (param_index == len(self.expected_parameters_list) - 1
                and self.parameter[-1] == ","):
            self.parameter = self.parameter.strip(',')
            self.parameter += "}"

        elif (param_index == len(self.expected_parameters_list) - 1
              and self.parameter[-1] == '"'):
            self.parameter += "}"

        if self.parameter.startswith(" "):
            self.parameter = self.parameter.removeprefix(" ")

    def is_viable_token(self, candidate_token: str) -> bool:

        add_params = self.added_parameters
        actual_parameter = self.expected_parameters_list[add_params]

        if self.func_parameters[actual_parameter] == "integer":

            if (
                candidate_token.startswith("-")
                and "-" not in self.parameter
            ):
                return True

            elif ("," not in self.parameter and candidate_token == ','
                    and len(self.parameter) != 0):
                return True

            elif candidate_token.isdecimal():
                return True

        if self.func_parameters[actual_parameter] == "number":

            if candidate_token.startswith('-') and '-' not in self.parameter:
                return True

            elif ("," not in self.parameter and candidate_token == ','
                    and len(self.parameter) != 0):
                return True

            elif "." not in self.parameter and candidate_token == ".":
                return True

            elif candidate_token.isdecimal():
                return True

        if self.func_parameters[actual_parameter] == "string":

            if candidate_token.isprintable():
                return True

        return False

    def is_the_parameter(self) -> bool:

        add_params = self.added_parameters
        actual_parameter = self.expected_parameters_list[add_params]

        if self.func_parameters[actual_parameter] == "number":

            if len(self.parameter) != 0 and self.parameter[-1] == ",":
                self.parameter = self.parameter[:-1]
                self.parameter = str(float(self.parameter))
                self.parameter += ','
                self.added_parameters += 1
                return True

        if self.func_parameters[actual_parameter] == "integer":

            if len(self.parameter) != 0 and self.parameter[-1] == ",":
                self.parameter += ','
                self.added_parameters += 1
                return True

        if self.func_parameters[actual_parameter] == "string":

            if (len(self.parameter) > 0 and self.parameter[-1] == '"'
                    and self.parameter[-2] != '\\'):
                param_len = len(self.expected_parameters_list)
                if self.added_parameters != param_len:
                    self.parameter += ','
                self.added_parameters += 1
                return True

            elif (len(self.parameter) != 0
                  and (self.parameter.endswith('"}')
                       or self.parameter.endswith('",')
                       or self.parameter.endswith('"}'))):
                self.added_parameters += 1
                return True

        return False

    def get_candidate_token(self) -> int:

        i = 0
        logits: list[float] = []
        logits = self.llm.get_logits_from_input_ids(self.prompt)

        for logit in logits:

            candidate_token = self.logit_to_word(i)

            if (self.phase == Phase.NAME
                    and not self.is_part_of_func_name(candidate_token)):
                logits[i] = float("-inf")
            if (self.phase == Phase.PARAMETERS
                    and not self.is_viable_token(candidate_token)):
                logits[i] = float("-inf")

            i += 1

        return (int(np.argmax(logits)))

    def get_func_name(self) -> None:

        while not self.is_func_name(self.func_name):
            candidate_logit = self.get_candidate_token()
            self.func_name += self.llm.decode(candidate_logit)
            self.prompt.append(candidate_logit)

        self.answer += self.func_name + '",\n"parameters": {'
        encoded_answer = self.llm.encode(self.answer).tolist()[0]
        for token in encoded_answer:
            self.prompt.append(token)

        self.phase = Phase.PARAMETERS

    def get_parameters(self) -> None:

        for i in range(0, len(self.expected_parameters_list)):

            parameter_name = list(self.func_parameters)[i]
            add_params = self.added_parameters
            actual_param = self.expected_parameters_list[add_params]

            if self.func_parameters[actual_param] == "string":
                encoded_parameter = (
                    self.llm.encode(f'{parameter_name}": "').tolist()[0])
            else:
                encoded_parameter = (
                    self.llm.encode(f'"{parameter_name}":').tolist()[0])

            for token in encoded_parameter:
                self.prompt.append(token)

            while not self.is_the_parameter():
                candidate_logit = self.get_candidate_token()
                self.prompt.append(candidate_logit)
                self.parameter += self.llm.decode(candidate_logit)

            self.check_parameters_format(i)

            self.prompt.extend(self.llm.encode(self.parameter).tolist()[0])

            if self.func_parameters[actual_param] == "string":
                self.answer += f'"{parameter_name}": "' + f"{self.parameter}"
            else:
                self.answer += f'"{parameter_name}": ' + f"{self.parameter}"

            self.parameter = ""

        self.answer += "\n}"

    def generate_answer(self, prompt_number: int, total_prompts: int) -> str:

        self.get_func_name()
        self.get_function_parameter_types()
        self.get_parameters()

        return (self.answer)
