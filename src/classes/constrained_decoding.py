from __future__ import annotations
import numpy as np
import json

from enum import Enum
from llm_sdk import Small_LLM_Model
from typing import Any


class Phase(Enum):
    """Enumeration representing the states of constrained JSON generation."""

    NAME = "name"
    PARAMETERS = "parameters"


class ConstrainedDecoding():
    """Enforce schema-valid JSON function calls via logit masking."""

    def __init__(self, llm: Small_LLM_Model, func_test: dict[str, str],
                 funcs_defs: list[dict[str, Any]], func_defs_names: list[str],
                 prompt: list[int]) -> None:
        """Initialize the constrained decoder with model, schemas, and prompt.

        Args:
            llm: Language model wrapper used for encoding and logits.
            func_test: Dictionary containing the input test prompt.
            funcs_defs: List of available function schema definitions.
            func_defs_names: List of valid function names.
            prompt: Initial tokenized prompt IDs.
        """
        self.llm: Small_LLM_Model = llm
        self.func_test: dict[str, str] = func_test
        self.funcs_defs: list[dict[str, Any]] = funcs_defs
        self.func_defs_names: list[str] = func_defs_names
        self.prompt: list[int] = prompt
        self.phase: Phase = Phase.NAME
        self.decoded_logits: dict[int, str] = self.get_decoded_logits()
        self.answer: str = (
            f'{{\n"prompt": {self.get_prompt_def()},\n"name": "'
        )
        self.inverted_vocab: dict[int, str] = self.get_inverted_vocab()
        self.func_name: str = ""
        self.added_parameters: int = 0
        self.parameter: str = ""
        self.expected_parameters_list: list[str] = []
        self.func_parameters: dict[str, str] = {}

    def get_prompt_def(self) -> str:
        """Extract and JSON-serialize the input prompt string.

        Returns:
            JSON-encoded string representation of the user prompt.
        """
        for k, v in self.func_test.items():
            return (json.dumps(v))
        return (v)

    def get_inverted_vocab(self) -> dict[int, str]:
        """Load the model vocabulary and invert token-to-ID mappings.

        Returns:
            Dictionary mapping token IDs to their string tokens.
        """
        vocab: dict[str, int] = {}
        inverted_vocab: dict[int, str] = {}

        vocab_path = self.llm.get_path_to_vocab_file()

        with open(vocab_path) as f:
            vocab = json.load(f)

        inverted_vocab = {v: k for k, v in vocab.items()}

        return (inverted_vocab)

    def get_decoded_logits(self) -> dict[int, str]:
        """Decode all token indices from the initial logit distribution.

        Returns:
            Dictionary mapping each token index to its decoded text.
        """
        i = 0
        decoded_logits: dict[int, str] = {}
        logits = self.llm.get_logits_from_input_ids(self.prompt)

        for logit in logits:

            decoded_logits[i] = self.llm.decode([i])
            i += 1

        return (decoded_logits)

    def is_part_of_func_name(self, candidate: str) -> bool:
        """Check if appending a token forms a valid function name prefix.

        Args:
            candidate: Candidate token text to append to current name.

        Returns:
            True if the combined prefix matches a known function name.
        """
        for func_name in self.func_defs_names:

            if (func_name.startswith(self.func_name + candidate)
                    and candidate != ""):
                return (True)

        return (False)

    def is_func_name(self, string: str) -> bool:
        """Verify whether a string matches a complete defined function name.

        Args:
            string: Accumulated function name string to validate.

        Returns:
            True if the string equals an available function name.
        """
        for func_name in self.func_defs_names:

            if func_name == string:
                return (True)

        return (False)

    def get_function_parameter_types(self) -> None:
        """Load parameter names and types for the selected function."""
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
        """Normalize delimiters and special values for a generated parameter.

        Args:
            param_index: Index of the parameter currently being finalized.
        """
        parameter_name = list(self.func_parameters)[param_index]
        symbols: dict[str, str] = {
            "asterisk": "*",
            "comma": ",",
            "dot": ".",
            "period": ".",
            "hyphen": "-",
            "dash": "-",
            "underscore": "_",
            "plus": "+",
            "slash": "/",
            "at sign": "@",
            "hash": "#",
            "dollar sign": "$",
            "percent": "%",
            "space": " ",
        }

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

        if (self.func_name == "fn_substitute_string_with_regex"
                and parameter_name == "replacement"):
            symbol = self.parameter.rstrip('",} ')
            suffix = self.parameter[len(symbol):]
            symbol = symbol.lower()
            if symbol in symbols:
                self.parameter = symbols[symbol] + suffix

        if (self.func_name == "fn_read_file"
                and parameter_name == "path"
                and not self.parameter.startswith("/")
                and ":\\" not in self.parameter):
            self.parameter = "/" + self.parameter

    def is_viable_token(self, candidate_token: str) -> bool:
        """Determine if a token is valid for the current parameter's type.

        Args:
            candidate_token: Decoded token string under evaluation.

        Returns:
            True if the token preserves valid syntax and parameter type.
        """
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
        """Check whether the current parameter value has reached completion.

        Returns:
            True if the parameter is complete and ready for formatting.
        """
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
        """Mask invalid tokens with -inf and select the highest-scoring token.

        Returns:
            Token ID with the maximum logit among valid candidates.
        """
        i = 0
        logits: list[float] = []
        logits = self.llm.get_logits_from_input_ids(self.prompt)

        for logit in logits:

            candidate_token = self.decoded_logits[i]

            if (self.phase == Phase.NAME
                    and not self.is_part_of_func_name(candidate_token)):
                logits[i] = float("-inf")
            if (self.phase == Phase.PARAMETERS
                    and not self.is_viable_token(candidate_token)):
                logits[i] = float("-inf")

            i += 1

        return (int(np.argmax(logits)))

    def get_func_name(self) -> None:
        """Generate a valid function name token by token and advance phase."""
        self.prompt.extend(self.llm.encode(self.answer).tolist()[0])

        while not self.is_func_name(self.func_name):
            candidate_logit = self.get_candidate_token()
            self.func_name += self.llm.decode(candidate_logit)
            self.prompt.append(candidate_logit)

        suffix = '",\n"parameters": {'
        self.answer += self.func_name + suffix
        self.prompt.extend(self.llm.encode(suffix).tolist()[0])

        self.phase = Phase.PARAMETERS

    def get_parameters(self) -> None:
        """Generate and format all expected arguments for the function."""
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
        """Run the full constrained decoding pipeline for a single prompt.

        Args:
            prompt_number: Current prompt index in the test batch.
            total_prompts: Total number of prompts being processed.

        Returns:
            Complete JSON-formatted function call string.
        """
        self.get_func_name()
        self.get_function_parameter_types()
        self.get_parameters()

        return (self.answer)
