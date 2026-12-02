from __future__ import annotations
import numpy as np
import json
import string

from bisect import insort
from enum import Enum
from llm_sdk.llm_sdk import Small_LLM_Model


class Phase(Enum):
    NAME = "name"
    PARAMETERS = "parameters"
    FINISHED = "finished"


class ConstrainedDecoding():

    def __init__(self, llm: Small_LLM_Model, func_test: [dict[str , str]], funcs_defs: list[dict[str | str]], func_defs_names: list[str], prompt: list[int]) -> None:
        self.llm = llm
        self.func_test = func_test
        self.funcs_defs = funcs_defs
        self.func_defs_names = func_defs_names
        self.prompt = prompt
        self.phase = Phase.NAME
        # self.answer = f'{{\n\t"prompt": {self.prompt_def},\n\t"name": "'
        self.answer = f'{{\n"prompt": {self._get_prompt_def()},\n"name": "'
        self.inverted_vocab = self.get_inverted_vocab()
        self.func_name = ""
        self.added_parameters = 0
        self.parameter = ""
        self.expected_parameters_list = []
        self.func_parameters: dict[str, int | float | str] = {}

    def _get_prompt_def(self) -> str:
        for k, v in self.func_test.items():
            return(json.dumps(v))

    def get_inverted_vocab(self) -> dict[int, str]:

        vocab: dict[str, int] = {}
        inverted_vocab: dict[int, str] = {}
        
        vocab_path = self.llm.get_path_to_vocab_file()
        
        with open(vocab_path) as f:
            vocab = json.load(f)
        
        inverted_vocab = {v: k for k, v in vocab.items()}

        return (inverted_vocab)

    def logit_to_word(self, index: int) -> str:
        
        return (self.llm.decode([index]))

    def is_part_of_func_name(self, candidate: str) -> bool:

        for func_name in self.func_defs_names:
            
            if func_name.startswith(self.func_name + candidate) and candidate != "":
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
                    
                    for value_key, value_type  in values.items():
                        parameters_type_list.append(values[value_key])
                
                for i in range(0, len(self.expected_parameters_list)):
                    self.func_parameters[self.expected_parameters_list[i]] = parameters_type_list[i]



    def check_parameters_format(self, param_index: int) -> None:



        if param_index != len(self.expected_parameters_list) - 1 and self.parameter[-1] == ",":
            self.parameter += " "

        elif param_index == len(self.expected_parameters_list) - 1 and self.parameter[-1] == ",":
            self.parameter = self.parameter.strip(',')
            self.parameter += "}"
        
        elif param_index == len(self.expected_parameters_list) - 1  and self.parameter[-1] == '"':
            self.parameter += "}"
        
        if self.parameter.startswith(" "):
            self.parameter = self.parameter.removeprefix(" ")

    def is_viable_token(self, candidate_token) -> bool:

        actual_parameter = self.expected_parameters_list[self.added_parameters]

        if self.func_parameters[actual_parameter] == "integer":
            
            if candidate_token.startswith('-') and not '-' in self.parameter:
                return True
            
            elif "," not in self.parameter and candidate_token == ',' and len(self.parameter) != 0:
                return True

            elif candidate_token.isdecimal():
                return True

        if self.func_parameters[actual_parameter] == "number":
            
            if candidate_token.startswith('-') and not '-' in self.parameter:
                return True        
            
            elif "," not in self.parameter and candidate_token == ',' and len(self.parameter) != 0:
                return True        
            
            elif "." not in self.parameter and candidate_token == ".":
                return True
            
            elif candidate_token.isdecimal():
                return True
        
        if self.func_parameters[actual_parameter] == "string":
           
            #if candidate_token in self.prompt_def or candidate_token == '"}':
            if candidate_token.isprintable():
                return True

        return False


    def is_the_parameter(self) -> bool:

        actual_parameter = self.expected_parameters_list[self.added_parameters]

        if self.func_parameters[actual_parameter] == "number":
            
            if len(self.parameter) != 0 and self.parameter[-1] == ",":
                self.parameter = self.parameter[:-1]
                self.parameter = float(self.parameter)
                self.parameter = str(self.parameter)
                self.parameter += ','
                self.added_parameters += 1
                return True

        if self.func_parameters[actual_parameter] == "integer":

            if len(self.parameter) != 0 and self.parameter[-1] == ",":
                self.parameter += ','
                self.added_parameters += 1
                return True
          
        if self.func_parameters[actual_parameter] == "string":

            if len(self.parameter) > 0 and self.parameter[-1] == '"' and self.parameter[-2] != '\\':
                if self.added_parameters != len(self.expected_parameters_list):
                    self.parameter += ','
                self.added_parameters += 1
                return True

            elif len(self.parameter) != 0 and (self.parameter.endswith('"}') or self.parameter.endswith('",') or self.parameter.endswith('"}')):
                self.added_parameters += 1
                return True

        return False


    def get_candidate_token(self) -> float:
        
        i = 0
        logits: list[float] = []
        logits = self.llm.get_logits_from_input_ids(self.prompt)
        #top = np.argsort(logits)[-5:][::-1]   # los 5 ids con mayor logit, de mayor a menor
        #for t in top:
        #    print(repr(self.llm.decode([int(t)])), logits[t])
        for logit in logits:

            candidate_token = self.logit_to_word(i)
            
            if self.phase == Phase.NAME and not self.is_part_of_func_name(candidate_token):
                logits[i] = float("-inf")
            if self.phase == Phase.PARAMETERS and not self.is_viable_token(candidate_token):
                logits[i] = float("-inf")
            
            i += 1
        
        return (int(np.argmax(logits)))

    def get_func_name(self) -> None:
        
        while (self.is_func_name(self.func_name) == False):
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
            actual_param = self.expected_parameters_list[self.added_parameters]

            if self.func_parameters[actual_param] == "string":
                encoded_parameter = self.llm.encode(f'{parameter_name}": "').tolist()[0]
            else:
                encoded_parameter = self.llm.encode(f'"{parameter_name}":').tolist()[0]

            for token in encoded_parameter:
                self.prompt.append(token)
            
            while(self.is_the_parameter() == False):
                candidate_logit = self.get_candidate_token()
                self.prompt.append(candidate_logit)
                self.parameter += self.llm.decode(candidate_logit)
            
            self.check_parameters_format(i)

            self.prompt.extend(self.llm.encode(self.parameter).tolist()[0])
            
            #print(self.parameter)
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
        
        return(self.answer)

