import argparse
import json

from pydantic import ValidationError
from src.classes.errors import FileError
from src.classes.pydantic_validation import (FunctionCallingTest,
                                             FunctionDefiniton)
from typing import Any


def parsing() -> argparse.Namespace:
    """Parse command-line arguments for input and output file paths.

    Returns:
        Parsed command-line arguments namespace.
    """
    parse = argparse.ArgumentParser(usage="uv run python -m src "
                                    "[--functions_definition <file>]"
                                    " [--input <file>] [--output <file>]")
    parse.add_argument("--functions_definition",
                       default="data/input/functions_definition.json",
                       help="Usage example: "
                       "--functions_definition "
                       "data/input/functions_definition.json")
    parse.add_argument("--input",
                       default="data/input/function_calling_tests.json",
                       help="Usage example: "
                       "--input "
                       "data/input/function_calling_tests.json")
    parse.add_argument("--output",
                       default="data/output/function_calling_results.json",
                       help="Usage example: "
                       "--output data/output/function_calling_results.json")
    arguments = parse.parse_args()

    return (arguments)


def check_files(path: str
                ) -> list[dict[str, str]]:
    """Load and parse JSON data from a given file path.

    Args:
        path: Path to the JSON file to read.

    Returns:
        Parsed JSON content as a list of dictionaries.
    """
    try:
        with open(path) as file:
            data: list[dict[str, str]] = json.load(file)

    except json.JSONDecodeError:
        raise FileError(f"Invalid JSON syntax in file '{file}'.")

    except PermissionError:
        raise FileError(f"Permission denied when reading file '{file}'.")

    except FileNotFoundError:
        raise FileError(f"The file {file} has not been found.")

    except Exception:
        raise FileError(f"The file {file} cannot be reached.")

    except UnboundLocalError:
        raise FileError("The file cannot be accesed.")

    return (data)


def verify_funcs_tests(funcs_calls: list[dict[str, Any]]
                       ) -> list[FunctionCallingTest]:
    """Validate raw test prompt dictionaries against the Pydantic schema.

    Args:
        funcs_calls: List of raw test prompt dictionaries.

    Returns:
        List of validated FunctionCallingTest models.
    """
    func_call_tests = []

    for func_call in funcs_calls:

        try:
            actual_func_call = FunctionCallingTest.model_validate(func_call)
            func_call_tests.append(actual_func_call)

        except ValidationError as e:
            raise FileError(e)

    return func_call_tests


def verify_funcs_defs(funcs_defs: list[dict[str, Any]]
                      ) -> list[FunctionDefiniton]:
    """Validate raw function definitions against the Pydantic schema.

    Args:
        funcs_defs: List of raw function definition dictionaries.

    Returns:
        List of validated FunctionDefiniton models.
    """
    funcs_defs_data = []

    for funcs_def in funcs_defs:

        try:
            actual_func_def = FunctionDefiniton.model_validate(funcs_def)
            funcs_defs_data.append(actual_func_def)

        except ValidationError as e:
            raise FileError(e)

    return funcs_defs_data
