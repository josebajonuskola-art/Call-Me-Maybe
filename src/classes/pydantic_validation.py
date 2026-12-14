from pydantic import BaseModel, ConfigDict, field_validator
from src.classes.errors import FileError


class MiniModel(BaseModel):
    """Validate parameter and return type definitions."""

    type: str

    @field_validator("type")
    @classmethod
    def not_empty_type(cls, value: str) -> str:
        """Validate that the type string is not empty or whitespace.

        Args:
            value: The type string to validate.

        Returns:
            The validated type string.
        """
        if not value.strip():
            raise FileError("type must not be blank")
        return value


class FunctionCallingTest(BaseModel):
    """Validate input natural language test prompt entries."""

    model_config = ConfigDict(extra="forbid")
    prompt: str

    @field_validator("prompt")
    @classmethod
    def not_empty_prompt(cls, value: str) -> str:
        """Validate that the prompt string is not empty or whitespace.

        Args:
            value: The prompt string to validate.

        Returns:
            The validated prompt string.
        """
        if not value.strip():
            raise FileError("prompt must not be blank")
        return value


class FunctionDefiniton(BaseModel):
    """Validate function definition schemas from the input file."""

    name: str
    description: str
    parameters: dict[str, MiniModel]
    returns: MiniModel

    @field_validator("name")
    @classmethod
    def not_empty_value(cls, value: str) -> str:
        """Validate that the function name is not empty or whitespace.

        Args:
            value: The function name string to validate.

        Returns:
            The validated function name string.
        """
        if not value.strip():
            raise FileError("name must not be blank")
        return value

    @field_validator("description")
    @classmethod
    def not_empty_description(cls, value: str) -> str:
        """Validate that the description is not empty or whitespace.

        Args:
            value: The description string to validate.

        Returns:
            The validated description string.
        """
        if not value.strip():
            raise FileError("descritpion must not be blank")
        return value

    @field_validator("parameters")
    @classmethod
    def not_empty_parameters(cls, value: dict[str, MiniModel]
                             ) -> dict[str, MiniModel]:
        """Validate that parameter names are not empty or whitespace.

        Args:
            value: Dictionary mapping parameter names to schemas.

        Returns:
            The validated parameters dictionary.
        """
        for k, v in value.items():
            if not k.strip():
                raise FileError("descritpion must not be blank")
        return value
