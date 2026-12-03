from pydantic import BaseModel, ConfigDict, field_validator
from src.classes.errors import FileError


class MiniModel(BaseModel):

    type: str
    """= Field(min_length=1, max_length=200)"""

    @field_validator("type")
    @classmethod
    def not_empty_type(cls, value: str) -> str:
        if not value.strip():
            raise FileError("type must not be blank")
        return value


class FunctionCallingTest(BaseModel):

    model_config = ConfigDict(extra="forbid")
    prompt: str
    """= Field(min_length=1, max_length=200)"""

    @field_validator("prompt")
    @classmethod
    def not_empty_prompt(cls, value: str) -> str:
        if not value.strip():
            raise FileError("prompt must not be blank")
        return value


class FunctionDefiniton(BaseModel):

    name: str
    """= Field(min_length=1, max_length=200)"""
    description: str
    """= Field(min_length=1, max_length=200)"""
    parameters: dict[str, MiniModel]
    """= Field(min_length=1, max_length=200)"""
    returns: MiniModel
    """= Field(min_length=1, max_length=200)"""

    @field_validator("name")
    @classmethod
    def not_empty_value(cls, value: str) -> str:
        if not value.strip():
            raise FileError("name must not be blank")
        return value

    @field_validator("description")
    @classmethod
    def not_empty_description(cls, value: str) -> str:
        if not value.strip():
            raise FileError("descritpion must not be blank")
        return value

    @field_validator("parameters")
    @classmethod
    def not_empty_parameters(cls, value: dict[str, MiniModel]
                             ) -> dict[str, MiniModel]:
        for k, v in value.items():
            if not k.strip():
                raise FileError("descritpion must not be blank")
        return value
