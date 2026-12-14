class FileError(Exception):
    """Exception raised for errors related to file operations."""

    pass


class ModelError(Exception):
    """Exception raised for errors in LLM loading or inference."""

    pass
