"""Errors shared by the pipeline, surveys and input readers."""


class InputError(ValueError):
    """The input cannot be scanned as given; the message says what to change."""
