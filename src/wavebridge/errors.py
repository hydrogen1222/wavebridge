"""Exceptions whose message is meant to be read by the user."""


class WaveBridgeError(Exception):
    """A problem the user can act on; the CLI prints it without a traceback."""
