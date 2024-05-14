"""exceptions.py: exception handling for the digital twin."""

__author__ = "Santiago Nunez-Corrales and Samihr Hermes"
__copyright__ = "Copyright 2024, University of Illinois Urbana-Champaign"


class QuantumDeviceException(Exception):
    """
    Exceptions for a quantum device
    """

    def __init__(self, error: str) -> None:
        super().__init__("Device error: ", error)


class QuantumDynamicsException(Exception):
    """
    Exceptions for a quantum dynamics setup
    """

    def __init__(self, error: str) -> None:
        super().__init__("Dynamics error: ", error)
