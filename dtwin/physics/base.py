"""base.py: base methods for Hamiltonians."""

__author__ = "Santiago Nunez-Corrales and Samihr Hermes"
__copyright__ = "Copyright 2024, University of Illinois Urbana-Champaign"

from abc import ABC, abstractmethod
from typing import Dict, List, Union
from enum import Enum


class HamiltonianType(Enum):
    BASE = 'base'
    QHO = 'qho'
    TRANSMON = 'transmon'
    INTERACTION = 'interaction'
    JC = 'jc'
    TRACE = 'trace'


class DeviceType(Enum):
    ABSTRACT = 'uninstantiated'
    JC = 'transmission line + transmon'


class AbstractQuantumDevice(ABC):
    """
    A class to inherit from that contains methods and fields useful for
    simulating manufacturable transmon-based devices.
    """

    def __init__(self, name: str, params: Dict[str, Union[int, float]]):
        """
        Initializing the abstract class

        :param name: Name of the device
        :param params: Specific parameters to send to the device as a dictionary
        """

        # Configuration inputs
        self.type = DeviceType.ABSTRACT
        self.name = name
        self.params = params

        # Internal objects
        self.hspace = None
        self.bare_H = None
        self.dressed_H = None
        self.ops = None

        # Define a system, not initialized at the start
        self.system = None

        # Setup the system, device specific
        self.setup_system()

    def get_bare_H(self):
        """
        Obtain the bare Hamiltonian for the device

        :return: TODO
        """
        return self.bare_H

    def get_dressed_H(self):
        """
        Return the dressed Hamiltonian for the device

        :return: TODO
        """
        return self.dressed_H

    def get_evals(self):
        pass

    def get_evecs(self):
        pass

    def plot_evals_params(self):
        pass

    @abstractmethod
    def setup_system(self):
        pass

    @abstractmethod
    def validate_params(self):
        pass

    @abstractmethod
    def get_ops(self):
        pass