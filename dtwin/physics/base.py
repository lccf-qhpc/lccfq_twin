"""base.py: base methods for Hamiltonians."""

__author__ = "Santiago Nunez-Corrales and Samihr Hermes"
__copyright__ = "Copyright 2024, University of Illinois Urbana-Champaign"

from typing import Dict, Union
from abc import ABC, abstractmethod
from qutip import Qobj
from numpy import ndarray
from enum import Enum


class DeviceType(Enum):
    ABSTRACT = 'uninstantiated'
    JC = 'transmission line + transmon'


class AbstractQuantumDevice(ABC):
    """
    A class to inherit from that contains methods and fields useful for
    simulating manufacturable transmon-based devices.
    """

    def __init__(self, name: str, params: Dict):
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
        self.qubit_freq = None
        self.resonator_freq = None
        self.g = None

        # Define a system, not initialized at the start
        self.system = None

        # Setup the system, device specific
        self.setup_system()

    def get_param(self, pname: str) -> Union[int, float]:
        """
        Get the value of a parameter

        :param pname: name of the parameter
        :return: value
        """
        return self.params[pname]

    def get_bare_H(self) -> Qobj:
        """
        Obtain the bare Hamiltonian for the device

        :return: TODO
        """
        return self.bare_H

    def get_dressed_H(self) -> Qobj:
        """
        Return the dressed Hamiltonian for the device

        :return: TODO
        """
        return self.dressed_H

    def get_evals(self, component: str) -> Qobj:
        pass

    def get_evecs(self, component: str) -> Qobj:
        pass

    @abstractmethod
    def setup_system(self) -> None:
        pass

    @abstractmethod
    def validate_params(self) -> bool:
        pass

    @abstractmethod
    def get_ops(self) -> Dict[str, ndarray]:
        pass
