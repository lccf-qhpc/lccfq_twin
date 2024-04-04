"""base.py: base methods for Hamiltonians."""

__author__      = "Santiago Nunez-Corrales and Samihr Hermes"
__copyright__   = "Copyright 2024, University of Illinois Urbana-Champaign"

from abc import ABC, abstractmethod
from typing import List, Dict, Tuple


class Hamiltonian(ABC):
    """
    Abstract class required to implement any Hamiltonian
    """

    def __init__(self):
        """
        Base code for all concrete instances
        """
        self.ops = None
        self.H = None

    def getOps(self) -> Tuple:
        """Get the annihilation and creation operators

        :return: tuple containing the annihilation and creation operators in that order
        """
        return self.ops()

    @abstractmethod
    def getEigvals(self):
        pass

    @abstractmethod
    def getEigvecs(self):
        pass

    def getH(self):
        """Get the QuTiP Hamiltonian

        :return: QuTiP object containing the Hamiltonian
        """
        return self.H