"""hamiltonians.py: methods that create Hamiltonians for various devices."""

__author__      = "Santiago Nunez-Corrales and Samihr Hermes"
__copyright__   = "Copyright 2024, University of Illinois Urbana-Champaign"

from abc import ABC, abstractmethod
from scipy import constants as cnst
from typing import List, Dict, Tuple
from base import Hamiltonian

import qutip as qt
import numpy as np


class TransmonHamiltonianException(Exception):
    """
    Exception that handles the case when the Hamiltonian does not describe a transmon
    """

    def __init__(self, error: str) -> None:
        super().__init__("Transmon Hamiltonian error: ", error)


class HamiltonianFactory:
    pass


class Utils:
    """
    Utilities to manage and compose Hamiltonians
    """

    def H_int(self, Ha: Hamiltonian, Hb: Hamiltonian, c: float) -> Hamiltonian:
        """
        Obtain an interaction Hamiltonian from two Hamiltonians

        :param Ha: first Hamiltonian
        :param Hb: second Hamiltonian
        :param c: coupling constant
        :return: interaction Hamiltonian
        """
        pass


class QHarmOscHamiltonian(Hamiltonian):
    """
    Implementation for a quantum harmonic oscillator Hamiltonian
    """

    def __init__(self, E: float, dim: int = 5) -> None:
        """
        Initialize a quantum harmonic oscillator Hamiltonian

        :param E: energy, proportional to frequency (by 2 pi factor)
        :param dim: dimension of the Fock space
        """
        super().__init__()
        dt = qt.tensor(qt.destroy(dim), qt.qeye(2))
        cr = qt.tensor(qt.create(dim), qt.qeye(2))
        self.ops = (dt, cr)
        self.H = 2*np.pi*E*dt*cr


class TransmonHamiltonian(Hamiltonian):
    """Implementation for the standalone Hamiltonian of a single transmon implemented through a
    Josephson junction.
    """

    def __init__(self, EJ: float, EC: float, ng: float = 0, dim: int = 2) -> None:
        """Initialization of a transmon device.

        :param EJ: Josephson energy
        :param EC: charging energy
        :param ng: quantized gate voltage
        :param dim: dimension of the Fock space (i.e., number of modes)
        """

        # Nothing to do in the (semi-) abstract class
        super().__init__()

        self.EJ = EJ
        self.EC = EC
        self.ng = ng
        self.dim = dim

        # Check that the device is a transmon
        if EJ/EC <= 1:
            raise TransmonHamiltonianException("EJ/EC must be larger than 1.0")

        # Create the operators and constants in pairs
        self.ops = qt.destroy(dim), qt.create(dim)
        b = self.ops[0]

        # Create the Hamiltonian
        self.H = sum(
            [
                -EJ * ((((2 * EC) / EJ) ** (1 / 4))*(b.dag() + b)).cosm(),
                -np.sqrt((EJ * EC) / 2) * (b.dag() - b) ** 2
            ]
        )


class JCHamiltonian(Hamiltonian):
    pass


class RTRHamiltonian(Hamiltonian):
    pass


class TransmissionRTRHamiltonian(Hamiltonian):
    pass


class IOTransmissionRTRHamiltonian(Hamiltonian):
    pass