"""hamiltonians.py: methods that create Hamiltonians for various devices."""

__author__      = "Santiago Nunez-Corrales and Samihr Hermes"
__copyright__   = "Copyright 2024, University of Illinois Urbana-Champaign"

from abc import ABC, abstractmethod
from scipy import constants as cnst
from typing import List, Dict, Tuple
from base import Hamiltonian
from enum import Enum

import qutip as qt
import numpy as np


class HamiltonianType(Enum):
    BASE = 'Base'
    QHO = 'Quantum harmonic oscillator'
    TRANSMON = 'Transmon'
    JC = 'Jaynes-Cummings'


class TransmonHamiltonianException(Exception):
    """
    Exception that handles the case when the Hamiltonian does not describe a transmon
    """

    def __init__(self, error: str) -> None:
        super().__init__("Transmon Hamiltonian error: ", error)


class HamiltonianFactory:
    pass


class QHarmOscHamiltonian(Hamiltonian):
    """
    Implementation for a quantum harmonic oscillator Hamiltonian
    """

    def __init__(self,
                 E: float,
                 dim: int = 5) -> None:
        """
        Initialize a quantum harmonic oscillator Hamiltonian

        :param E: energy, proportional to frequency (by 2 pi factor)
        :param dim: dimension of the Fock space
        """
        super().__init__()
        q = qt.destroy(dim)
        qdag = qt.create(dim)

        self.ops = {
            HamiltonianType.QHO: [q, qdag]
        }

        self.H = 2*np.pi*E * q * qdag


class TransmonHamiltonian(Hamiltonian):
    """Implementation for the standalone Hamiltonian of a single transmon implemented through a
    Josephson junction.
    """

    def __init__(self,
                 EJ: float,
                 EC: float,
                 ng: float = 0,
                 dim: int = 2) -> None:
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
        q = qt.destroy(dim)
        qdag = qt.create(dim)

        self.ops = {
            HamiltonianType.TRANSMON: [q, qdag]
        }

        # Create the Hamiltonian
        self.H = sum(
            [
                -EJ * ((((2 * EC) / EJ) ** (1 / 4))*(q + qdag)).cosm(),
                -np.sqrt((EJ * EC) / 2) * (qdag - q) ** 2
            ]
        )


class JCHamiltonian(Hamiltonian):
    """
    Implementation of a Jaynes Cumming Hamiltonian for a coupled
    Transmon + Resonator device
    """

    def __init__(self,
                 Eres: float,
                 EJ: float,
                 EC: float,
                 ng: float,
                 g: float,
                 dim_o: int = 5,
                 dim_t: int = 2) -> None:
        """

        :param Eres: Energy of the resonator
        :param EJ: Josephson energy of the transmon
        :param EC: charging energy of the transmon
        :param ng: quantized gate voltage
        :param g: resonator-transmon coupling constant
        :param dim_o: dimension of the Fock space for the resonator
        :param dim_t: dimension of the Fock space for the transmon
        """

        # 1. Initialize


class RTRHamiltonian(Hamiltonian):
    pass


class TransmissionRTRHamiltonian(Hamiltonian):
    pass


class IOTransmissionRTRHamiltonian(Hamiltonian):
    pass