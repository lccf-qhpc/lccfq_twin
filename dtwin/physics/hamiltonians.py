"""hamiltonians.py: methods that create Hamiltonians for various devices."""

__author__      = "Santiago Nunez-Corrales and Samihr Hermes"
__copyright__   = "Copyright 2024, University of Illinois Urbana-Champaign"

from scipy import constants as cnst
from typing import List, Dict, Tuple
from base import Hamiltonian
from utils import HamiltonianType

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


class QHOHamiltonian(Hamiltonian):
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
        super().__init__(HamiltonianType.QHO)

        self.E = E

        q = qt.destroy(dim)
        qdag = qt.create(dim)

        self.ops = {
            HamiltonianType.QHO: [q, qdag]
        }

        # Provide an initial computation with new values
        self.compute_h()

    def compute_op(self) -> None:
        """
        Compute the QHO Hamiltonian
        :return:
        """
        ops = self.get_main_ops()
        self.H = 2 * np.pi * self.E * ops[0] * ops[1]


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
        super().__init__(HamiltonianType.TRANSMON)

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

        # Provide an initial computation with new values
        self.compute_h()

    def compute_h(self) -> None:
        ops = self.get_main_ops()

        self.H = sum(
            [
                -self.EJ * ((((2 * self.EC) / self.EJ) ** (1 / 4))*(ops[0] + ops[1])).cosm(),
                -np.sqrt((self.EJ * self.EC) / 2) * (ops[1] - ops[0]) ** 2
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
                 dim_r: int = 5,
                 dim_t: int = 2) -> None:
        """

        :param Eres: Energy of the resonator
        :param EJ: Josephson energy of the transmon
        :param EC: charging energy of the transmon
        :param ng: quantized gate voltage
        :param g: resonator-transmon coupling constant
        :param dim_r: dimension of the Fock space for the resonator
        :param dim_t: dimension of the Fock space for the transmon
        """
        super().__init__(HamiltonianType.JC)

        # 1. Initialize each independent Hamiltonian
        resonator = QHOHamiltonian(Eres, dim_r)
        transmon = TransmonHamiltonian(EJ, EC, ng, dim_t)

        # 2. Make doppelgängers
        resonator.doppel_ops()
        transmon.doppel_ops()

        # 3. Extend the main Fock spaces to match operators and update H internally
        resonator.extend_fock_space(transmon.get_fock_dim(), True)
        transmon.extend_fock_space(resonator.get_fock_dim(), False)


class RTRHamiltonian(Hamiltonian):
    pass


class TransmissionRTRHamiltonian(Hamiltonian):
    pass


class IOTransmissionRTRHamiltonian(Hamiltonian):
    pass