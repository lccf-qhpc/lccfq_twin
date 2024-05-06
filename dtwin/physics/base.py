"""base.py: base methods for Hamiltonians."""

__author__ = "Santiago Nunez-Corrales and Samihr Hermes"
__copyright__ = "Copyright 2024, University of Illinois Urbana-Champaign"

from qutip import tensor, qeye
from typing import List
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

class Hamiltonian:
    """
    Abstract class required to implement any Hamiltonian

    Operators are stored hierarchically to maintain traceability
    """

    def __init__(self, h_type=HamiltonianType.BASE):
        """
        Base code for all concrete instances
        """
        self.ops = None
        self.H = None
        self.h_type = h_type

    def extend_fock_space(self, ndim, first=True) -> None:
        """
        Extend the Fock space using a tensor product to produce the correct match

        :param ndim: dimension of the incoming Fock space
        :param first: use this Hamiltonian operators first in the tensor product
        :return: nothing
        """

        # Identity for corresponding Fock space
        space = qeye(ndim)

        if first:
            self.ops[self.h_type] = map(
                lambda op: tensor(op, space),
                self.ops[self.h_type]
            )
        else:
            self.ops[self.h_type] = map(
                lambda op: tensor(space, op),
                self.ops[self.h_type]
            )

        # Compute the Hamiltonian again in the new basis
        self.compute_h()

    def get_main_ops(self) -> List:
        """
        Return the main operators
        :return: list of operators used in actual computations
        """
        return self.ops[self.h_type]

    def doppel_ops(self) -> None:
        """
        Create doppelgängers of the main operators internally.
        :return: nothing
        """
        self.ops['doppel'] = self.get_main_ops()

    def get_doppel_ops(self) -> List:
        """
        Obtain the doppelgängers of the operators. This should except after deletion.

        :return: List of doopelgänger operators
        """
        return self.ops['doppel']

    def doppel_to_main(self) -> None:
        """
        Undo any changes done to main by copying doppelgängers back
        and erasing them later
        :return:
        """
        self.ops[self.h_type] = self.ops['doppel']
        del self.ops['doppel']

    def get_fock_dim(self) -> int:
        """
        Obtain the dimension of the Fock space spanned by the operators
        :return: integer dimension of the Fock space
        """
        return len(self.ops[self.h_type])

    def compute_h(self, *args) -> None:
        """
        Placeholder function to compute the Hamiltonian as needed. To be overridden by derived classes.
        """
        pass
