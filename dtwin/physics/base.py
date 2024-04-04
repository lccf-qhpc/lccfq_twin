"""base.py: base methods for Hamiltonians."""

__author__      = "Santiago Nunez-Corrales and Samihr Hermes"
__copyright__   = "Copyright 2024, University of Illinois Urbana-Champaign"

from abc import ABC
from qutip import tensor, qeye
from typing import List

class Hamiltonian(ABC):
    """
    Abstract class required to implement any Hamiltonian

    Operators are stored hierarchically to maintain access to generating Fock subspaces
    """

    def __init__(self):
        """
        Base code for all concrete instances
        """
        self.ops = None
        self.H = None

    def extend_Fock_space(self, ndim, first=True) -> None:
        """
        Extend the Fock space using a tensor product to produce the correct match

        :param ndim: dimension of the incoming Fock space
        :param first: use this Hamiltonian operators first in the tensor product
        :return: nothing
        """

        # Identity for corresponding Fock space
        space = qeye(ndim)

        # Extract the label of the top-most set of operators
        topmost = self.ops.keys()[0]

        if first:
            self.ops[topmost] = map(
                lambda op: tensor(op, space),
                self.ops[topmost]
            )
        else:
            self.ops[topmost] = map(
                lambda op: tensor(space, op),
                self.ops[topmost]
            )

    def get_main_ops(self) -> List:
        """
        Return the main operators
        :return: list of operators used in actual computations
        """
        topmost = self.ops.keys()[0]
        return self.ops[topmost]

    def __doppel_ops(self) -> None:
        """
        Create doppelgängers of the main operators internally.
        :return: nothing
        """
        self.ops['doppel'] = self.get_main_ops()

    def __undoppel_ops(self) -> None:
        """
        Remove existing doppelgängers of the main operators internally.
        :return: nothing
        """
        self.ops['doppel'] = self.get_main_ops()

    def get_fock_dim(self) -> int:
        """
        Obtain the dimension of the Fock space spanned by the operators
        :return: integer dimension of the Fock space
        """
        topmost = self.ops.keys()[0]
        return len(self.ops[topmost])