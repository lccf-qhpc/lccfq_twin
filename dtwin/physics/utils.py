"""utils.py: utility methods to manipulate Hamiltonians."""

__author__      = "Santiago Nunez-Corrales"
__copyright__   = "Copyright 2024, University of Illinois Urbana-Champaign"

from base import Hamiltonian
from enum import Enum


class HamiltonianType(Enum):
    BASE = 'base'
    QHO = 'qho'
    TRANSMON = 'transmon'
    INTERACTION = 'interaction'
    JC = 'jc'
    TRACE = 'trace'


class Composer:
    """ Utility class to use composition rules to produce new Hamiltonian objects.

    We expect more complex patterns in the future. Interacting operators must belong to the same Fock space.
    """

    @staticmethod
    def simple_interaction(coupling: float, Ha: Hamiltonian, Hb: Hamiltonian):
        """
        Implement a simple Interaction Hamiltonian

        This Hamiltonian results from a coupling constant and the modes between two
        other Hamiltonians

        :param coupling: coupling constant
        :param Ha: Hamiltonian a
        :param Hb: Hamiltonian b
        :return: Interaction Hamiltonian object
        """

        interaction = Hamiltonian(HamiltonianType.INTERACTION)

        interaction.ops = {
            HamiltonianType.INTERACTION: [op_a * op_b for op_a, op_b in
                                          zip(Ha.get_main_ops(), Hb.get_main_ops())]
        }

        interaction.H = coupling * sum(Ha.get_main_ops()) * sum(Hb.get_main_ops())

        return interaction