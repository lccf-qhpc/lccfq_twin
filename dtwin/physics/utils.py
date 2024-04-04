"""utils.py: utility methods to manipulate Hamiltonians."""

__author__      = "Santiago Nunez-Corrales"
__copyright__   = "Copyright 2024, University of Illinois Urbana-Champaign"

from base import Hamiltonian


class Composer:
    """ Utility class to use composition rules to produce new Hamiltonian objects.

    We expect more complex patterns in the future.
    """

    @staticmethod
    def SimpleInteraction(coupling: float, Ha: Hamiltonian, Hb: Hamiltonian):
        """
        Implement a simple Interaction Hamiltonian

        This Hamiltonian results from a coupling constant and the modes between two
        other Hamiltonians

        :param coupling: coupling constant
        :param Ha: Hamiltonian a
        :param Hb: Hamiltonian b
        :return: Interaction Hamiltonian object
        """

        interaction = Hamiltonian()
        interaction.ops = [ op_a * op_b for op_a, op_b in zip(Ha.ops(), Hb.ops()) ]
        interaction.H = coupling * sum(Ha.ops()) * sum(Hb.ops())

        return interaction