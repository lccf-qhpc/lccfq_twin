"""dynamics.py: Implementation of quantum dynamics for readout sequence"""

__author__ = "Santiago Nunez-Corrales, Oliver Wolff"
__copyright__ = "Copyright 2024, University of Illinois Urbana-Champaign"

import numpy as np
from dtwin.physics.base import AbstractQuantumDevice
from qutip.solver import Result


class Dynamics:
    """
    A class that implements stochastic quantum dynamics given a device specification
    """

    def __init__(self):
        """
        Initializes the Dynamics handler class. The intent behind this construction is to make
        settings explicit and step-wise for users. For some values, reasonable defaults are set.
        No assumptions are made about the specific device. Methods are also provided for future
        defensive programming.
        """

        self.device = None
        self.solver = 'platen'
        self.decay_rate = 0.0
        self.sub_samples = 50
        self.timespan = None

    def set_device(self, device: AbstractQuantumDevice) -> None:
        """
        Configure the device to be used

        :param device: Device to use for the calculations
        :return: none
        """

        self.device = device

    def set_solver(self, solver: str) -> None:
        """
        Configure the solver for the `general_stochastic` method in QuTiP

        :param solver: name of solver recognized by QuTiP
        :return: none
        """

        self.solver = solver

    def set_decay_rate(self, rate: float) -> None:
        """
        Configure the decay rate of the cavity

        :param rate: rate
        :return: none
        """
        self.decay_rate = rate

    def set_subsampling(self, subsamples: int) -> None:
        """
        Configure the number of sub-samples for dW_i

        :param subsamples: number of subsamples
        :return: none
        """
        self.sub_samples = subsamples

    def set_timespan(self, maxtime: float, resolution: int = 1000) -> None:
        """
        Configure and set the timespan for the program.

        :param maxtime: mat T for integration
        :param resolution: number of samples, defaults to 1000
        :return:
        """

        self.times = np.linspace(0.0, maxtime, num=resolution, endpoint=True)

    def do_shot(self) -> Result:
        pass
