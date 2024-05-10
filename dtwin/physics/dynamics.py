"""dynamics.py: Implementation of quantum dynamics for readout sequence"""

__author__ = "Santiago Nunez-Corrales, Oliver Wolff"
__copyright__ = "Copyright 2024, University of Illinois Urbana-Champaign"

import numpy as np
from dtwin.physics.base import AbstractQuantumDevice
from qutip import (qeye, tensor, coherent , general_stochastic, ket2dm,
                   lindblad_dissipator, liouvillian, parallel_map, spre, spost)
from qutip.expect import expect_rho_vec
from qutip.solver import Result


class Dynamics:
    """
    A class that implements stochastic quantum dynamics given a device specification.
    """

    def __init__(self):
        """
        Initializes the Dynamics handler class. The intent behind this construction is to make
        settings explicit and step-wise for users. For some values, reasonable defaults are set.
        No assumptions are made about the specific device. Methods are also provided for future
        defensive programming.
        """

        # Non-qutip structures
        self.__device = None
        self.__solver = 'platen'
        self.__decay_rate = 0.0
        self.__sub_samples = 50
        self.__eval_rho_0 = 1.0
        self.__timespan = None

        # QuTiP structures to re-utilize
        self.__a = None
        self.__x = None
        self.__y = None
        self.__cops = None
        self.__eops = None

        # Superoperators
        self.__L = None
        self.__D = None

        # Initial state
        self.__rho_0 = None

        # Dissipation functions
        self.__langevin = None

    def set_device(self, device: AbstractQuantumDevice) -> None:
        """
        Configure the device to be used

        :param device: Device to use for the calculations
        :return: none
        """
        self.__device = device

        # Setting a new device triggers a reconfiguration
        self.__internal_qutip_setup()

    def set_decay_rate(self, rate: float) -> None:
        """
        Configure the decay rate of the cavity

        :param rate: rate
        :return: none
        """
        self.__decay_rate = rate

        # Setting a new decay rate triggers a reconfiguration
        self.__internal_qutip_setup()

    def set_rho_0_eval(self, eval: float) -> None:
        self.__eval_rho_0 = eval

        # Setting a new eigenvalue for the initial state triggers a reconfiguration
        self.__internal_qutip_setup()

    def set_solver(self, solver: str) -> None:
        """
        Configure the solver for the `general_stochastic` method in QuTiP

        :param solver: name of solver recognized by QuTiP
        :return: none
        """
        self.__solver = solver

    def set_subsampling(self, subsamples: int) -> None:
        """
        Configure the number of sub-samples for dW_i

        :param subsamples: number of subsamples
        :return: none
        """
        self.__sub_samples = subsamples

    def set_timespan(self, maxtime: float, resolution: int = 1000) -> None:
        """
        Configure and set the timespan for the program.

        :param maxtime: mat T for integration
        :param resolution: number of samples, defaults to 1000
        :return:
        """
        self.__timespan = np.linspace(0.0, maxtime, num=resolution, endpoint=True)

    def __langevin_setup(self):
        """
        Create and store the functions that implement the Langevin dynamics in the Lindblad solution.

        :return: none
        """
        self.__langevin = {}

        # Setup drift function
        __D1 = self.__L + self.__D

        def d1(t, state):
            return __D1 * state

        # Setup diffusion function
        __D21 = spre(self.__cops[0]) + spost(self.__cops[0].dag())
        __D22 = spre(self.__cops[0]) + spost(self.__cops[0].dag())

        def d2(t, state):
            exp_1 = expect_rho_vec(__D21.data, state, False)
            drho_1 = __D21*state - exp_1*state

            exp_2 = expect_rho_vec(__D22.data, state, False)
            drho_2 = __D22 * state - exp_2 * state

            return np.vstack([1.0 / np.sqrt(2) * drho_1, -1.0j / np.sqrt(2) * drho_2])

        self.__langevin['d1'] = d1
        self.__langevin['d2'] = d2

    def __internal_qutip_setup(self):
        """
        Once all pieces of the specification are ready, pre-compute QuTiP
        objects required to perform single shots.

        :return: None
        """

        # Obtain Fock dimension of (parts of the) system
        # TODO: this needs to become more general
        ndim_r = self.__device.get_param('ndim_r')
        ndim_t = self.__device.get_param('ndim_t')

        # Set initial $\rho$ state
        # TODO: investigate the impact of using 'analytic' vs 'operator'
        self.__rho_0 = coherent(ndim_r + ndim_t, np.sqrt(self.__eval_rho_0), method='analytic')

        # Adjusted operator from resonator
        op = self.__device.get_ops['resonator']
        ndim_t = self.__device.get_param('ndim_t')
        self.__a = tensor(op, qeye(ndim_t))

        # Operators in quadrature terms
        self.__x = self.__a + self.__a.dag()
        self.__y = -1.0j*(self.__a - self.__a.dag())

        # Collapse operators and expectation of operators
        self.__cops = [np.sqrt(self.__decay_rate) * self.__a]
        self.__eops = [self.__a.dag() * self.__a, self.__x, self.__y]

        # Superoperators
        self.__L = liouvillian(self.__device.get_dressed_H())
        self.__D = lindblad_dissipator(self.__cops[0])

        # Configure Langevin functions
        self.__langevin_setup()

    def do_shot(self) -> Result:
        """
        Run a single shot of the device

        :return: QuTiP Result object with integrated dynamics
        """
        return general_stochastic(
            ket2dm(self.__rho_0),
            self.__timespan,
            self.__langevin['d1'],
            self.__langevin['d2'],
            e_ops=self.__eops,
            len_d2=2,
            ntraj=1,
            nsubsteps=self.__sub_samples,
            solver=self.__solver,
            dW_factors=[np.sqrt(2/self.__decay_rate), np.sqrt(2/self.__decay_rate)],
            m_ops=[spre(self.__x), spre(self.__y)],
            store_measurements=True,
            map_func=parallel_map
        )
