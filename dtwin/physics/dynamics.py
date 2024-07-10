"""dynamics.py: Implementation of quantum dynamics for readout sequence"""

__author__ = "Santiago Nunez-Corrales, Oliver Wolff"
__copyright__ = "Copyright 2024, University of Illinois Urbana-Champaign"

import qutip
import qutip_jax
import numpy as np
from typing import Dict, List
from scipy.constants import hbar, k
from dtwin.physics.base import AbstractQuantumDevice
from dtwin.system.exceptions import QuantumDynamicsException
from dtwin.instruments.pulses import Pulse
from qutip import (qeye, tensor, coherent , ket2dm, smesolve, lindblad_dissipator,
                   liouvillian, parallel_map, spre, spost, expect, Qobj, destroy, basis)
from qutip.solver import Result

# Use JAX when present as the default GPU numerical implementation
qutip.settings.core["default_dtype"] = "jax"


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

        # Configurations
        self.__device = None
        self.__solver = 'platen'
        self.__sub_samples = 50
        self.__eval_rho_0 = 1.0
        self.__timespan = None

        # Thermal bath
        self.__decay_rate = 0.0
        self.__avg_nth = 0.0
        self.__T = 0.0

        # QuTiP structures to re-utilize
        self.__a = None
        self.__n = None
        self.__sigmam = None
        self.__x = None
        self.__y = None
        self.__cops = None
        self.__scops = None
        self.__eops = None

        # Superoperators
        self.__L = None
        self.__D = None

        # Initial state
        self.__rho_0 = None

        # Dissipation functions
        self.__langevin = None

        # Arguments for use in functions for time dependent Hamiltonian
        self.__args = None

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

    def set_avg_nth_from_temp(self, temp: float) -> None:
        """
        Configure the average photon number from a given temperature.

        :param temp: temperature of the bath
        :return: None
        """
        self.__T = temp
        self.__avg_nth = self.__nth_from_temp(temp)

        # Setting a new average photon number triggers a reconfiguration
        self.__internal_qutip_setup()

    def set_avg_nth(self, nth: float) -> None:
        """
        Configure the average photon number directly

        :param nth: average photon number
        :return: None
        """
        self.__avg_nth = nth
        self.__T = self.__temp_from_nth(nth)

        # Setting a new average photon number triggers a reconfiguration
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

    def set_timespan(self, maxtime: float = None, resolution: int = None) -> None:
        """
        Configure and set the timespan for the program.

        :param maxtime: mat T for integration
        :param resolution: number of samples, defaults to 1000
        :return:
        """
        if maxtime is None:
            maxtime = self.__device.params['dynamics']['time']['maxtime']
            resolution = self.__device.params['dynamics']['time']['resolution']
        self.__timespan = np.linspace(0, maxtime, resolution, endpoint=True)

    def set_from_params(self, params: Dict) -> None:
        """
        Configure the dynamics of the device from a params file. This method assumes a
        device has been set.

        :param params: Parameters for the dynamics
        :return: None
        """

        # Set parameters of the thermal bath
        self.__decay_rate = params['dynamics']['bath']['decay_rate']

        # Set temperature and average photon number depending on what is available
        if 'avg_nth' in params['dynamics']['bath'].keys():
            self.__avg_nth = params['dynamics']['bath']['avg_nth']
            self.__T = self.__temp_from_nth(self.__avg_nth)
        elif 'T' in params['dynamics']['bath'].keys():
            self.__T = params['dynamics']['bath']['T']
            self.__avg_nth = self.__nth_from_temp(self.__T)
        else:
            raise QuantumDynamicsException('Thermal bath parameter missing')

        # Set the initial state. At present, we only provide coherent states with a given
        # eigenvalue. In the future, we will provide Fock states and more alternatives.
        if 'coherent' in params['dynamics']['state'].values():
            self.__eval_rho_0 = params['dynamics']['state']['eval_rho0']
        else:
            raise QuantumDynamicsException('Undefined type of initial state')

        # Configure the solver. Based on execution data, `platen` will be the default. If
        # `draft` mode is active, we use Euler-Maruyama, which has a higher error for short
        # integration times (T < 150). For the moment, this is a user decision.
        if params['dynamics']['solver']['draft']:
            self.__solver = 'euler-maruyama'
        else:
            self.__solver = 'platen'

        # Trigger a complete reconfiguration of the process
        self.__internal_qutip_setup()

    def __nth_from_temp(self, temp: float) -> float:
        """
        Calculate the average photon number from a temperature value using Eq. 2.141
        from Introduction to Quantum Optics (Gerry & Knight, 2005).

        :param temp: temperature of the bath
        :return: average photon number
        """
        return 1.0/(np.exp((self.__device.params['device']['resonator']['Eres'])/(k*temp)) - 1)

    def __temp_from_nth(self, nth: float) -> float:
        """
        Calculate the temperature of the bath from an average photon number using Eq. 2.141
        from Introduction to Quantum Optics (Gerry & Knight, 2005).

        :param nth: average photon number
        :return: temperature of the bath
        """
        return -1.0*((self.__device.params['device']['resonator']['Eres'])/(k))*np.log((1/nth) + 1)

    def __langevin_setup(self):
        """
        Create and store the functions that implement the Langevin dynamics in the Lindblad solution.

        :return: none
        """
        self.__langevin = {}

        # Setup drift function
        __D1 = self.__L + self.__D

        # In functions below, state assumed to be vectorized density matrix
        # def d1(t, state):
        #     return __D1 * state

        # Setup diffusion function (for heterodyne detection)
        __D21 = spre(self.__cops[0]) + spost(self.__cops[0].dag())
        __D22 = spre(self.__cops[0]) + spost(self.__cops[0].dag())

        # def d2(t, state):
        #     exp_1 = expect(Qobj(__D21.full()), Qobj(state.full()))
        #     drho_1 = __D21*state - exp_1*state

        #     exp_2 = expect(Qobj(__D22.full()), Qobj(state.full()))
        #     drho_2 = __D22 * state - exp_2 * state

        #     return np.vstack([1.0 / np.sqrt(2) * drho_1, -1.0j / np.sqrt(2) * drho_2])

        # self.__langevin['d1'] = d1
        # self.__langevin['d2'] = d2

    def __internal_qutip_setup(self):
        """
        Once all pieces of the specification are ready, pre-compute QuTiP
        objects required to perform single shots.

        :return: None
        """
        if self.__device is None:
            raise QuantumDynamicsException('Quantum device not configured.')
        
        # set timespan for dynamics under consideration
        self.set_timespan()

        # Obtain Fock dimension of (parts of the) system
        ndim_r = self.__device.params['device']['resonator']['ndim_r']
        ndim_t = self.__device.params['device']['transmon']['ndim_t']

        # Set initial $\rho$ state
        # TODO: investigate the impact of using 'analytic' vs 'operator'
        # TODO: ensure that this is appropriate definition of coherent state
        rho_r = coherent(ndim_r, np.sqrt(self.__eval_rho_0), method='analytic')
        rho_t = basis(ndim_t, 0)
        self.__rho_0 = tensor(rho_r, rho_t)

        # Adjusted operator from resonator
        op = Qobj(self.__device.get_ops()['resonator'])
        self.__a = tensor(op, qeye(ndim_t))
        self.__sigmam = tensor(qeye(ndim_r), destroy(ndim_t))

        # Operators in quadrature terms
        self.__x = self.__a + self.__a.dag()
        self.__y = -1.0j*(self.__a - self.__a.dag())

        # Define remaining terms from parameters
        self.set_from_params(self.__device.params)
        
        # Collapse operators and expectation of operators
        self.__cops = [tensor(destroy(ndim_r), destroy(ndim_t).dag()), tensor(destroy(ndim_r).dag(), destroy(ndim_t))]
        self.__scops = [
            np.sqrt(self.__decay_rate * (1 + self.__avg_nth)) * self.__a,
            np.sqrt(self.__decay_rate * self.__avg_nth) * self.__a.dag(),
        ]
        self.__eops = [self.__sigmam.dag() * self.__sigmam, self.__a.dag() * self.__a, self.__x, self.__y]

        # Superoperators
        self.__L = liouvillian(self.__device.get_dressed_H())
        self.__D = lindblad_dissipator(self.__cops[0], self.__cops[1])

        # Configure Langevin functions
        self.__langevin_setup()

    def first_drive_term(self, t, args):
        pulse = args['pulse']
        drive_freq = args['drive_freq']
        return pulse.pulse_function(t) * np.exp(1j * drive_freq * t)
    
    def second_drive_term(self, t, args):
        pulse = args['pulse']
        drive_freq = args['drive_freq']
        return pulse.pulse_function(t) * np.exp(-1j * drive_freq * t)

    def add_drive(self, pulse: Pulse):
        """
        Returns the dressed Hamiltonian with a drive term. Uses interaction Hamiltonian between
        cavity and microwave drive from section IV.F in

        Alexandre Blais, Arne L. Grimsmo, S.M. Girvin, and Andreas Wallraff
        Rev. Mod. Phys. 93, 025005

        and section 12.1.4 in

        Steck, Daniel Adam. Quantum and Atom Optics 2007.

        :param pulse: Pulse that is used to drive the cavity
        :return: the dressed Hamiltonian with added drive
        """
        if pulse.t[-1] > self.__timespan[-1]:
            raise QuantumDynamicsException('Drive pulse is longer than the timespan.')

        drive_freq = pulse.frequency
        kappa = self.__device.params['dynamics']['bath']['decay_rate']
        
        H1 = hbar * np.sqrt(kappa) * self.__a
        H2 = hbar * np.sqrt(kappa) * self.__a.dag()

        args = {'pulse': pulse, 'drive_freq': drive_freq}
        self.__args = args

        H = [self.__device.dressed_H, [H1, self.first_drive_term], [H2, self.second_drive_term]]
        self.__device.dressed_H = H

    def do_shot(self) -> Result:
        """
        Run a single shot of the device

        :return: QuTiP Result object with integrated dynamics
        """
        if self.__device is None:
            raise QuantumDynamicsException('Quantum device not configured.')
        
        if self.__timespan is None:
            raise QuantumDynamicsException('Timespan not configured.')
        
        options = {
            'method': self.__solver,
            'store_final_state': True,
            'map': 'parallel',
            'dt': self.__timespan[-1] / len(self.__timespan)
        }
        
        return smesolve(
            H=self.__device.get_dressed_H(),
            rho0=ket2dm(self.__rho_0),
            tlist=self.__timespan,
            c_ops=self.__cops,
            sc_ops=self.__scops,
            heterodyne=True,
            e_ops=self.__eops,
            ntraj=1,
            # options=options,
            # args=self.__args
        )
    