"""devices.py: Implementation of various transmon+TL devices"""

__author__ = "Santiago Nunez-Corrales, Oliver Wolff"
__copyright__ = "Copyright 2024, University of Illinois Urbana-Champaign"

import scqubits as scq
import jax
from dtwin.physics.base import DeviceType, AbstractQuantumDevice
from dtwin.system.exceptions import QuantumDeviceException
from typing import Dict
import numpy as np
from numpy import ndarray
from scipy.constants import hbar

# Provide convenient units
scq.set_units('GHz')


class TLineTransmonDevice(AbstractQuantumDevice):
    """
    A simple resonator-transmon device
    """

    def __init__(self, name, params: Dict):
        super().__init__(name, params)
        self.type = DeviceType.JC

        # Validate parameters
        if not self.validate_params():
            raise QuantumDeviceException('Parameters not correct')

        self.qubit_frequency = None
        self.resonator_frequency = None

        # Setup the system internally
        self.setup_system()

    def setup_system(self) -> None:
        """
        Prepare a system composed of a resonator for the transmission line
        and a transmon

        :return:
        """

        # Specify the system
        self.system = {
            'resonator': scq.Oscillator(
                E_osc = self.params['device']['resonator']['Eres'],
                truncated_dim = self.params['device']['resonator']['ndim_r']
            ),
            'transmon': scq.Transmon(
                EJ = self.params['device']['transmon']['EJ'],
                EC = self.params['device']['transmon']['EC'],
                ng = self.params['device']['transmon']['ng'],
                ncut = self.params['device']['transmon']['ncut'],
                truncated_dim = self.params['device']['transmon']['ndim_t'],
                evals_method = 'evals_jax_dense',
                esys_method = 'esys_jax_dense'
            )
        }

        # Use these elements to generate the Hilbert space
        self.hspace = scq.HilbertSpace(
            [self.system['resonator'], self.system['transmon']],
            # evals_method='evals_jax_dense',
            # esys_method='esys_jax_dense'
        )

        # Extract the bare Hamiltonian
        self.bare_H = self.hspace.bare_hamiltonian()

        # Add the coupling to the transmission line
        self.g = self.params['device']['coupling']['g']
        self.hspace.add_interaction(
            g=self.g,
            op1=self.system['transmon'].n_operator,
            op2=self.system['resonator'].annihilation_operator,
            add_hc=True
        )

        # Extract the dressed Hamiltonian after the interaction is added
        self.dressed_H = self.hspace.hamiltonian()

        # Now, generate a lookup table to the closes integer states
        self.hspace.generate_lookup()

        # Define the frequency of the transmon
        self.qubit_frequency = (np.sqrt(8 * self.params['device']['transmon']['EJ'] * self.params['device']['transmon']['EC'])
                        - self.params['device']['transmon']['EC']) / hbar
        
        # Define the frequency of the resonator
        self.resonator_frequency = self.params['device']['resonator']['Eres'] / hbar

    def validate_params(self) -> bool:
        """
        Validate parameters to the transmission line - transmon

        :return: True if parameters are correct and complete
                 False otherwise
        """
        jc_params = [
            'EC',
            'EJ',
            'ng',
            'Eres',
            'g',
            'ndim_t',
            'ndim_r',
            'ncut'
        ]

        resonator_params = set(self.params['device']['resonator'].keys())
        transmon_params = set(self.params['device']['transmon'].keys())
        coupling_params = set(self.params['device']['coupling'].keys())
        in_pars = resonator_params.union(transmon_params).union(coupling_params)

        if self.params is not None:
            return set(jc_params).symmetric_difference(in_pars) == set()
        else:
            return False

    def get_ops(self) -> Dict[str, ndarray]:
        """
        Obtain the list of relevant operators per each component of the device to then
        compute dynamics with it. For the moment, only the resonator operator interacts
        with the cavity directly, as reflected later in the in dynamics.

        :return:
        """

        ops = {
            'resonator': self.system['resonator'].annihilation_operator(),
            'transmon': self.system['transmon'].n_operator()
        }

        return ops
    