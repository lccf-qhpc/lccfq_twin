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

        # Setup the system internally
        self.__setup_system()

    def __setup_system(self) -> None:
        """
        Prepare a system composed of a resonator for the transmission line
        and a transmon

        :return:
        """

        # Specify the system
        self.system = {
            'resonator': scq.Oscillator(
                E_osc = self.params['resonator']['Eres'],
                truncated_dim = self.params['resonator']['ndim_r']
            ),
            'transmon': scq.Transmon(
                EJ = self.params['transmon']['EJ'],
                EC = self.params['transmon']['EC'],
                ng = self.params['transmon']['ng'],
                truncated_dim = self.params['transmon']['ndim_t'],
                evals_method = 'evals_jax_dense',
                esys_method = 'esys_jax_dense'
            )
        }

        # Use these elements to generate the Hilbert space
        self.hspace = scq.HilbertSpace(
            [self.system['resonator'], self.system['transmon']],
            evals_method='evals_jax_dense',
            esys_method='esys_jax_dense'
        )

        # Extract the bare Hamiltonian
        self.bare_H = self.hspace.bare_hamiltonian()

        # Add the coupling to the transmission line
        self.g = self.params['coupling']['g']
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
        self.qubit_frequency = (np.sqrt(8 * self.params['transmon']['EJ'] * self.params['transmon']['EC'])
                        - self.params['transmon']['EC']) / hbar
        
        # Define the frequency of the resonator
        self.resonator_frequency = self.params['resonator']['Eres'] / hbar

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
            'ndim_r'
        ]

        in_pars = set(self.params['resonator'].keys()).union(set(self.params['transmon'].keys()))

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
    
    def add_drive(self, drive_freq):
        """
        Jaynes-Cummings Hamiltonian with a drive term
        """
        # TODO: find the drive term
        # H = self.dressed_H + (hbar * drive_freq)
        pass