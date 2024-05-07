"""devices.py: Implementation of various transmon+TL devices"""

__author__ = "Santiago Nunez-Corrales, Oliver Wolff"
__copyright__ = "Copyright 2024, University of Illinois Urbana-Champaign"

import scqubits as scq
from typing import Dict, List, Union
from dtwin.physics.base import DeviceType, AbstractQuantumDevice

# Provide convenient units
scq.set_units('GHz')


class QuantumDeviceException(Exception):
    """
    Exceptions for a quantum device
    """

    def __init__(self, error: str) -> None:
        super().__init__("Device error: ", error)


class TLineTransmonDevice(AbstractQuantumDevice):
    """
    A simple resonator-transmon device
    """

    def __init__(self, name, params: Dict[str, Union[int, float]]):
        super().__init__(name, params)
        self.type = DeviceType.JC

        # Validate parameters
        if not self.validate_params():
            raise QuantumDeviceException('Parameters not correct')

    def setup_system(self) -> None:
        """
        Prepare a system composed of a resonator for the transmission line
        and a transmon

        :return:
        """

        # Specify the system
        self.system = {
            'resonator': scq.Oscillator(
                self.params['Eosc'],
                self.params['ndim_r']
            ),
            'transmon': scq.Transmon(
                self.params['EJ'],
                self.params['EC'],
                self.params['ng'],
                self.params['ndim_t']
            )
        }

        # Use these elements to generate the Hilbert space
        self.hspace = scq.HilbertSpace([self.system['resonator'],
                                        self.system['transmon']])

        # Extract the bare Hamiltonian
        self.bare_H = self.hspace.bare_hamiltonian()

        # Add the coupling to the transmission line
        self.hspace.add_interaction(
            g_strength=self.params['Cg'],
            op1=self.system['transmon'].n_operator,
            op2=self.system['resonator'].creation_operator,
            add_hc=True
        )

        # Extract the dressed Hamiltonian after the interaction is added
        self.dressed_H = self.hspace.hamiltonian()

        # Now, generate a lookup table to the closes integer states
        self.hspace.generate_lookup()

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
            'Cg',
            'ndim_t',
            'ndim_r'
        ]

        if not self.params is None:
            return set(jc_params).symmetric_difference(self.params.keys()) == set()
        else:
            return False
