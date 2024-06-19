"""signals.py: methods that simulate the classical part of the transmission line RF."""

__author__      = "Oliver Wolff, Santiago Nunez-Corrales, Samihr Hermes"
__copyright__   = "Copyright 2024, University of Illinois Urbana-Champaign"

import numpy as np
import warnings
from dtwin.instruments.pulses import Pulse
# TODO: would like to add a module to store constants in specs. could also be in device config file
# from dtwin.specs.constants import tl_resistance

# resistance of transmission line
tline_resistance = 50

def dBm_to_watts(dBm: float) -> float:
    '''Converts dBm to watts'''
    return 10**((dBm - 30) / 10)


def watts_to_dBm(watts: float) -> float:
    '''Converts watts to dBm'''
    return 10 * np.log10(watts) + 30


# TODO: currently using assumption that attenuation has negligible associated noise (or this noise can be wrapped into amplification)
class Attenuator:
    '''Attenuator class that will attenuate a given input signal. Attenuation value is given in dBm.

    :param attenuation: attenuation value in dBm'''
    def __init__(self, attenuation: float):
        self.attenuation = attenuation

    def apply(self, signal: Pulse):
        '''Attenuates the input signal'''
        pwr_i = watts_to_dBm(signal.amp**2 / tline_resistance) # converting power of input signal to dBm
        pwr_f = pwr_i - self.attenuation # calculating power of output signal
        signal.amp = np.sqrt(dBm_to_watts(pwr_f) * tline_resistance) # converting to voltage of output signal


# TODO: calculate added noise in terms of photon number (Steck chapter 12 eq 12.123)
class Amplifier:
    '''Amplifier class that will amplify a given input signal. Gain value is given in dBm.
    
    :param gain: gain value in dBm
    :param noise: noise value in dBm (default 0.0)'''
    def __init__(self, gain: float, noise: float = 0.0):
        self.gain = gain
        self.noise = noise

        if noise < 0:
            raise ValueError('Noise value must be non-negative')
        elif noise == 0.0:
            warnings.warn('No noise value given, noise will be zero', UserWarning)

    def apply(self, signal: Pulse):
        '''Amplifies the input signal'''
        pwr_i = watts_to_dBm(signal.amp**2 / tline_resistance) # converting power of input signal to dBm
        pwr_f = pwr_i + self.gain
        signal.amp = np.sqrt(dBm_to_watts(pwr_f) * tline_resistance) # converting to voltage of output signal
        
        signal.inphase += np.random.normal(0, self.noise, len(signal.inphase)) # adding noise to in-phase signal
        signal.quadrature += np.random.normal(0, self.noise, len(signal.quadrature)) # adding noise to quadrature signal


class IQMixer:
    pass