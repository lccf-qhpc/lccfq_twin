"""signals.py: methods that simulate the classical part of the transmission line RF."""

__author__      = "Oliver Wolff, Santiago Nunez-Corrales, Samihr Hermes"
__copyright__   = "Copyright 2024, University of Illinois Urbana-Champaign"

import numpy as np
from dtwin.instruments.pulses import Pulse
# TODO: once refactored, uncommend line below and delete the line after
# from dtwin.specs.constants import tl_resistance

# resistance of transmission line
tline_resistance = 50

def dBm_to_watts(dBm: float) -> float:
    '''Converts dBm to watts'''
    return 10**((dBm - 30) / 10)


def watts_to_dBm(watts: float) -> float:
    '''Converts watts to dBm'''
    return 10 * np.log10(watts) + 30


class Attenuator:
    '''Attenuator class that will attenuate a given input signal. Attenuation value is given in dBm.'''
    def __init__(self, attenuation: float):
        self.attenuation = attenuation

    def apply(self, signal: Pulse) -> Pulse:
        '''Attenuates the input signal'''
        attenuation_watts = dBm_to_watts(self.attenuation)
        return signal * attenuation_watts


class Amplifier:
    '''Amplifier class that will amplify a given input signal. Gain value is given in dBm.'''
    def __init__(self, gain: float):
        self.gain = gain

    def apply(self, signal: Pulse) -> Pulse:
        '''Amplifies the input signal'''
        gain_watts = dBm_to_watts(self.gain)
        return signal * gain_watts


class IQMixer:
    pass