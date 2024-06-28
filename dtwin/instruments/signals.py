"""signals.py: methods that simulate the classical part of the transmission line RF."""

__author__      = "Oliver Wolff, Santiago Nunez-Corrales, Samihr Hermes"
__copyright__   = "Copyright 2024, University of Illinois Urbana-Champaign"

import numpy as np
from enum import Enum
from abc import abstractmethod
from scipy.constants import k
from dtwin.instruments.pulses import Pulse

# impedance of transmission line in ohms
# TODO: add all parameters to config
IMPEDANCE = 50

def dBm_to_watts(dBm: float) -> float:
    '''Converts dBm to watts'''
    return 10**((dBm - 30) / 10)


def watts_to_dBm(watts: float) -> float:
    '''Converts watts to dBm'''
    return 10 * np.log10(watts) + 30


class SignalProcessorException(Exception):
    def __init__(self, error: str) -> None:
        super().__init__('Signal Processor Exception:', error)


class ProcessorType(Enum):
    '''Enum class for types of signal processors'''
    ATTENUATOR = 'attenuator'
    AMPLIFIER = 'amplifier'
    IQMIXER = 'iqmixer'


class SignalProcessor:
    '''SignalProcessor class that will apply a process to a given signal.'''
    def __init__(self) -> None:
        self.attenuation = None
        self.gain = None
        self.noise_temp = None
        self.type = None
        self.bandwidth = None
    
    @staticmethod
    def create(type: str, params: dict=None, **kwargs) -> 'SignalProcessor':
        '''Factory method to create a signal processor.
        If creating amplifier: `gain`, `noise_temp`, `bandwidth` are required.
        If creating attenuator: `attenuation` is required.
        
        :param type: type of signal processor
        :param params: optional dictionary to specify device parameters'''
        processor_type = {
            'attenuator': Attenuator,
            'amplifier': Amplifier,
            'iqmixer': IQMixer
        }

        if not type in processor_type:
            raise ValueError(f'{type} is not a valid signal processor type')

        if not params and not kwargs:
            raise SignalProcessorException('Parameters needed to create processor')

        if params:
            return processor_type[type](**params)
        else:
            return processor_type[type](**kwargs)

    @abstractmethod
    def apply(self, signal: Pulse) -> None:
        pass


class Attenuator(SignalProcessor):
    '''Attenuator class that will attenuate a given input signal. Attenuation value is given in dBm.

    :param attenuation: attenuation value in dB'''
    def __init__(self, attenuation: float) -> None:
        super().__init__()
        self.type = ProcessorType.ATTENUATOR
        self.attenuation = attenuation

    def apply(self, signal: Pulse) -> None:
        '''Attenuates the input signal'''
        pwr_i = watts_to_dBm(signal.amp**2 / IMPEDANCE) # converting power of input signal to dBm
        pwr_f = pwr_i - self.attenuation # calculating power of output signal
        signal.amp = np.sqrt(dBm_to_watts(pwr_f) * IMPEDANCE) # converting to voltage of output signal


class Amplifier(SignalProcessor):
    '''Amplifier class that will amplify a given input signal. Gain value is given in dBm.
    
    :param gain: gain value in dB
    :param noise_temp: noise temperature spec in Kelvin
    :param bandwidth: bandwidth of the amplifier in Hz'''
    def __init__(self, gain: float, noise_temp: float, bandwidth: float):
        super().__init__()
        self.gain = gain
        self.type = ProcessorType.AMPLIFIER
        self.noise_temp = noise_temp
        self.bandwidth = bandwidth

    def apply(self, signal: Pulse):
        '''Amplifies the input signal'''
        pwr_i = watts_to_dBm(signal.amp**2 / IMPEDANCE) # converting power of input signal to dBm
        pwr_f = pwr_i + self.gain # calculating power of output signal
        signal.amp = np.sqrt(dBm_to_watts(pwr_f) * IMPEDANCE) # converting to voltage of output signal

        noise_pwr = k * self.noise_temp * self.bandwidth # calculating noise power
        noise_amp = np.sqrt(noise_pwr * IMPEDANCE)
        
        signal.inphase += np.random.normal(0, np.sqrt(noise_amp), len(signal.inphase)) # adding noise to in-phase signal
        signal.quadrature += np.random.normal(0, np.sqrt(noise_amp), len(signal.quadrature)) # adding noise to quadrature signal


# TODO: Implement class
class IQMixer:
    '''IQ Mixer class that will modulate input signals'''
    pass