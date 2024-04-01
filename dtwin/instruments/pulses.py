"""pulses.py: methods that generate and recognize pulses and tones in RF."""

__author__      = "Oliver Wolff, Santiago Nunez-Corrales, Samihr Hermes"
__copyright__   = "Copyright 2024, University of Illinois Urbana-Champaign"

from scipy.signal import *
import numpy as np
from itertools import chain
from enum import Enum


PULSE_TYPES = ['gaussian', 'constant']

class PulseType(Enum):
    CONSTANT = 'constant'
    GAUSSIAN = 'gaussian'


class WaveformException(Exception):
    """Exception to handle invalid parameters for waveform generation
    """
    def __init__(self, error: str) -> None:
        super().__init__("Waveform Exception: ", error)


class Pulse:
    """Generic pulse that will be sent to devices in fridge

    :param frequency: frequency of pulse
    :param length: pulse duration to define length of created pulse
    """
    def __init__(self, frequency: float, length: float) -> None:
        self.frequency = frequency
        self.length =length
        self.start = 0
        self.end = 0

class EmptyPulse(Pulse):
    """An empty pulse which may be used as a buffer between others
    
    :param length: length of empty pulse
    """
    def __init__(self, length: float) -> None:
        super().__init__(length, frequency=0)
        
    
class GaussianPulse(Pulse):
    """Gaussian pulse used in qubit control and calibration

    :param frequency: frequency of pulse
    :param length: pulse duration to define length of created pulse
    """
    def __init__(self, frequency: float, length: float) -> None:
        if length < 0:
            raise WaveformException('Length must be nonnegative')
        super().__init__(frequency, length)

        t = np.linspace(-self.length/2, self.length/2, 1000)
        self.inphase, self.quadrature = gausspulse(t,
                                                   self.frequency,
                                                   bw=2.5 / (self.length * self.frequency),
                                                   retquad=True,
                                                   retenv=False)


class ConstantPulse(Pulse):
    """Constant pulse generated to probe devices

    :param frequency: frequency of pulse
    :param length: pulse duration to define length of created pulse
    """
    def __init__(self, frequency: float, length: float, phase: float=0) -> None:
        if length < 0:
            raise WaveformException('Length must be nonnegative')
        super().__init__(frequency, length)
        self.phase = phase

        t = np.linspace(0, self.length, 1000) 
        self.inphase = np.cos(self.frequency * t + phase)
        self.quadrature = np.sin(self.frequency * t + phase)


class PulseFactory(Pulse):
    """
    Class which creates complex pulses from basic building blocks
    """
    def __init__(self, frequency: float, length:float) -> None:
        super().__init__(frequency, length)
        self.inphase = np.array([])
        self.quadrature = np.array([])

    def concat(self, pulse_i, pulse_q) -> Pulse:
        self.inphase = list(chain(pulse_i))
        self.quadrature = list(chain(pulse_q))


class WaveformGenerator:
    """
    A simple waveform generator to create Gaussian and constant pulses
    """
    def __init__(self) -> None:
        pass
    
    def create_pulse(frequency: float, length: float, waveform: PulseType) -> Pulse:
        """Creates and returns a new pulse based on user input
        :param frequency: the frequency of the pulse to be created
        :param length: length of pulse to be created
        :param waveform: type of waveform to be created. valid types are 'gaussian' and 'constant'

        :return: resultant pulse
        """
        if waveform not in PULSE_TYPES:
            raise WaveformException('Invalid waveform type')

        # forms = {
        #     PulseType.CONSTANT: ConstantPulse,
        #     PulseType.GAUSSIAN: GaussianPulse
        # }

        # return forms[waveform](frequency, length)

        if waveform == PulseType.GAUSSIAN:
           pulse = GaussianPulse(frequency, length)
        elif waveform == PulseType.CONSTANT:
           pulse = ConstantPulse(frequency, length, phase=0)

        return pulse
    
    def add(self, *pulses) -> Pulse:
        """Concatenates an arbitrary number of pulses together
        
        :param *pulses: the Pulse objects to be concatenated

        :return: a new pulse train
        """
        if not all( isinstance(pulses, Pulse) ):
            raise TypeError('Concatenation requires all arguments be pulses')
        
        length = np.sum( [p.length for p in pulses] )
        pulse = PulseFactory(None, length)
        pulse_i, pulse_q = [p.inphase for p in pulses], [p.quadrature for p in pulses]
        pulse.concat(pulse_i, pulse_q)

        return pulse
        

# @dataclass
class PulseTrain:
    def __init__(self) -> None:
        self.train = []
    
    
    def concat(Pulse):
        pass


class Concat:
    pass

class SimpleADCBox:
    pass