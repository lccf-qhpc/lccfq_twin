"""pulses.py: methods that generate and recognize pulses and tones in RF."""

__author__      = "Oliver Wolff, Santiago Nunez-Corrales, Samihr Hermes"
__copyright__   = "Copyright 2024, University of Illinois Urbana-Champaign"

import operator
from itertools import chain
from enum import Enum
from scipy.signal import *
import numpy as np
import matplotlib.pyplot as plt

# types of supported pulses
PULSE_TYPES = ['gaussian', 'constant', 'empty']
# number of points sampled for each pulse
SAMPLES = 1000

class PulseType(Enum):
    CONSTANT = 'constant'
    GAUSSIAN = 'gaussian'
    EMPTY = 'empty'


class WaveformException(Exception):
    """
    Exception to handle invalid parameters for waveform generation
    """
    def __init__(self, error: str) -> None:
        super().__init__("Waveform Exception: ", error)


class Pulse:
    """
    Generic pulse that will be sent to devices in fridge

    :param frequency: frequency of pulse
    :param length: pulse duration to define length of created pulse
    :param amp: amplitude of pulse
    """
    def __init__(self, frequency: float, length: float, amp: float=1, samples: int = SAMPLES) -> None:
        if length <= 0:
            raise WaveformException('Length must be positive')
        self.frequency = frequency
        self.length =length
        self.t = np.linspace(0, self.length, samples)
        self.start = 0
        self.end = 0
        self.amp = amp

    def plot(self):
        """
        Plots a pulse waveform
        """
        if len(self.inphase) != len(self.quadrature):
            raise WaveformException('In-phase and quadrature are of different lengths')
        
        plt.plot(self.t, self.inphase, label = 'in-phase component')
        plt.plot(self.t, self.quadrature, label = 'quadrature component')
        plt.legend()
        plt.show()

    def __add__(self, other):
        """
        Function to superimpose pulses. Pulses must have same number of datapoints.
        
        :param other: Pulse whose components are to be added to self
        :return: superimposed pulses
        """
        if not isinstance(other, Pulse):
            raise WaveformException(f'+ may not be used between Pulse and object of type {type(other)}')
        
        if not (
            len(self.inphase) == len(other.inphase) and
            len(self.quadrature) == len(other.quadrature)
        ):
            raise WaveformException('Pulses with different numbers of sample points may not be superimposed')
        
        if not (self.t == other.t).all:
            raise WaveformException('Superimposed pulses must be defined over the same time span')
        

        pulse = Pulse(frequency=0, length=self.length, amp=self.amp + other.amp)
        pulse.inphase = self.inphase + other.inphase
        pulse.quadrature = self.quadrature + other.quadrature
        pulse.t = self.t

        return pulse


class EmptyPulse(Pulse):
    """
    An empty pulse which may be used as a buffer between others
    
    :param length: length of empty pulse
    """
    def __init__(self, length: float, samples: int=1000) -> None:
        super().__init__(frequency=0, length=length)
        self.inphase = np.zeros((SAMPLES))
        self.quadrature = np.zeros((SAMPLES))
        
    
class GaussianPulse(Pulse):
    """
    Gaussian pulse used in qubit control and calibration

    :param frequency: frequency of pulse
    :param length: pulse duration to define length of created pulse
    :param amp: amplitude of pulse
    """
    def __init__(self, frequency: float, length: float, amp: float=1, samples: int=1000) -> None:
        if length < 0:
            raise WaveformException('Length must be nonnegative')
        super().__init__(frequency, length, amp, samples)

        temp_t = np.linspace(-self.length/2, self.length/2, samples)
        inphase, quadrature = gausspulse(temp_t,
                                        self.frequency,
                                        bw=2.5 / (self.length * self.frequency),
                                        retquad=True,
                                        retenv=False)
        self.inphase, self.quadrature = amp * inphase, amp * quadrature


class ConstantPulse(Pulse):
    """
    Constant pulse generated to probe devices

    :param frequency: frequency of pulse
    :param length: pulse duration to define length of created pulse
    :param amp: amplitude of pulse
    """
    def __init__(self, frequency: float, length: float, phase: float=0, amp: float=1, samples: int=1000) -> None:
        super().__init__(frequency, length, amp, samples)
        self.phase = phase
        inphase = np.cos(self.frequency * self.t * (2 * np.pi) + phase)
        quadrature = np.sin(self.frequency * self.t * (2 * np.pi) + phase)
        self.inphase, self.quadrature = amp * inphase, amp * quadrature


class PulseFactory(Pulse):
#     """
#     Class which creates complex pulses from basic building blocks

#     :param frequency: frequency of pulse
#     :param length: pulse duration to define length of created pulse
#     """
#     def __init__(self, length: float) -> None:
#         super().__init__(frequency=0, length=length)
#         self.inphase = np.array([])
#         self.quadrature = np.array([])
#         self.length = length

#     def concatenate(self, pulse_i, pulse_q, pulse_t) -> Pulse:
#         """
#         Function which concatenates the array-like attributes of two pulses
        
#         :param pulse_i: the inphase component of another pulse
#         :param pulse_q: the quadrature component of another pulse
#         :param pulse_t: the time array associated with the other pulse
#         """
#         self.inphase = list(chain.from_iterable(pulse_i))
#         self.quadrature = list(chain.from_iterable(pulse_q))

#         t = pulse_t.flatten()

#         for i in range(len(t)-1):
#             if t[i+1]<t[i]:
#                 t[i+1:]+=t[i]-t[i+1]
#         self.t = t

#     def __add__(self, other: Pulse) -> Pulse:
#         """
#         Function to superimpose pulses. Pulses must have same number of datapoints.
        
#         :param other: Pulse whose components are to be added to self
#         :return: superimposed pulses
#         """
#         if not isinstance(other, Pulse):
#             raise WaveformException(f'+ may not be used between Pulse and object of type {type(other)}')
        
#         if not (
#             len(self.inphase) == len(other.inphase) and
#             len(self.quadrature) == len(other.quadrature)
#         ):
#             raise WaveformException('Pulses with different numbers of sample points may not be superimposed')
        
#         if not (self.t == other.t).all:
#             raise WaveformException('Superimposed pulses must be defined over the same time span')
        

#         pulse = Pulse(frequency=0, length=self.length, amp=self.amp + other.amp)
#         pulse.inphase = self.inphase + other.inphase
#         pulse.quadrature = self.quadrature + other.quadrature
#         pulse.t = self.t

#         return pulse
    pass


class WaveformGenerator:
    """
    A simple waveform generator to create custom pulses
    """
    def __init__(self) -> None:
        pass

    def gaussian_pulse(self, frequency: float, length: float, amp: float = 1, samples: int=1000) -> Pulse:
        """
        Creates and returns a new constant pulse based on user input
        :param frequency: the frequency of the pulse to be created
        :param length: length of pulse to be created
        :param amp: amplitude of pulse
        :return: resultant pulse
        """
        pulse = GaussianPulse(frequency, length, amp, samples)
        return pulse
    
    def constant_pulse(self, frequency: float, length: float, phase: float=0, amp: float=1, samples: int=1000) -> Pulse:
        """
        Creates and returns a new constant pulse based on user input
        :param frequency: the frequency of the pulse to be created
        :param length: length of pulse to be created
        :param phase: phase of constant waveform
        :param amp: amplitude of pulse
        :return: resultant pulse
        """
        pulse = ConstantPulse(frequency, length, phase, amp, samples)
        return pulse
    
    def empty_pulse(self, length: float, samples: int=1000) -> Pulse:
        """
        Creates and returns a new empty pulse based on user input
        
        :param length: the length of empty pulse to be created
        :return: resultant pulse
        """
        pulse = EmptyPulse(length, samples)
        return pulse

    def concat(self, *pulses: Pulse) -> Pulse:
        """
        Concatenates an arbitrary number of pulses together
        
        :param *pulses: the Pulse objects to be concatenated
        :return: a new pulse train
        """
        if not all( isinstance(p, Pulse) for p in pulses):
            raise TypeError('Concatenation requires all arguments be pulses')
        
        length = np.sum( [p.length for p in pulses] )
        pulse = Pulse(frequency=0, length=length)
        pulse_i, pulse_q = np.array([p.inphase for p in pulses]), np.array([p.quadrature for p in pulses])
        pulse_t = np.array([p.t for p in pulses])

        pulse.inphase = list(chain.from_iterable(pulse_i))
        pulse.quadrature = list(chain.from_iterable(pulse_q))

        t = pulse_t.flatten()

        for i in range(len(t)-1):
            if t[i+1]<t[i]:
                t[i+1:]+=t[i]-t[i+1]
        pulse.t = t

        return pulse
        
    def add(self, *pulses: Pulse) -> Pulse:
        """Adds pulses together by superimposing their waveforms. Each pulse must have the same number
        of sample points.
        
        :param pulses*: the function accepts an arbitrary number of pulses to string add
        :return: the sum of all pulses passed in to the function"""
        lengths = np.array([len(p.inphase) for p in pulses])      

        if not np.all(lengths == lengths[0]):
            raise WaveformException('Pulses with different numbers of sample points may not be superimposed')
        
        return np.sum(pulses, axis=0)
            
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

if __name__ == '__main__':


    gen = WaveformGenerator()

    e = gen.empty_pulse(2)
    g = gen.gaussian_pulse(frequency=1, length=6, amp=2)
    w1 = gen.concat(e, g, e)
    w2 = gen.constant_pulse(frequency=20, length=10, amp=0.1, samples = 3000)
    w3 = w1+w2
    w3.plot()
    
