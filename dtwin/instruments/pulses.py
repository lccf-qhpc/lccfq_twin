"""pulses.py: methods that generate and recognize pulses and tones in RF."""

__author__      = "Oliver Wolff, Santiago Nunez-Corrales, Samihr Hermes"
__copyright__   = "Copyright 2024, University of Illinois Urbana-Champaign"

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
    """Exception to handle invalid parameters for waveform generation"""
    def __init__(self, error: str) -> None:
        super().__init__("Waveform Exception: ", error)


class Pulse:
    """Generic pulse that will be sent to devices in fridge

    :param frequency: frequency of pulse
    :param length: pulse duration to define length of created pulse
    :param amp: amplitude of pulse"""
    def __init__(self, frequency: float, length: float, amp: float=None) -> None:
        if length <= 0:
            raise WaveformException('Length must be positive')
        self.frequency = frequency
        self.length =length
        self.t = np.linspace(0, self.length, SAMPLES) 
        self.start = 0
        self.end = 0
        self.amp = amp

    def plot(self):
        plt.plot(self.t, self.inphase, label = 'in-phase component')
        plt.plot(self.t, self.quadrature, label = 'quadrature component')
        plt.legend()
        plt.show()


class EmptyPulse(Pulse):
    """An empty pulse which may be used as a buffer between others
    
    :param length: length of empty pulse"""
    def __init__(self, length: float) -> None:
        super().__init__(frequency=0, length=length)
        self.inphase = np.zeros((SAMPLES))
        self.quadrature = np.zeros((SAMPLES))
        
    
class GaussianPulse(Pulse):
    """Gaussian pulse used in qubit control and calibration

    :param frequency: frequency of pulse
    :param length: pulse duration to define length of created pulse
    :param amp: amplitude of pulse"""
    def __init__(self, frequency: float, length: float, amp: float=1) -> None:
        if length < 0:
            raise WaveformException('Length must be nonnegative')
        super().__init__(frequency, length)

        temp_t = np.linspace(-self.length/2, self.length/2, SAMPLES)
        inphase, quadrature = gausspulse(temp_t,
                                                   self.frequency,
                                                   bw=2.5 / (self.length * self.frequency),
                                                   retquad=True,
                                                   retenv=False)
        self.inphase, self.quadrature = amp * inphase, amp * quadrature


class ConstantPulse(Pulse):
    """Constant pulse generated to probe devices

    :param frequency: frequency of pulse
    :param length: pulse duration to define length of created pulse
    :param amp: amplitude of pulse"""
    def __init__(self, frequency: float, length: float, phase: float=0, amp: float=1) -> None:
        super().__init__(frequency, length)
        self.phase = phase
        inphase = np.cos(self.frequency * self.t + phase)
        quadrature = np.sin(self.frequency * self.t + phase)
        self.inphase, self.quadrature = amp * inphase, amp * quadrature


class PulseFactory(Pulse):
    """
    Class which creates complex pulses from basic building blocks

    :param frequency: frequency of pulse
    :param length: pulse duration to define length of created pulse
    param num_pulses: the number of pulses being chained together"""
    def __init__(self, length: float) -> None:
        super().__init__(frequency=0, length=length)
        self.inphase = np.array([])
        self.quadrature = np.array([])
        self.length = length

    def concat(self, pulse_i, pulse_q, pulse_t) -> Pulse:
        self.inphase = list(chain.from_iterable(pulse_i))
        self.quadrature = list(chain.from_iterable(pulse_q))

        t = pulse_t.flatten()

        for i in range(len(t)-1):
            if t[i+1]<t[i]:
                t[i+1:]+=t[i]-t[i+1]
        self.t = t


class WaveformGenerator:
    """
    A simple waveform generator to create custom pulses"""
    def __init__(self) -> None:
        pass

    def gaussian_pulse(self, frequency: float, length: float, amp: float = 1) -> Pulse:
        """Creates and returns a new constant pulse based on user input
        :param frequency: the frequency of the pulse to be created
        :param length: length of pulse to be created
        :param amp: amplitude of pulse

        :return: resultant pulse"""
        pulse = GaussianPulse(frequency, length, amp)
        return pulse
    
    def constant_pulse(self, frequency: float, length: float, phase: float=0, amp: float=1) -> Pulse:
        """Creates and returns a new constant pulse based on user input
        :param frequency: the frequency of the pulse to be created
        :param length: length of pulse to be created
        :param phase: phase of constant waveform
        :param amp: amplitude of pulse

        :return: resultant pulse"""
        pulse = ConstantPulse(frequency, length, phase, amp)
        return pulse
    
    def empty_pulse(self, length: float) -> Pulse:
        """Creates and returns a new empty pulse based on user input
        
        :param length: the length of empty pulse to be created
        
        :return: resultant pulse"""
        pulse = EmptyPulse(length)
        return pulse

    def add(self, *pulses: Pulse) -> Pulse:
        """Concatenates an arbitrary number of pulses together
        
        :param *pulses: the Pulse objects to be concatenated

        :return: a new pulse train
        """
        if not all( isinstance(p, Pulse) for p in pulses):
            raise TypeError('Concatenation requires all arguments be pulses')
        
        length = np.sum( [p.length for p in pulses] )
        pulse = PulseFactory(length)
        pulse_i, pulse_q = np.array([p.inphase for p in pulses]), np.array([p.quadrature for p in pulses])
        pulse_t = np.array([p.t for p in pulses])
        pulse.concat(pulse_i, pulse_q, pulse_t)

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

if __name__ == '__main__':
    gen = WaveformGenerator()

    p1 = gen.gaussian_pulse(frequency=1, length=10, amp=3)
    p2 = gen.empty_pulse(length=5)
    p3 = gen.gaussian_pulse(frequency=0.1, length=20)
    p4 = gen.constant_pulse(frequency=3, length=6)
    p5 = gen.add(p1, p2, p3, p4)
    p5.plot()
