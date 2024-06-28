"""pulses.py: methods that generate and recognize pulses and tones in RF."""

__author__      = "Oliver Wolff, Santiago Nunez-Corrales, Samihr Hermes"
__copyright__   = "Copyright 2024, University of Illinois Urbana-Champaign"

from itertools import chain
from enum import Enum
from abc import abstractmethod
from scipy.signal import gausspulse
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import hvplot.pandas
pd.options.plotting.backend = 'holoviews'
import panel as pn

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
    Generic pulse base class

    :param frequency: frequency of pulse
    :param length: pulse duration to define length of created pulse
    :param amp: amplitude of pulse
    """
    def __init__(self, frequency: float, length: float, amp: float=1, nsigma: float=None, samples: int = SAMPLES) -> None:
        if length <= 0:
            raise WaveformException('Length must be positive')
        self.frequency = frequency
        self.length =length
        self.t = np.linspace(0, self.length, samples)
        self.amp = amp
        self.nsigma = nsigma
        self.inphase = None
        self.quadrature = None
        self.pulse_func_list = []
        self.type = None

    @staticmethod
    def create(type: str, **kwargs) -> 'Pulse':
        '''Factory method to create a pulse.
        If creating `EmptyPulse`: `length` is required.
        If creating `GaussianPulse`: `frequency`, `length` required at minimum.
        If creating `ConstantPulse`: `frequency`, `length` required.
        
        :param type: type of pulse to be created'''
        pulse_type = {
            'empty': EmptyPulse,
            'gaussian': GaussianPulse,
            'constant': ConstantPulse
        }

        if type in pulse_type:
            return pulse_type[type](**kwargs)
        else:
            raise ValueError(f'{type} is not a valid pulse type.')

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
        
        # columns = ['time', 'inphase', 'quadrature']
        # data = np.array([[self.t[i], self.inphase[i], self.quadrature[i]] for i in range(len(self.t))])

        # df = pd.DataFrame(data=data, columns = columns)
        # testPlot = df.hvplot(x='time', y=['inphase', 'quadrature'])
        # pane = pn.panel(testPlot)

        # server = pane.show()
        # server.stop()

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
        
        if not self.t[-1]==other.t[-1]:
            raise WaveformException('Superimposed pulses must be defined over the same time span')
        

        pulse = Pulse(frequency=self.frequency + other.frequency, length=self.length, amp=self.amp + other.amp)
        pulse.inphase = self.inphase + other.inphase
        pulse.quadrature = self.quadrature + other.quadrature
        pulse.t = self.t

        pulse.pulse_func_list.extend(self.pulse_func_list)
        pulse.pulse_func_list.extend(other.pulse_func_list)
        return pulse
    
    def __mul__(self, c):
        """
        Function to multiply amplitude of pulses. 
        
        :param c: Factor amplitude is multiplied by
        :return: Original pulse with scaled amplitude
        """
        if not (isinstance(c, float) or isinstance(c, int)):
            raise WaveformException(f'* may not be used between Pulse and object of type {type(c)}')

        pulse = Pulse(frequency=self.frequency, length=self.length, amp=c*self.amp)
        pulse.inphase = c * self.inphase
        pulse.quadrature = c * self.quadrature
        pulse.t = self.t
        return pulse

    def __rmul__(self, c):
        
        return self * c
    
    def pulse_function(self, t: float) -> float:
        if len(self.pulse_func_list) == 0:
            raise WaveformException('Pulse functions not accessed.')
        res = 0
        for fun in self.pulse_func_list:
            res += fun(t)
        return res
    
class EmptyPulse(Pulse):
    """
    An empty pulse which may be used as a buffer between others
    
    :param length: length of empty pulse
    """
    def __init__(self, length: float, samples: int=1000) -> None:
        super().__init__(frequency=0, length=length, samples=samples)
        self.inphase = np.zeros((samples))
        self.quadrature = np.zeros((samples))
        self.type = PulseType.EMPTY
        self.pulse_func_list.append(self.pulse_function)

    def pulse_function(self, t: float) -> float:
        '''Returns an empty pulse with zero amplitude everywhere'''
        return 0 * t
        
    
class GaussianPulse(Pulse):
    """
    Gaussian pulse for qubit control and calibration

    :param frequency: frequency of pulse
    :param length: pulse duration to define length of created pulse
    :param amp: amplitude of pulse
    :param nsigma: how many standard deviations to include in the pulse
    """
    def __init__(self, frequency: float, length: float, amp: float=1, nsigma: float=3, samples: int=1000) -> None:
        if length < 0:
            raise WaveformException('Length must be nonnegative')
        super().__init__(frequency, length, amp, nsigma, samples)
        temp_t = np.linspace(-self.length/2, self.length/2, samples)
        bw = self.nsigma / (self.length * self.frequency)
        inphase, quadrature = gausspulse(temp_t,
                                        self.frequency,
                                        bw=bw,
                                        retquad=True,
                                        retenv=False)
        self.inphase, self.quadrature = amp * inphase, amp * quadrature
        self.type = PulseType.GAUSSIAN
        self.pulse_func_list.append(self.pulse_function)

    def pulse_function(self, t: float) -> float:
        '''Returns the Gaussian pulse function'''
        bw = self.nsigma / (self.length * self.frequency)
        # this value is the default bandwidth reference chosen by scipy
        bwr = -6
        ref = pow(10., bwr / 20.)
        a = -(np.pi * self.frequency * bw) ** 2 / (4. * np.log(ref))

        t1 = t - self.length / 2
        return np.exp(-a * (t1 ** 2)) * np.exp(1j * 2 * np.pi * self.frequency * t1)
    
    
class ConstantPulse(Pulse):
    """
    Constant pulse for qubit control and calibration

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
        self.type = PulseType.CONSTANT
        self.pulse_func_list.append(self.pulse_function)

    def pulse_function(self, t: float) -> float:
        '''Returns the function for a constant pulse'''
        return np.exp(1j * self.frequency * t * (2 * np.pi) + self.phase)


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

    # FIXME: this method might not be compatible anymore with changes to pulse functions
    @staticmethod
    def concat(self, *pulses: Pulse) -> Pulse:
        """
        Concatenates an arbitrary number of pulses together
        
        :param pulses: the Pulse objects to be concatenated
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
            if t[i+1] < t[i]:
                t[i+1:] += t[i]-t[i+1]
        pulse.t = t

        return pulse
        
    def add(self, *pulses: Pulse) -> Pulse:
        """Adds pulses together by superimposing their waveforms. Each pulse must have the same number
        of sample points.
        
        :param pulses: the function accepts an arbitrary number of pulses to string add
        :return: the sum of all pulses passed in to the function"""
        lengths = np.array([len(p.inphase) for p in pulses])      

        if not np.all(lengths == lengths[0]):
            raise WaveformException('Pulses with different numbers of sample points may not be superimposed')
        
        return np.sum(pulses, axis=0)    

if __name__=='__main__':
    p1 = GaussianPulse(frequency=1, length=4, amp=1)
    p2 = ConstantPulse(frequency=1, length=4, amp=1)
    p3 = p1 + p2
    val = 0
    print('gaussian pulse:', p1.pulse_function(val))
    print('constant pulse:', p2.pulse_function(val))
    print('combined:', p3.pulse_function(val))
    p3.plot()