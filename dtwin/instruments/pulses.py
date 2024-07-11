"""pulses.py: methods that generate and recognize pulses and tones in RF."""

__author__      = "Oliver Wolff, Santiago Nunez-Corrales, Samihr Hermes"
__copyright__   = "Copyright 2024, University of Illinois Urbana-Champaign"

from itertools import chain
from enum import Enum
from abc import abstractmethod
from scipy.signal import gausspulse
import numpy as np
import matplotlib.pyplot as plt
# import pandas as pd
# import hvplot.pandas
# pd.options.plotting.backend = 'holoviews'
# import panel as pn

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
    :param end: end time of the pulse
    :param start: start time of the pulse
    :param amp: amplitude of pulse
    :param nsigma: the number of standard deviations to include for Gaussian
    """
    def __init__(self, frequency: float, end: float, start: float=0.,
                 amp: float=1, nsigma: float=None, samples: int = SAMPLES) -> None:
        if end <= start:
            raise WaveformException('Length must be positive')
        self.frequency = frequency
        self.start = start
        self.end = end
        self.amp = amp
        self.nsigma = nsigma
        self.length = self.end - self.start
        self.t = np.linspace(self.start, self.end, samples)        
        self.inphase = None
        self.quadrature = None
        self.pulse_func_list = []
        self.type = None
        self.phase = None

    @staticmethod
    def create(type: str, params: dict=None, **kwargs) -> 'Pulse':
        '''Factory method to create a pulse.
        If creating `EmptyPulse`: `length` is required.
        If creating `GaussianPulse`: `frequency`, `length` required at minimum.
        If creating `ConstantPulse`: `frequency`, `length` required.
        
        :param pulse_type: type of pulse to be created
        :param params: optional dictionary of parameters for the pulse'''
        pulse_types = {
            'empty': EmptyPulse,
            'gaussian': GaussianPulse,
            'constant': ConstantPulse
        }

        if not params and not kwargs:
            raise WaveformException('Parameters needed to create pulse.')
        
        if not type in pulse_types:
            raise ValueError(f'{type} is not a valid pulse type.')

        if params:
            return pulse_types[type](**params)
        else:
            return pulse_types[type](**kwargs)

    def plot(self):
        """
        Plots a pulse waveform
        """
        if len(self.inphase) != len(self.quadrature):
            raise WaveformException('In-phase and quadrature are of different lengths')
        
        plt.plot(self.t, self.inphase, label = 'in-phase component')
        plt.plot(self.t, self.quadrature, label = 'quadrature component')
        plt.xlabel('Time (s)')
        plt.ylabel('Amplitude')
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
        if not isinstance(other, Pulse) :
            raise WaveformException(f'+ may not be used between Pulse and object of type {type(other)}')
        
        if not (
            len(self.inphase) == len(other.inphase) and
            len(self.quadrature) == len(other.quadrature)
        ):
            raise WaveformException('Pulses with different numbers of sample points may not be superimposed')
        
        if not self.t[0] == other.t[0] and self.t[-1]==other.t[-1]:
            raise WaveformException('Superimposed pulses must be defined over the same time span')
        
        nsigma = self.nsigma if self.nsigma is not None else other.nsigma
        # FIXME: output frequency not correct. from trial and error, the max frequency
        # seems to mostly be the peak-to-peak frequency of the summed pulse. Using that for now.
        # This function likely won't be used much, but should still be fixed.
        pulse = Pulse(max(self.frequency, other.frequency), self.end,
                      self.start, self.amp+other.amp, nsigma)
        
        pulse.inphase = self.inphase + other.inphase
        pulse.quadrature = self.quadrature + other.quadrature
        pulse.t = self.t

        pulse.pulse_func_list.extend(self.pulse_func_list)
        pulse.pulse_func_list.extend(other.pulse_func_list)
        return pulse
    
    def _prod_pulse_funcs(self, p1, p2, t):
        re = p1.pulse_function(t).real * p2.pulse_function(t).real
        im = p1.pulse_function(t).imag * p2.pulse_function(t).imag
        return re + 1j * im
    
    def __mul__(self, other):
        """
        Function to multiply waveforms together. 
        
        :param other: Another pulse to be multiplied with self
        :return: Multiplied-together waveforms
        """
        if not isinstance(other, Pulse) :
            raise WaveformException(f'+ may not be used between Pulse and object of type {type(other)}')
        
        if not (
            len(self.inphase) == len(other.inphase) and
            len(self.quadrature) == len(other.quadrature)
        ):
            raise WaveformException('Pulses with different numbers of sample points may not be superimposed')
        
        if not self.t[0] == other.t[0] and self.t[-1]==other.t[-1]:
            raise WaveformException('Multiplied pulses must be defined over the same time span')

        pulse = Pulse(
            frequency=self.frequency + other.frequency,
            end=self.end,
            start=self.start,
            amp=self.amp*other.amp
        )
        pulse.inphase = self.inphase * other.inphase
        pulse.quadrature = self.quadrature * other.quadrature
        pulse.t = self.t

        pulse.pulse_func_list.append(lambda t: self._prod_pulse_funcs(self, other, t))
        return pulse
        
    def pulse_function(self, t: float) -> float:
        '''Evaluates analytic value of pulse at given time'''
        if len(self.pulse_func_list) == 0:
            raise WaveformException('Pulse functions not accessed.')
        res = 0
        for fun in self.pulse_func_list:
            res += fun(t)
        return res
    
    def scalar_multiply(self, c):
        self.amp = self.amp * c
        self.inphase = self.inphase * c
        self.quadrature = self.quadrature * c
    
class EmptyPulse(Pulse):
    """
    An empty pulse which may be used as a buffer between others
    
    :param end: end time of empty pulse
    :param start: start time of empty pulse
    """
    def __init__(self, end: float, start: float=0, samples: int=1000) -> None:
        super().__init__(frequency=0, end=end, start=start, amp=0, samples=samples)
        self.inphase = self.pulse_function(self.t).real
        self.quadrature = self.pulse_function(self.t).imag
        self.type = PulseType.EMPTY
        self.pulse_func_list.append(self.pulse_function)

    def pulse_function(self, t: float) -> float:
        '''Returns an empty pulse with zero amplitude everywhere'''
        return 0 * t
        
    
class GaussianPulse(Pulse):
    """
    Gaussian pulse for qubit control and calibration

    :param frequency: frequency of pulse
    :param end: end time of Gaussian pulse
    :param start: start time of Gaussian pulse
    :param amp: amplitude of pulse
    :param nsigma: standard deviations (on one side of mean) to include in the pulse
    :param phase: phase of the Gaussian pulse
    """
    def __init__(self, frequency: float, end: float, start: float=0,
                 amp: float=1, nsigma: float=3, samples: int=1000, phase: float=0) -> None:
        super().__init__(frequency, end, start, amp, nsigma, samples)
        # TODO: verify we don't want to use scipy implementation of gausspulse
        # temp_t = np.linspace(-self.length/2, self.length/2, samples)
        # bw = self.nsigma / (self.length * self.frequency)
        # inphase, quadrature = gausspulse(temp_t,
        #                                 self.frequency,
        #                                 bw=bw,
        #                                 retquad=True,
        #                                 retenv=False)
        self.phase = phase
        inphase = self.pulse_function(self.t-self.start).real
        quadrature = self.pulse_function(self.t-self.start).imag
        self.inphase, self.quadrature = inphase, quadrature
        self.type = PulseType.GAUSSIAN
        self.pulse_func_list.append(self.pulse_function)

    def pulse_function(self, t: float) -> float:
        '''Returns the Gaussian pulse function with the same implementation as scipy'''
        bw = self.nsigma / (self.length * self.frequency)
        # this value is the default bandwidth reference chosen by scipy
        bwr = -6
        ref = pow(10., bwr / 20.)
        a = -(np.pi * self.frequency * bw) ** 2 / (4. * np.log(ref))

        # handling offset in time for output of gausspulse
        t1 = t - self.length / 2
        exp_1 = np.exp(-a * (t1 ** 2))
        exp_2 = np.exp(1j * 2 * np.pi * self.frequency * t1 + self.phase)
        return self.amp * exp_1 * exp_2
    
    
class ConstantPulse(Pulse):
    """
    Constant pulse for qubit control and calibration

    :param frequency: frequency of pulse
    :param end: end time of constant pulse
    :param start: start time of constant pulse
    :param amp: amplitude of pulse
    :param phase: phase of the constant pulse
    """
    def __init__(self, frequency: float, end: float, start: float=0,
                 amp: float=1, samples: int=1000, phase: float=0) -> None:
        super().__init__(frequency, end, start, amp, samples)
        self.phase = phase
        inphase = self.pulse_function(self.t-self.start).real
        quadrature = self.pulse_function(self.t-self.start).imag
        self.inphase, self.quadrature = inphase, quadrature
        self.type = PulseType.CONSTANT
        self.pulse_func_list.append(self.pulse_function)

    def pulse_function(self, t: float) -> float:
        '''Returns the function for a constant pulse'''
        return self.amp * np.exp(1j * self.frequency * t * (2 * np.pi) + self.phase)

