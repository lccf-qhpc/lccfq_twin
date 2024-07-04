'''Testing implemented signal processors'''
import pytest
import numpy as np
from dtwin.instruments.pulses import (Pulse, EmptyPulse, PulseType,
                                      GaussianPulse, ConstantPulse)
from dtwin.instruments.signals import (ProcessorType, SignalProcessor, Amplifier,
                                       Attenuator, dBm_to_watts, watts_to_dBm, IMPEDANCE)
from scipy.constants import k


def test_dBm_to_watts():
    '''Test dBm to watts conversion'''
    assert np.isclose(dBm_to_watts(0), 1e-3)
    assert np.isclose(dBm_to_watts(30), 1)
    assert np.isclose(dBm_to_watts(60), 1e3)


def test_watts_to_dBm():
    '''Test watts to dBm conversion'''
    assert np.isclose(watts_to_dBm(1e-3), 0)
    assert np.isclose(watts_to_dBm(1), 30)
    assert np.isclose(watts_to_dBm(1e3), 60)


def has_min_necessary_attrs(a):
    if a.type == ProcessorType.AMPLIFIER:
        if hasattr(a, 'gain') and hasattr(a, 'noise_temp') and hasattr(a, 'bandwidth'):
            return True
    elif a.type == ProcessorType.ATTENUATOR:
        if hasattr(a, 'attenuation'):
            return True
    elif a.type != ProcessorType.MULTIPLIER:
        return False


def test_amplifier():
    '''Test Amplifier class'''
    gain = 30
    amp = Amplifier(gain=gain, noise_temp=4, bandwidth=1e9)
    assert has_min_necessary_attrs(amp)

    amp_i = 0.1
    pulse = GaussianPulse(frequency=1e9, end=1e-8, amp=amp_i)
    amp.apply(pulse)
    amp_f = np.sqrt(dBm_to_watts((watts_to_dBm(amp_i**2 / IMPEDANCE) + gain)) * IMPEDANCE)
    assert np.isclose(pulse.amp, amp_f)


def test_attenuator():
    '''Test Attenuator class'''
    att = 10
    atten = Attenuator(attenuation=att)
    assert has_min_necessary_attrs(atten)

    att_i = 0.1
    pulse = GaussianPulse(frequency=1e9, end=1e-8, amp=att_i)
    atten.apply(pulse)
    att_f = np.sqrt(dBm_to_watts((watts_to_dBm(att_i**2 / IMPEDANCE) - att)) * IMPEDANCE)
    assert np.isclose(pulse.amp, att_f)

