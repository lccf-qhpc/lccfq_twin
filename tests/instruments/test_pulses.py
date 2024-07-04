'''Testing functionality of pulse classes and methods'''
import pytest
import numpy as np
from dtwin.instruments.pulses import (Pulse, EmptyPulse, PulseType,
                                      GaussianPulse, ConstantPulse)
import matplotlib.pyplot as plt

def has_min_necessary_attributes(p):
    if (hasattr(p, 'frequency') and hasattr(p, 'end')
        and hasattr(p, 'amp') and hasattr(p, 'start')):
        return True
    else:
        return False
    

def correct_length(p):
    if p.end-p.start == p.length:
        return True
    else:
        return False


def test_empty_pulse_attrs(p=None):
    if not p:
        p = EmptyPulse(end=4)
    assert has_min_necessary_attributes(p)
    assert p.amp == 0
    assert p.frequency == 0
    assert correct_length(p)
    assert p.type == PulseType.EMPTY


def test_gaussian_pulse_attrs(p=None):
    if not p:
        p = GaussianPulse(
            frequency=4,
            end=4
        )
    assert has_min_necessary_attributes(p)
    assert hasattr(p, 'nsigma')
    assert hasattr(p, 'phase')
    assert correct_length(p)
    assert p.type == PulseType.GAUSSIAN


def test_constant_pulse_attrs(p=None):
    if not p:
        p = ConstantPulse(
            frequency=4,
            end=5
        )
    assert has_min_necessary_attributes(p)
    assert correct_length(p)
    assert hasattr(p, 'phase')
    assert p.type == PulseType.CONSTANT


def test_dict_creation():
    empty_params = {'end': 4}
    gaussian_params = {
        'frequency': 4,
        'end': 4
    }
    constant_params = {
        'frequency': 4,
        'end': 4,
        'start': 0,
        'amp': 2,
        'phase': np.pi
    }
    empty = Pulse.create('empty', empty_params)
    test_empty_pulse_attrs(empty)

    gaussian = Pulse.create('gaussian', gaussian_params)
    test_gaussian_pulse_attrs(gaussian)
    
    constant = Pulse.create('constant', constant_params)
    test_constant_pulse_attrs(constant)


def test_manual_creation():
    test_empty_pulse_attrs()
    test_gaussian_pulse_attrs()
    test_constant_pulse_attrs()


def test_combining_pulses():
    p1 = ConstantPulse(frequency=3, end=5, amp=2)
    p2 = GaussianPulse(frequency=1, end=5, amp=1)
    times = np.linspace(0, 1, 100)

    p3 = p1 + p2
    assert all(p3.pulse_function(times) == (p1.pulse_function(times)
                                        + p2.pulse_function(times)))
    p4 = p1 * p2
    re_diff = p4.pulse_function(times).real - p1.pulse_function(times).real * p2.pulse_function(times).real
    im_diff = p4.pulse_function(times).imag - p1.pulse_function(times).imag * p2.pulse_function(times).imag
    assert all(np.abs(re_diff) <= 1e-3) and all(np.abs(im_diff) <= 1e-3)
    