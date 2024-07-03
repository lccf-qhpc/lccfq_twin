'''Testing functionality of pulse classes and methods'''
import pytest
import numpy as np
from dtwin.instruments.pulses import (Pulse, EmptyPulse, PulseType,
                                      GaussianPulse, ConstantPulse)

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


