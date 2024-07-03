'''Testing functionality of pulse classes and methods'''
import pytest
from dtwin.instruments.pulses import (Pulse, EmptyPulse, 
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

def test_empty_pulse_attrs():
    p = EmptyPulse(end=4)
    assert has_min_necessary_attributes(p)
    assert p.amp == 0
    assert p.frequency == 0
    assert correct_length(p)

def test_gaussian_pulse_attrs():
    p = GaussianPulse(
        frequency=4,
        end=4
    )
    assert has_min_necessary_attributes(p)
    assert hasattr(p, 'nsigma')
    assert hasattr(p, 'phase')
    assert correct_length(p)

def test_constant_pulse_attrs():
    p = ConstantPulse(
        frequency=4,
        end=5
    )
    assert has_min_necessary_attributes(p)
    assert correct_length(p)
    assert hasattr(p, 'phase')