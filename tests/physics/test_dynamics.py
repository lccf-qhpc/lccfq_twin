import pytest
import os
import json
from dtwin.instruments.pulses import Pulse, GaussianPulse
from dtwin.instruments.signals import SignalProcessor
from dtwin.physics.devices import TLineTransmonDevice
from dtwin.physics.dynamics import Dynamics

path = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                    '../../dtwin/conf/tl-transmon.json'))
with open(path, 'r') as f:
    params = json.load(f)

device = TLineTransmonDevice(params['name'], params)
dynamics = Dynamics()
dynamics.set_device(device)
dynamics.set_from_params(params)
maxtime = 1e-8



def has_proper_attrs(dynamics):
    pass


def test_creation_given_device():
    dynamics = Dynamics()
    dynamics.set_device(device)


def test_creation_given_params():
    dynamics = Dynamics()
    dynamics.set_device(device)
    dynamics.set_from_params(params)
