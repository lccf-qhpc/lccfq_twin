import pytest
import os
import json
from dtwin.instruments.pulses import Pulse, GaussianPulse
from dtwin.instruments.signals import SignalProcessor, Multiplier
from dtwin.physics.devices import TLineTransmonDevice
from dtwin.physics.dynamics import Dynamics

path = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                    '../../dtwin/conf/tl-transmon.json'))
with open(path, 'r') as f:
    params = json.load(f)

device = TLineTransmonDevice(params['name'], params)


def test_creation_given_device():
    dynamics = Dynamics()
    dynamics.set_device(device)


def test_creation_given_params():
    dynamics = Dynamics()
    dynamics.set_device(device)
    dynamics.set_from_params(params)


def test_add_drive():
    dynamics = Dynamics()
    dynamics.set_device(device)

    pulse_types = params['signals']['pulses'].keys()
    pulse_params = params['signals']['pulses'].values()
    pulses = []

    for type, param in zip(pulse_types, pulse_params):
        pulses.append(Pulse.create(type, param))

    pulse = Multiplier().modulate_signals(pulses)
    dynamics.add_drive(pulse)
