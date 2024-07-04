import pytest
import os
import json
from dtwin.physics.devices import TLineTransmonDevice
# from dtwin.physics.dynamics import Dynamics

path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../dtwin/conf/tl-transmon.json'))

with open(path, 'r') as f:
    params = json.load(f)

device = TLineTransmonDevice(params['name'], params)

# def test_device_creation():
#     device = TLineTransmonDevice(params['name'], params)
#     assert device.qubit_frequency is not None
#     assert device.resonator_frequency is not None
#     assert device.system is not None
#     assert device.hspace is not None
#     assert device.type == 'JC'