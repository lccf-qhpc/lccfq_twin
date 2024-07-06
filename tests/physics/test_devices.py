import pytest
import os
import json
from dtwin.physics.devices import TLineTransmonDevice, DeviceType
from qutip import destroy, qeye, tensor
import numpy as np
# from dtwin.physics.dynamics import Dynamics

path = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                    '../../dtwin/conf/tl-transmon.json'))

with open(path, 'r') as f:
    params = json.load(f)

device = TLineTransmonDevice(params['name'], params)

def test_device_creation():
    assert device.qubit_frequency is not None
    assert device.resonator_frequency is not None
    assert device.system is not None
    assert device.hspace is not None
    assert device.type == DeviceType.JC


def test_device_ops():
    ops = device.get_ops()
    resonator_op = ops['resonator']
    transmon_op = ops['transmon']
    assert (resonator_op == destroy(params['device']['resonator']['ndim_r']).full()).all()

    ncut = params['device']['transmon']['ncut']
    t_number = np.diag( np.arange(-ncut, ncut + 1, 1) )
    assert (transmon_op == t_number).all()

