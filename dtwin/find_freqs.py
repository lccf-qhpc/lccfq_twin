"""
find_freqs.py: routine to find resonant frequencies in dispersive readout
Function assumes an active parameter manager. A wide sweep is performed over bounds
passed to the function. The data is processed and interpolating spline of unwrapped
phase is computed. The second derivative of the spline shows the largest deviations.
The largest n (n number of resonators) deviations from the mean in the spline which
are also greater than some standard dev. cutoff are taken as candidate frequencies.
Narrower sweeps are then performed over ~20MHz around the candidate frequencies and
spline is recalculated for these measurements. The resulting largest variations in
spline are taken to be the resonant frequency for each zoomed in sweep.
"""


import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.interpolate import CubicSpline
from labcore.measurement import *
from qm.qua import *
from my_experiment_setup_opx import *
from my_experiment_setup_vna import *
from labcore.data.datadict_storage import datadict_from_hdf5
from qcui_measurement.opx.single_transmon import *


def find_peaks(data, prominence: float=0, width=0) -> tuple:
    peaks, properties = scipy.signal.find_peaks(data, prominence=prominence, width=width)
    return peaks, properties


def data_names(instr_is_opx: bool):
    if instr_is_opx: return 'ssb_frequency', 'signal'
    else: return 'frequency', 'trace'


def read_data(fp: str, instr_is_opx: bool) -> tuple:
    """Function that reads data from a filepath and unpacks
    frequency, magnitude, phase to be a one-dimensional arrays
    
    :param fp: the filepath where data is stored
    param instr_is_opx: boolean indicating whether data is from vna or opx
    
    :return: tuple of frequency, magnitude, unwrapped phase
    """
    print('for filepath: ', fp)
    frequency_name, response_name = data_names(instr_is_opx)
    
    data = datadict_from_hdf5(fp)
    frequency = data.data_vals(frequency_name)
    response = data.data_vals(response_name)
    
    if instr_is_opx:
        freqs=np.zeros((len(freq), 350))
        for i, f in enumerate(freq):
            freqs[i] = np.array(f).mean(axis=0)
            freqs[i] += lo_freqs[i]
        frequency = freqs.flatten()

        mag = np.array([[[np.abs(i) for i in rep] for rep in s] for s in signal])
        magnitude = np.zeros((len(signal), 350))
        for i, m in enumerate(mag):
            magnitude[i] = m.mean(axis=0)
        magnitude = magnitude.flatten()

        ph = np.array([[[np.arctan( np.imag(x)/np.real(x) ) for x in rep] for rep in s] for s in signal])
        phase = np.zeros((len(signal), 350))
        for i, p in enumerate(ph):
            phase[i] = p.mean(axis=0)
        phase = phase.flatten()

        for p in phase:
            for i in range(len(p)-1):
                if (p[i+1]-p[i])<0.1:
                    p[i+1:]+=np.pi
        
    else:
        print('got VNA trace')
        magnitude = [np.abs(x) for x in response]
        magnitude=np.array([x-np.mean(magnitude) for x in magnitude])
        
        phase=np.array([np.arctan( np.imag(x)/np.real(x) ) for x in response])
        for i in range(len(phase)-1):
            if phase[i+1]-phase[i]<0.1:
                phase[i+1:]+=2*np.pi

    return frequency, magnitude, phase



def recalibrate() :
	setup_qubit_measurement_defaults(repetition_delay=10_000)


def find_freqs(lower_freq: int, upper_freq: int, num_resonators: int, instr_is_opx: bool, msmt_name: str) -> list:
    """Function to find resonator frequencies. Wide sweep measurement is automatically queued, then based
    on largest fluctuations in unwrapped phase, performs narrower measurements around candidate frequencies.
    
    :param lower_freq: lower bound of wide sweep where resonators expected to be found
    :param upper_freq: upper bound of wide sweep
    :param num_resonators: number of resonators to identify
    :param instr_is_opx: boolean indicating whether data comes from vna or opx
    :param msmt_name: name of experiment for data filename
    
    :return: list of frequencies where resonators were identified"""

    freqs_list=[]
    stdev_cutoff=2.5
    qubit = params.active.qubit()

    if instr_is_opx: # TODO: use sweeps to make the broad sweep span over several smaller ones of range ~350 MHz
        # setup_qubit_measurement_defaults()
        buffer = 50e6
        lo_freqs = list(range(int(lower_freq-buffer), int(upper_freq), int(350e6)))
        step = 1e6

        lo_sweep = sweep_parameter(params.readout.LO, lo_freqs, recalibrate)
        if_sweep =  pulsed_resonator_spec(50e6, 400e6, step, num_reps=200)
        sweep = lo_sweep @ if_sweep
        data_loc, _ = run_measurement(sweep=sweep, name=msmt_name)
    else:
        vna.center_freq = (upper_freq+lower_freq)/2
        vna.span = (upper_freq-lower_freq)/2
        vna_measurement_defaults(fc=(upper_freq+lower_freq)/2, fs=(upper_freq-lower_freq)/2, pwr=0, avg=20, pts=1001, bw=1000)
        sweep = once(vna_measurements.current_vna_trace)
        data_loc, _ = run_measurement(sweep=sweep, name=msmt_name)

    freqs, magnitude, phase = read_data(data_loc.joinpath("data.ddh5"), instr_is_opx) 
    wide_freqs = freqs.copy()
    wide_magnitude = magnitude.copy()
    spline = CubicSpline(freqs, phase)
    spline = spline(freqs, 2)

    peaks, properties = find_peaks(spline)
    devs_from_mean = [(s-np.mean(spline))/np.std(spline) for s in spline]

    duplicates = True # handling if there are multiple data points that are all on the same peak
    while duplicates: 
        duplicates_resolved = True
        argp = np.sort(np.argpartition(spline, -num_resonators)[-num_resonators:])
        
        for i in range(len(argp)-1):
            for j in range(i+1, len(argp)):
                if np.abs(freqs[argp[i]]-freqs[argp[j]]) < 20e6:
                    duplicates_resolved = False

                    if spline[argp[i]] >= spline[argp[j]]: spline[argp[j]]=0; print('deleted extra ind at', argp[j])
                    else: spline[argp[i]] = 0; print('deleted extra ind at', argp[i])
                    break
                    
        if duplicates_resolved: duplicates = False
    
    candidate_inds = [p for p, d in zip(argp, devs_from_mean) if d>=stdev_cutoff]
    print('CANDIDATE INDS: ', candidate_inds)
    print('CANDIDATE FREQUENCIES: ', freqs[candidate_inds])

    if len(candidate_inds)==0: # handling if there are no candidate peaks found
        print('No resonator frequencies found')
        f, (ax1, ax2) = plt.subplots(2, 1, sharey=False, figsize=(12, 6))
        ax1.plot(freqs, magnitude)
        ax1.set_ylabel('Magnitude of signal')
        ax2.plot(freqs, phase)
        ax2.set_xlabel('Frequency')
        ax2.set_ylabel('Phase of signal (rad)')
        # plt.show()
        return candidate_inds

    for f in freqs[candidate_inds]:
        print('GOING INTO LOOP AROUND FREQUENCY ', f)
        span=20e6
        lower_freq = f-span
        upper_freq = f+span
        step=1e6
        
        if instr_is_opx:
            params.readout.LO(lower_freq-50e6)
            setup_qubit_measurement_defaults(repetition_delay=10_000)

            sweep = pulsed_resonator_spec(50e6, 50e6+span, step, num_reps=200)
            data_loc, _ = run_measurement(sweep=sweep, name=msmt_name)
        else:
            vna.center_freq = (upper_freq+lower_freq)/2
            vna.span = (upper_freq-lower_freq)/2
            vna_measurement_defaults(fc=(upper_freq+lower_freq)/2, fs=(upper_freq-lower_freq)/2, pwr=0, avg=20, pts=1001, bw=1000)
            sweep = once(vna_measurements.current_vna_trace)
            data_loc, _ = run_measurement(sweep=sweep, name=msmt_name)    
        
        freqs, magnitude, phase = read_data(data_loc.joinpath("data.ddh5"), instr_is_opx)
        
        ud = [-m for m in magnitude] # inverting magnitude to find valleys, then extracting properties
        peaks, properties = find_peaks(ud)
        prominences = properties['prominences']
        widths = properties['widths']
        left_bases = properties['left_bases']
        max_ind = np.argmax(prominences)

        freqs_list.append(freqs[peaks[max_ind]]) # finding the frequencies and widths corresponding to resonator
        
        # plt.plot(freqs, magnitude)
        # plt.axvline(freqs[peaks[max_ind]], color='red')
        # plt.show()
    
    # plt.figure(figsize=(10, 6))
    # plt.plot(wide_freqs, wide_magnitude, color='blue')
    # plt.xlabel('Frequency (Hz)')
    # plt.ylabel('Magnitude response')
    # for f in freqs_list:
    #     plt.axvline(f, color='red')
    # plt.show()

    return np.unique(freqs_list)


if __name__ == "__main__":
    
    # qubit = dummy.param1
    # options=Options()
    # options.instrument_clients = {'instruments': instruments}
    # options.parameters=params
    # qcuiuc_measurement.setup_measurements.options=options

    f = find_freqs(lower_freq=3.2e9, upper_freq=3.7e9, num_steps=200, num_resonators=3, msmt_name='test', instr_is_opx=True)
    # r=read_data('../../data/wide1.ddh5', True)
    print('identified frequencies: ')

    