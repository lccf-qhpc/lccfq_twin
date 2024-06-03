"""
find_freqs.py: routine to find resonant frequencies in dispersive readout

Function assumes an active parameter manager. A wide sweep is performed over
bounds passed to the function. In the `read_data` function, the data is
preprocessed and the phase data is unwrapped. Depending on the quality factor
of the resonator, either a wavelet transform or spline of the phase response
is computed. Splines are generally used for higher Q resonators, wavelet
transforms for lower Q. In the case of splines, the second derivative of the
spline is taken to find the largest fluctuations in the phase response.
When wavelet transforms are used, the width of the wavelet being convolved is
chosen to best capture the general shape of the phase response.

To prevent multiple datapoints on the same peak being considered as separate
resonators, the function will only consider the largest peak within a certain
frequency range, set with the `single_peak_span` parameter (default 20 MHz).

The function will look for n resonators, given by the `num_resonators`
parameter. The largest n peaks in the phase response with standard deviation
above the `stdev_cutoff` parameter (default is 0 MHz) are considered candidate
frequencies. If an abbreviated run is desired, the `abbrev_run` parameter can
be set to True. In this case, the function will return only the candidate
frequencies found in the wide sweep. If a more thorough search is desired, the
function will perform narrower sweeps of width `NARROW_SWEEP_SPAN` (default 20
MHz) around each of the candidate frequencies found in the wide sweep. The
function will return the unique frequencies found in the narrower sweeps.

If the data is from the OPX, the function will prevent the user from passing
in a frequency range over 400 MHz to avoid mixer recalibration. If the data is
from the VNA, the function will prevent the user from passing in a frequency
range over 500 MHz for better performance. These limits can be overridden by
setting the `range_override` parameter to True. If the `plot` parameter is
set to True, the function will plot the post-processed data.

Assumptions:
 *There will be an instance of the parameter manager called params,
 instantiated in my_experiment_setup
 *Parameter manager assumed to have, at minimum, parameters
 `params.qubit.readout.LO` (GHz), `params.qubit.readout.IF` (MHz),
 and `params.active_qubit`
 *If data is from OPX, names of fields assumed to be ssb_frequency and signal
 *If data is from VNA, names of fields assumed to be frequency and trace. Both
 of these conventions are set in the `data_names` function.
 *There is a reference to a VNA, which should be active in the instrument
 server if measurements are from VNA
 *Assumes that the mixers are calibrated if measurements are from OPX
"""

import logging
from typing import Tuple, List, Dict, Union
import numpy as np
import matplotlib.pyplot as plt
from pywt import cwt
from scipy.signal import find_peaks
from scipy.interpolate import CubicSpline
from labcore.measurement.sweep import sweep_parameter, once
from labcore.data.datadict_storage import datadict_from_hdf5
from labcore.setup_measurements import run_measurement, param_from_name, options
from labcore.instruments.opx.mixer import MixerConfig, calibrate_mixer
from qcui_measurement.opx.single_transmon import pulsed_resonator_spec
from qcui_measurement.vna import vna, current_vna_trace

logger = logging.getLogger(__name__)
params = options.parameters

# buffer to prevent measuring over zero in IF
BUFFER = 50e6
# maximum IF range of the OPX
IF_RANGE = 400e6
# step size for OPX measurements
STEP = 1e6
# width of narrow sweeps around candidate frequencies
NARROW_SWEEP_SPAN = 20e6

def get_peaks(data: np.ndarray, prominence: float=0, width: float=0) -> Tuple[List[int], Dict[str, float]]:
    """Finds peaks of given array according to scipy find_peaks method
    
    :param data: array of data to find peaks of
    :param prominence: minimum prominence of peaks. default set to zero
    :param width: minimum width of peaks. default set to zero
    :return: array of peak indices identified by find_peaks"""
    peaks, properties = find_peaks(data, prominence=prominence, width=width)
    return peaks, properties


def data_names(instr_is_opx: bool) -> Tuple[str, str]:
    """Returns names that data for frequency and response are saved under for OPX and VNA
    :param instr_is_opx: Boolean indicating whether the data is from OPX or VNA
    :return: tuple of the appropriate data names for the measurement"""
    if instr_is_opx: return 'ssb_frequency', 'signal'
    else: return 'frequency', 'trace'


def read_data(fp: str, instr_is_opx: bool, lo_freqs: list=None) -> Tuple[np.ndarray]:
    """Function that reads data from a filepath and unpacks
    frequency, magnitude, phase to be a one-dimensional arrays
    
    :param fp: the filepath where data is stored
    :param instr_is_opx: boolean indicating whether data is from vna or opx
    :return: tuple of frequency, magnitude, unwrapped phase"""
    logger.debug('Reading data for filepath: ', str(fp))
    frequency_name, response_name = data_names(instr_is_opx)
    
    data = datadict_from_hdf5(fp)
    frequency = data.data_vals(frequency_name)
    response = data.data_vals(response_name)
    
    if instr_is_opx:
        freqs=np.zeros((len(response), int((IF_RANGE - BUFFER) / STEP)))
        for i, f in enumerate(frequency):
            freqs[i] = np.array(f).mean(axis=0)
            freqs[i] += lo_freqs[i]
        frequency = freqs.flatten()

        mag = np.abs(response)
        magnitude = np.zeros((len(response), int((IF_RANGE - BUFFER) / STEP)))
        for i, m in enumerate(mag):
            magnitude[i] = m.mean(axis=0)
        magnitude = magnitude.flatten()

        ph = np.arctan2(np.imag(response), np.real(response))
        phase = np.zeros((len(response), int((IF_RANGE - BUFFER) / STEP)))
        for i, p in enumerate(ph):
            phase[i] = p.mean(axis=0)
        phase = phase.flatten()

        for i in range(len(phase) - 1):
            if np.abs(phase[i+1] - phase[i]) > np.pi:
                phase[i+1:] += 2 * np.pi
        
    else:
        logger.info('got VNA trace')
        magnitude = [np.abs(x) for x in response]
        magnitude=np.array([x - np.mean(magnitude) for x in magnitude])
        
        phase=np.array([np.arctan2( np.imag(x), np.real(x) ) for x in response])
        for i in range(len(phase) - 1):
            if np.abs(phase[i+1] - phase[i]) > np.pi:
                phase[i+1:] += 2 * np.pi

    return frequency, magnitude, phase


def find_freqs(
        lower_freq: int,
        upper_freq: int, 
        num_resonators: int, 
        instr_is_opx: bool, 
        msmt_name: str,
        quality_factor: int,
        nreps: int=200, 
        stdev_cutoff: float=0,
        plot: bool=False,
        pwr: int=0,
        avg_num: int=20,
        num_points: int=1001,
        bandwidth: int=1000,
        range_override: bool=False,
        abbrev_run: bool=True,
        single_peak_span: int=20e6
        ) -> List[int]:
    """Function to find resonator frequencies. Wide sweep measurement is automatically queued, then based
    on largest fluctuations in unwrapped phase, identifies and returns candidate frequencies. If abbrev_run
    is set to False, the function will perform narrower measurements around candidate frequencies for more
    fine-tuned resonator search. OPX measurements are limited to 400 MHz range to avoid mixer recalibration
    issues. VNA measurements are limited to 0.5 GHz range for better performance. This can be overridden by
    setting range_override to True.
    
    :param lower_freq: lower bound of wide sweep where resonators expected to be found
    :param upper_freq: upper bound of wide sweep
    :param num_resonators: number of resonators to identify
    :param instr_is_opx: boolean is True when data comes from OPX, False when data from VNA
    :param msmt_name: name of experiment for data filename
    :param quality_factor: approximate quality factor of resonators (order of magnitude is fine)
    :param nreps: number of repetitions for OPX measurements
    :param stdev_cutoff: standard deviation cutoff for phase data if spline is used
    :param plot: boolean indicating whether to plot the data
    :param pwr: power sent into the fridge
    :param avg_num: number of repetitions to be averaged for VNA measurements
    :param num_points: number of points per repetition for VNA measurements
    :param bandwidth: bandwidth of VNA measurements
    :param range_override: boolean indicating whether to override the frequency range limits for VNA or OPX
    :param abbrev_run: boolean indicating whether to perform an abbreviated run by skipping narrower sweeps
    :param single_peak_span: span within which multiple peaks are ignored and only largest peak is considered
    :return: list of frequencies where resonators were identified"""

    freqs_list = []

    if lower_freq >= upper_freq:
        raise Exception('Lower frequency bound must be less than upper frequency bound')

    if instr_is_opx:
        num_points = int((upper_freq - lower_freq) / STEP)

    center_freq = (upper_freq - lower_freq) / 2
    freq_span = upper_freq - lower_freq
    response_width = center_freq / quality_factor

    if instr_is_opx:
        # Prevent user from passing in frequency range over 400 MHz to avoid mixer recalibration issues.
        # Functionality for larger frequency ranges will remain in the code.
        if upper_freq-lower_freq > 400e6 and not range_override:
            logger.debug('Frequency range too large for single sweep')
            raise Exception('Frequency range too large for single sweep. To avoid recalibrating mixers, '
                            'use range within 400 MHz or set range_override to True.')
    
        # TODO: is there a power setting for the OPX?
        qubit = params.active.qubit()
        lo_freqs = list(range(int(lower_freq-BUFFER), int(upper_freq), int(IF_RANGE-BUFFER)))
        lo_sweep = sweep_parameter(param_from_name(f'params.{qubit}.readout.LO'), lo_freqs)
        if_sweep =  pulsed_resonator_spec(start=BUFFER, stop=IF_RANGE, step=STEP, n_reps=nreps, batchsize=nreps)

        sweep = lo_sweep @ if_sweep
        data_loc, _ = run_measurement(sweep=sweep, name=msmt_name)

        freqs, magnitude, phase = read_data(data_loc.joinpath("data.ddh5"), instr_is_opx, lo_freqs)
        wide_freqs = freqs
        wide_magnitude = magnitude
        wide_phase = phase
    else:
        if upper_freq-lower_freq > 0.5e9 and not range_override:
            logger.debug('Frequency range too large for single sweep')
            raise Exception('Frequency range too large for sweep. Please use a range within 500 MHz '
                            ' or set range_override = True for best results.')
        original_pwr = vna.power()
        lo_freqs = None
        vna.fcenter((upper_freq+lower_freq)/2)
        vna.fspan(upper_freq-lower_freq)
        vna.power(pwr)
        vna.avg_num(avg_num)
        vna.num_points(num_points)
        vna.ifbw(bandwidth)

        sweep = once(current_vna_trace)
        data_loc, _ = run_measurement(sweep=sweep, name=msmt_name)

        freqs, magnitude, phase = read_data(data_loc.joinpath("data.ddh5"), instr_is_opx)

    # TODO: verify that 1/4 of span is a good ratio for width of phase response
    if response_width < freq_span / 4:
        logger.info('Using splines')
        using_spline = True
        spline = CubicSpline(freqs, phase)
        spline = spline(freqs, 2)
        proc_data = np.abs(spline-np.mean(spline))
    else:
        logger.info('Using wavelet transform')
        using_spline = False
        response_width_pts = int(response_width / freq_span * num_points)
        # TODO: ensure 1/5 of response width is a good ratio for wavelet width
        proc_data, _ = cwt(phase - np.mean(phase), scales=[int(response_width_pts / 5)], wavelet='mexh')
        proc_data = proc_data[0]
        
    peaks, properties = get_peaks(proc_data)
    devs_from_mean = [(s - np.mean(proc_data)) / np.std(proc_data) for s in proc_data]
    
    duplicates = True  # handling if there are multiple data points that are all on the same peak
    while duplicates: 
        duplicates_resolved = True
        argp = np.sort(np.argpartition(proc_data, -num_resonators)[-num_resonators:])
        candidate_devs_from_mean = {i: d for i, d in enumerate(devs_from_mean) if i in argp}
        
        for i in range(len(argp) - 1):
            for j in range(i + 1, len(argp)):
                if np.abs(freqs[argp[i]] - freqs[argp[j]]) < single_peak_span:
                    duplicates_resolved = False

                    if proc_data[argp[i]] >= proc_data[argp[j]]:
                        proc_data[argp[j]] = 0
                        candidate_devs_from_mean[argp[j]] = 0
                        logger.debug('deleted extra ind at %s', str(argp[j]))
                    else:
                        proc_data[argp[i]] = 0
                        candidate_devs_from_mean[argp[i]] = 0
                        logger.debug('deleted extra ind at %s', str(argp[i]))
                    break
                    
        if duplicates_resolved: duplicates = False

    candidate_inds = [p for p, d in zip(argp, candidate_devs_from_mean.values()) if d >= stdev_cutoff]

    logger.debug('Candidate indices: %s', str(candidate_inds))
    logger.debug('Candidate frequencies found: %s', str(freqs[candidate_inds]))

    if len(candidate_inds) == 0:  # handling if there are no candidate peaks found
        logger.info('No resonator frequencies found')
        if not instr_is_opx:
            vna.power(-10)
        return candidate_inds
    
    if plot:
        fig, ax = plt.subplots(2, 1, figsize=(10, 6))
        ax[0].plot(freqs, proc_data, color='blue')
        ax[1].plot(freqs, phase, color='blue')
        ax[1].set_xlabel('Frequency (Hz)')
        ax[1].set_ylabel('Unwrapped phase')

        if using_spline:
            ax[0].set_ylabel('Second derivative of spline')
        else:
            ax[0].set_ylabel('Wavelet transform')
        plt.show()

    if abbrev_run:
        freqs_list = [freqs[c] for c in candidate_inds]
        if not instr_is_opx:
            vna.power(original_pwr)
        return freqs_list

    for f in freqs[candidate_inds]:
        logger.debug('Going into loop around frequency: %s', str(f))
        lower_freq = f - NARROW_SWEEP_SPAN
        upper_freq = f + NARROW_SWEEP_SPAN
        
        if instr_is_opx:
            param_from_name(f'params.{qubit}.readout.LO')(lower_freq - BUFFER)
            # TODO: update the below method to work more reliably
            # calibrate_mixer(MixerConfig) 

            sweep = pulsed_resonator_spec(start=BUFFER, stop=BUFFER+NARROW_SWEEP_SPAN, step=STEP, num_reps=nreps, batchsize=nreps)
            data_loc, _ = run_measurement(sweep=sweep, name=msmt_name)
        else:
            vna.fcenter((upper_freq+lower_freq)/2)
            vna.fspan(NARROW_SWEEP_SPAN)
            vna.power(pwr)
            vna.avg_num(avg_num)
            vna.num_points(num_points)
            vna.ifbw(bandwidth)

            sweep = once(current_vna_trace)
            data_loc, _ = run_measurement(sweep=sweep, name=msmt_name)  
            vna.power(original_pwr)  
        
        freqs, magnitude, phase = read_data(data_loc.joinpath("data.ddh5"), instr_is_opx)
        
        ud = [-m for m in magnitude]  # inverting magnitude to find valleys, then extracting properties
        peaks, properties = get_peaks(ud)
        prominences = properties['prominences']
        max_ind = np.argmax(prominences)

        freqs_list.append(freqs[peaks[max_ind]])  # finding the frequencies and widths corresponding to resonator

    if plot:
        plt.figure(figsize=(10, 6))
        plt.plot(wide_freqs, wide_magnitude, color='blue')
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('Magnitude response')
        for f in freqs_list:
            plt.axvline(f, color='red')
        plt.show()

    return np.unique(freqs_list)


if __name__ == "__main__":
    f = find_freqs(lower_freq=3.2e9, upper_freq=3.7e9, num_steps=200, num_resonators=3, msmt_name='test', instr_is_opx=True)
    logger.info('identified frequencies: ')
