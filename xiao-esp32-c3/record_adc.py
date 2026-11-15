#!/usr/bin/env python3
"""Record ADC CSV and plot its spectrum, or use --plot-only existing.csv."""
import argparse
import csv
from pathlib import Path
import time

import serial


def plot_fft(path, show=True):
    import numpy as np
    import matplotlib.pyplot as plt

    with path.open(newline='') as source:
        data = list(csv.DictReader(source))
    if len(data) < 8:
        raise ValueError('Need at least 8 samples to plot an FFT.')
    indices = np.array([int(row['sample_index']) for row in data])
    times = np.array([int(row['timestamp_us']) for row in data], dtype=float) / 1e6
    values = np.array([float(row['adc_raw']) for row in data])
    if np.any(np.diff(times) <= 0) or np.any(np.diff(indices) <= 0):
        raise ValueError('Sample indices and timestamps must increase throughout the CSV.')

    # Avoid treating missing samples or long pauses as uniformly sampled data.
    interval = np.median(np.diff(times) / np.diff(indices))
    breaks = np.flatnonzero((np.diff(indices) != 1) | (np.diff(times) > 1.5 * interval)) + 1
    sections = np.split(np.arange(len(values)), breaks)
    section = max(sections, key=len)
    if len(section) < 8:
        raise ValueError('No continuous section with at least 8 samples.')
    if len(section) != len(values):
        print(f'FFT uses longest uninterrupted section: {len(section)}/{len(values)} samples.')
    t, y = times[section], values[section]
    t = t - t[0]
    # Interpolate minor timing jitter onto an evenly spaced time grid.
    uniform_t = np.linspace(0, t[-1], len(t))
    fs = (len(t) - 1) / t[-1]
    signal = np.interp(uniform_t, t, y)
    signal -= signal.mean()  # Remove ADC DC offset so AC peaks are visible.
    window = np.hanning(len(signal))
    amplitude = 2 * np.abs(np.fft.rfft(signal * window)) / window.sum()
    amplitude[0] /= 2
    if len(signal) % 2 == 0:
        amplitude[-1] /= 2
    frequencies = np.fft.rfftfreq(len(signal), 1 / fs)
    candidates = np.flatnonzero((amplitude[1:-1] > amplitude[:-2]) &
                               (amplitude[1:-1] >= amplitude[2:])) + 1
    peaks = sorted(candidates, key=lambda i: amplitude[i], reverse=True)[:5]

    fig, (wave, spectrum) = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True)
    wave.plot(times - times[0], values, linewidth=0.7)
    wave.set(title='Recorded ADC signal', xlabel='Time (s)', ylabel='ADC counts')
    spectrum.plot(frequencies, amplitude, linewidth=1)
    spectrum.set(title=f'FFT — mean removed, Hann window, sample rate {fs:.2f} Hz',
                 xlabel='Frequency (Hz)', ylabel='Amplitude (ADC counts)', xlim=(0, fs / 2))
    for i in peaks:
        spectrum.plot(frequencies[i], amplitude[i], 'ro', markersize=4)
        spectrum.annotate(f'{frequencies[i]:.2f} Hz', (frequencies[i], amplitude[i]),
                          xytext=(4, 8), textcoords='offset points', fontsize=8)
    for axis in (wave, spectrum):
        axis.grid(True, alpha=0.3)
    image = path.with_name(path.stem + '_fft.png')
    fig.savefig(image, dpi=160)
    print(f'Saved {image}; FFT resolution {fs / len(signal):.3f} Hz; Nyquist {fs / 2:.2f} Hz.')
    for i in peaks:
        print(f'Peak: {frequencies[i]:.3f} Hz, amplitude {amplitude[i]:.2f} ADC counts')
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('port', nargs='?', help='USB serial port, e.g. /dev/cu.usbmodem1101')
    parser.add_argument('output', nargs='?', type=Path, help='New CSV file to create')
    parser.add_argument('--plot-only', type=Path, help='Plot an existing CSV without recording')
    parser.add_argument('--no-show', action='store_true', help='Save PNG without opening a plot window')
    parser.add_argument('--seconds', type=float, help='Recording duration; otherwise Ctrl+C stops')
    args = parser.parse_args()
    if args.plot_only:
        if args.port or args.output:
            parser.error('--plot-only does not take a serial port or output argument')
        try:
            plot_fft(args.plot_only, show=not args.no_show)
        except (OSError, ValueError, ImportError) as exc:
            parser.exit(1, f'Error: {exc}\n')
        return
    if not args.port or not args.output:
        parser.error('Provide a serial port and output CSV, or use --plot-only CSV')
    if args.seconds is not None and args.seconds <= 0:
        parser.error('--seconds must be positive')
    rows = 0
    gaps = 0
    previous_index = None
    previous_timestamp = None
    try:
        with serial.Serial(args.port, 115200, timeout=1) as port:
            # Discard old/partial input. Subsequent rows are validated below.
            port.reset_input_buffer()
            with args.output.open('x', newline='') as output:
                writer = csv.writer(output)
                writer.writerow(['sample_index', 'timestamp_us', 'adc_raw'])
                started = time.monotonic()
                print(f'Recording to {args.output}; Ctrl+C to stop.', flush=True)
                try:
                    while args.seconds is None or time.monotonic() - started < args.seconds:
                        fields = port.readline().strip().split(b',')
                        if len(fields) != 3:
                            continue
                        try:
                            index, timestamp, value = map(int, fields)
                        except ValueError:
                            continue
                        if index < 0 or timestamp < 0 or not 0 <= value <= 4095:
                            continue
                        if previous_index is not None:
                            if index <= previous_index or timestamp <= previous_timestamp:
                                print('Device restarted or sample order changed; ending recording.', flush=True)
                                break
                            gaps += index - previous_index - 1
                        writer.writerow([index, timestamp, value])
                        previous_index, previous_timestamp = index, timestamp
                        rows += 1
                        if rows % 50 == 0:
                            output.flush()
                except KeyboardInterrupt:
                    pass
    except (OSError, serial.SerialException) as exc:
        parser.exit(1, f'Error: {exc}\n')
    print(f'Saved {rows} samples; {gaps} missing sample indices.')
    if rows >= 8:
        try:
            plot_fft(args.output, show=not args.no_show)
        except (OSError, ValueError, ImportError) as exc:
            parser.exit(1, f'CSV saved, but plotting failed: {exc}\n')


if __name__ == '__main__':
    main()
