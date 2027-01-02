views
=====

The views folder holds the analyses that keep only part of a sound, such as
its spectrum, its pitch over time, or the envelopes of its frequency bands.
Because each one leaves something out, many different sounds give the same
view, and the sound cannot be recovered from the view alone. sonore calls
these analyses views, to tell them apart from the frames in :doc:`frames`,
which keep everything. A view is the right choice for measuring a property of
a sound, or for making a new sound that shares that property with it.

The examples on this page assume that these lines have been run first. The
sound in them, named ``glide``, is a harmonic complex whose F0 falls from 200
to 150 Hz.

.. code-block:: python

   import sonore as so
   from sonore import dB
   fs = 44100  # sampling rate [Hz]
   glide = so.harmonic_complex(1.0, fs, ([0, 1], [200, 150]))

What every view does
--------------------

Every view is a ``so.View``. Its ``discards`` attribute is a sentence that
says what the view leaves out, and its ``back_to_sound`` attribute says how
sonore can make a sound from it, if it can. Calling ``synthesize`` on a view
raises ``so.NotInvertibleError``, with both sentences in the message.

.. code-block:: python

   track = so.f0_track(glide)
   print(track.discards)       # F0Track keeps only the pitch and the voicing of each time window.
   print(track.back_to_sound)  # names so.source_filter_synthesize

Some views have a ``to_sound`` method. Its arguments supply what the view
left out, so the sound it returns is one of the many sounds that share the
view, not the original. ``Spectrum.to_sound``, for example, takes a duration
and a sampling rate and returns a noise with the measured spectrum, because
a spectrum keeps the level at each frequency and leaves out the phase.

.. code-block:: python

   spectrum = so.Spectrum.from_sound(glide)
   noise_with_that_spectrum = spectrum.to_sound(1.0, fs)

Many views also have a ``plot`` method, which draws the view with matplotlib
and returns the axes. On a view with no single picture, ``plot`` raises an
error that names what to plot instead.

Spectra and spectrograms
------------------------

``so.Spectrum`` is the level of a sound at each frequency over its whole
duration, and ``so.long_term_spectrum`` averages it over time windows or over
several sounds. A spectrogram, the level at each frequency in each time
window, comes from the magnitudes of an STFT in :doc:`frames`. Two views
make the spectrogram sharper by moving energy from where the window
spread it. ``so.reassigned_spectrogram`` moves each cell to a nearby time
and frequency, and ``so.synchrosqueeze`` moves each STFT coefficient in
frequency only. The synchrosqueezed STFT keeps the phases, so its
``to_sound`` gives the original sound back when its coefficients are
unchanged. ``so.tandem_power`` averages two spectrograms whose windows are
half a pitch period apart, which makes the power of a voiced sound steadier
from one time window to the next (Kawahara et al., 2011).

Pitch, voices, and speech
-------------------------

``so.f0_track`` estimates the F0 of each channel every 5 ms by default, with
0 where it judges the sound unvoiced. ``so.formant_track`` estimates the
first three formant frequencies by linear prediction, and ``so.LPC`` holds
the linear prediction itself. ``so.Cepstrum`` and ``so.MFCC`` hold the
cepstrum and the mel-frequency cepstral coefficients of each time window of
an STFT, which are summaries of the shape of each window's spectrum.

.. code-block:: python

   vowel = so.klatt_synthesize(0.5, fs, F0=120, AV=60, F1=730, F2=1090, F3=2440)
   formants = so.formant_track(vowel)
   pitch = so.f0_track(vowel)

``so.pitch_adaptive_envelope`` measures the spectral envelope of a voice and
``so.band_aperiodicity`` its aperiodicity, the share of noise at each
frequency, after the methods of the WORLD vocoder (Morise, 2015, 2016),
written from the papers. Together with an F0 track, they are what
``so.source_filter_synthesize`` in :doc:`sources` needs to rebuild the voice.
``so.scale_f0`` and ``so.warp_frequency`` change an F0 contour and a spectral
envelope before the voice is rebuilt.

``so.period_marks`` marks each glottal cycle in the voiced parts of a
recording. Its ``jitter`` and ``shimmer`` methods give the cycle-to-cycle
changes in period and in amplitude. Two more voice measures are methods of
other views: ``F0Track.hnr`` gives the harmonics-to-noise ratio in each time
window (Boersma, 1993), and ``Cepstrum.peak_prominence`` gives the cepstral
peak prominence (Hillenbrand, Cleveland, & Erickson, 1994).

Envelopes and modulation
------------------------

A temporal envelope is the slow change of a sound's amplitude over time. The
``envelopes`` method of filterbank subbands in :doc:`frames` gives a
``so.TemporalEnvelope`` per band. Its ``to_sound`` method puts the envelopes
on a carrier, and ``so.channel_vocode`` does the whole channel vocoder in
one call.

``so.ModulationSpectrum`` is the two-dimensional Fourier transform of a
spectrogram, which shows how strongly the spectrogram varies at each rate
along time [Hz] and each density along frequency. Made from an STFT, the
density is in cycles per kHz. ``so.ModulationSpectrum.octave(sound)`` uses
filterbank envelopes instead, and gives the density in cycles per octave, the unit of
the ripples in :doc:`sources`.
``so.ModulationSpectrogram`` measures how strongly each band's envelope is
modulated at each rate, in each time window.

.. code-block:: python

   bank = so.gammatone_filterbank(32, 100, 8000)
   envelopes = bank.analyze(glide).envelopes()
   modulation = so.ModulationSpectrogram(envelopes)

Timbre and music
----------------

``so.spectral_centroid``, ``so.spectral_flux``, and ``so.log_attack_time``
are timbre descriptors after Peeters et al. (2011). ``so.chroma`` measures
the power in each of the 12 pitch classes, with the octaves added together.
``so.partial_tracks`` follows the sinusoidal components of a sound across
time windows, and its ``to_sound`` plays them back with an oscillator bank.
``so.harmonic_tracks`` measures one recorded note as the levels of the
harmonics of one pitch contour, and its ``to_sound`` builds the note again at
any frequency.

Changing a sound through a view
-------------------------------

Some functions here change a sound by going through a view and back.
``so.time_stretch`` changes the duration without changing the pitch, and
``so.pitch_shift`` changes the pitch without changing the duration, both with
a phase vocoder. ``so.quilt`` cuts a sound into segments of one length and
joins them in a new order, after Overath et al. (2015).

.. code-block:: python

   slower = so.time_stretch(glide, 1.5)  # 1.5 times as long
   higher = so.pitch_shift(glide, 2)     # 2 semitones higher

A time-frequency mask holds one gain for each coefficient of a frame.
``so.ideal_binary_mask`` keeps the coefficients where one sound, the target,
is stronger than another, the masker. Multiplying the STFT of their mixture
by the mask and converting the result back to a sound keeps mostly the
target. In the example below the mixture's RMS is 0.14, and the estimate's
RMS is 0.10, the same as the tone's to two decimal places:

.. code-block:: python

   tone = so.pure_tone(1.0, fs, 1000) - 20*dB
   noise = so.gaussian_noise(1.0, fs, rng=0) - 20*dB
   mask = so.ideal_binary_mask(so.STFT(tone), so.STFT(noise))
   estimate = (so.STFT(tone + noise) * mask).to_sound()

``so.envelope_peaks`` measures how large the brief peaks, or pops, in a
sound's envelope are, such as the crackles of a fire. It gives the exponent
of a power law fitted to the largest envelope values.

Reference by module
-------------------

``sonore.views.view``
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.views.view

``sonore.views.spectra``
~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.views.spectra

``sonore.views.temporal_envelope``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.views.temporal_envelope

``sonore.views.mask``
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.views.mask

``sonore.views.modulation``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.views.modulation

``sonore.views.modspectrogram``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.views.modspectrogram

``sonore.views.cepstrum``
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.views.cepstrum

``sonore.views.mfcc``
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.views.mfcc

``sonore.views.lpc``
~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.views.lpc

``sonore.views.f0``
~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.views.f0

``sonore.views.spectral_envelope``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.views.spectral_envelope

``sonore.views.aperiodicity``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.views.aperiodicity

``sonore.views.envelope_peaks``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.views.envelope_peaks

``sonore.views.phasevocoder``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.views.phasevocoder

``sonore.views.partials``
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.views.partials

``sonore.views.harmonics``
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.views.harmonics

``sonore.views.periods``
~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.views.periods

``sonore.views.timbre``
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.views.timbre

``sonore.views.chroma``
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.views.chroma

``sonore.views.quilting``
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.views.quilting
