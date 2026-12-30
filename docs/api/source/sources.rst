sources
=======

The sources folder holds the functions and classes that make a sound from
parameters alone, with no recording to start from. They cover tones, harmonic
complexes, noises, and chirps; voices from a glottal source or from Klatt's
formant synthesizer; spectrotemporal ripples; and textures made of many copies
of one event. Each function returns a :doc:`Sound <core>`.

The examples on this page assume that these three lines have been run first:

.. code-block:: python

   import sonore as so
   from sonore import dB
   fs = 44100  # sampling rate [Hz]

Arguments and levels
--------------------

Most functions here take the duration in seconds and the sampling rate in
hertz as their first two arguments, followed by what the sound is made of.
``so.pure_tone(0.5, fs, 1000)`` is 0.5 s of a 1000 Hz tone, and
``so.silence(0.2, fs)`` is 0.2 s of zeros.

The functions that make tones, harmonic complexes, noises, voices, and
ripples scale their output so that its RMS (root-mean-square value) is 1.
``so.event_train`` instead keeps each event at the level it was given. A
level change in decibels then sets the level of each sound relative to an RMS
of 1, so the sounds in a mixture are set one at a time before they are added:

.. code-block:: python

   tone = so.pure_tone(1.0, fs, 1000) - 20*dB
   noise = so.gaussian_noise(1.0, fs, rng=0) - 25*dB
   mixture = tone + noise  # the tone is 5 dB above the noise

The functions that use random numbers take an ``rng=`` argument. Passing a
whole number, as in ``rng=0``, makes the same sound each time the code is
run. Leaving it out makes a different sound each time.

Tones, harmonic complexes, and chirps
-------------------------------------

``so.pure_tone`` makes a sinusoid at one frequency. ``so.harmonic_complex``
makes a sum of harmonics of a fundamental frequency (F0). Its ``harmonics=``
argument chooses which harmonic numbers are present, and ``amplitudes=`` and
``phases=`` set each harmonic's amplitude and starting phase. The F0 can be a
single number in hertz or a contour, given as a pair: a list of times [s]
and a list of the F0 values [Hz] at those times.

.. code-block:: python

   complex_tone = so.harmonic_complex(1.0, fs, 200, harmonics=range(3, 11))
   glide = so.harmonic_complex(1.0, fs, ([0, 1], [200, 150]))  # F0 falls from 200 to 150 Hz

``so.schroeder_complex`` is a harmonic complex with equal amplitudes and
Schroeder phases, which keep the peaks of its waveform low. For a 200 Hz
complex with every harmonic below 22050 Hz, its peak is 1.7 times its RMS,
against 14.8 times for the same harmonics all in cosine phase. ``so.pulse_train``,
``so.square_wave``, and ``so.sawtooth_wave`` make the periodic waveforms their
names describe, and they are band-limited by default, so that none of their
harmonics lie above half the sampling rate. ``so.linear_chirp`` and
``so.exponential_chirp`` sweep from one frequency to another, at a constant
rate in hertz per second or in octaves per second.

Noises
------

``so.gaussian_noise`` makes noise with a flat spectrum unless it is told
otherwise. ``band=`` keeps only the frequencies between two limits [Hz],
``tilt=`` gives the spectrum a slope in decibels per octave, and
``spectrum=`` gives it the shape of a measured spectrum, such as one from
:doc:`views`. ``n_channels=`` makes independent noise in each channel.

.. code-block:: python

   band_noise = so.gaussian_noise(1.0, fs, band=(500, 2000), rng=0)
   pink = so.gaussian_noise(1.0, fs, tilt=-3, rng=0)  # -3 dB per octave, pink noise

``so.iterated_ripple_noise`` adds a noise to delayed copies of itself, which
gives a pitch at 1 divided by the delay. ``so.correlated_noise`` makes
two-channel noise whose correlation between the two channels is a chosen
value. ``so.gaussian_spectrogram`` makes a spectrogram whose levels are random
but correlated across time and frequency, after McDermott, Wrobleski, and
Oxenham (2011), and its ``to_sound`` method makes a sound with that
spectrogram.

.. code-block:: python

   irn = so.iterated_ripple_noise(1.0, fs, 1 / 200, rng=0)  # a pitch near 200 Hz

Voices
------

sonore has three ways to make a voice from parameters. ``so.glottal_source``
makes a train of glottal pulses on a fixed F0 or an F0 contour, using the
Liljencrants-Fant (LF) model. By default it returns the derivative of the
airflow through the glottis, the opening between the vocal folds, and with
``flow=True`` it returns the airflow itself. Either one is the source before
the vocal tract filters it.

``so.klatt_synthesize`` is a formant synthesizer after Klatt (1980). Its
arguments are named as in Klatt's paper: ``F0`` is the fundamental frequency
[Hz], ``AV`` the amplitude of voicing [dB], and ``F1`` to ``F3`` the first
three formant frequencies [Hz]. Each can be a number or a contour of
``(times, values)``, as for ``harmonic_complex``. ``so.klatt_continuum``
makes a list of parameter sets that step evenly from one sound to another,
for a continuum of stimuli.

.. code-block:: python

   vowel = so.klatt_synthesize(0.5, fs, F0=120, AV=60, F1=730, F2=1090, F3=2440)

``so.source_filter_synthesize`` rebuilds a voice from three measurements of a
recorded one: an F0 track, a spectral envelope, and an aperiodicity, which
are all made by functions in :doc:`views`. Changing one of them before
rebuilding the voice changes one property of the voice, such as its pitch,
and leaves the others as they were.

Ripples and events
------------------

A spectrotemporal ripple is a sound whose spectrogram has a sinusoidal
pattern, defined by a rate in cycles per second along time and a density in
cycles per octave along frequency. ``so.Ripple`` describes one such pattern,
``so.RippleSum`` adds several, ``so.DynamicRipple`` lets the rate and density
wander over time (Escabí & Schreiner, 2002), and ``so.ripple_sound`` turns
any of them into a sound. By default the sound is made of many tones spaced
evenly in log frequency.

.. code-block:: python

   ripple = so.ripple_sound(so.Ripple(rate=4, density=1), 1.0, fs)

``so.event_train`` places copies of one short sound at random times, levels,
and pitches. With few copies it makes a sequence of separate events, and with
many it makes a texture. The intervals between events are drawn from a
distribution, such as ``scipy.stats.expon(scale=1/30)`` for random times at an
average of 30 events per second:

.. code-block:: python

   from scipy import stats

   click = so.pure_tone(0.01, fs, 2000).ramp(0.003)
   clicks = so.event_train(click, 1.0, stats.expon(scale=1 / 30), rng=0)

Reference by module
-------------------

``sonore.sources.waveforms``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.sources.waveforms

``sonore.sources.klatt``
~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.sources.klatt

``sonore.sources.source_filter``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.sources.source_filter

``sonore.sources.ripples``
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.sources.ripples

``sonore.sources.gaussian_spectrogram``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.sources.gaussian_spectrogram

``sonore.sources.events``
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.sources.events
