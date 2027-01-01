core
====

The core folder holds the ``Sound`` class and the operations on sounds that
need no analysis: changing the level, cutting, padding, joining, mixing,
and filtering. It also holds the decibel unit ``dB``, conversions between frequency
scales, and the functions that pass a sound to an analysis one block at a
time. Every other folder in sonore builds on these pieces.

The examples on this page assume that these three lines have been run first:

.. code-block:: python

   import sonore as so
   from sonore import dB
   fs = 44100  # sampling rate [Hz]

They also use ``so.pure_tone``, ``so.gaussian_noise``, and ``so.silence`` from
:doc:`sources` to have sounds to work with. The examples are run by
``tests/test_api_pages.py``, so they work with the sonore version this page
describes.

The Sound class
---------------

A ``Sound`` holds an array of samples and its sampling rate in hertz. The
array has shape ``(n_samples, n_channels)``, so time runs down the first axis,
and a mono sound has one channel.

Methods such as ``ramp`` and ``pad`` do not change the ``Sound`` they are
called on. Each one returns a new ``Sound``, which has to be given a name of
its own to be used. After ``ramped = tone.ramp(0.01)``, ``ramped`` holds the
tone with ramps, and ``tone`` still holds the tone without them.

A sound can be made from a NumPy array, read from an audio file with
``so.load``, or made by a function in :doc:`sources`:

.. code-block:: python

   import numpy as np

   samples = np.random.default_rng(0).standard_normal(fs)  # one second of noise
   from_array = so.Sound(samples, fs)
   tone = so.pure_tone(0.5, fs, 1000)  # 0.5 s of a 1000 Hz tone
   print(tone.duration, tone.n_channels, tone.rms)  # 0.5 1 1.0

Slicing a sound selects by time in seconds, not by sample number, so
``tone[0.1:0.3]`` is a new ``Sound`` holding the samples from 0.1 s to 0.3 s.
Each time is converted to a sample number by multiplying it by the sampling
rate and rounding to the nearest whole number, and the slice runs from the
first sample number up to, but not including, the second. At 44100 Hz,
``tone[0.1:0.3]`` holds samples 4410 to 13229, which is 8820 samples. A
negative time counts back from the end, so ``tone[-0.1:]`` is the last 0.1 s,
and a time past either end of the sound stops at that end. The samples themselves are
in ``tone.data``, which is a read-only NumPy array. The methods below are a
few of the ones the reference lists under ``Sound``:

.. code-block:: python

   middle = tone[0.1:0.3]
   ramped = tone.ramp(0.01)         # 10 ms onset and offset ramps
   padded = ramped.pad(before=0.2)  # 0.2 s of silence before the tone
   stereo = ramped.to_stereo()      # the same signal in both channels

``save`` writes a sound to an audio file, with the format taken from the
file name's extension. ``play`` plays it through the computer's default
sound device; it needs the optional ``sounddevice`` package, which
``pip install 'sonore[play]'`` installs. In a Jupyter notebook, a ``Sound``
on the last line of a cell shows an audio player instead, which needs no extra
package. The player plays the sound at its true level, so it is shown only
when the sound's peak is at most 1; ``normalize(peak=0.9)`` brings a louder
sound into range.

Levels in decibels
------------------

``dB`` is a unit for changes of level, imported with
``from sonore import dB``. ``snd + 6*dB`` does not add anything to the
samples. It returns a copy of ``snd`` with every sample multiplied by
:math:`10^{6/20}`, about 2.0, which is a level 6 dB higher. ``snd - 6*dB``
divides every sample by the same factor, which gives a
level 6 dB lower. Writing a plain number instead, as in ``snd + 0.5``, raises
an error, because it could be read either as a level change or as 0.5 added to
every sample.

Between two sounds, ``+`` does add the samples: ``tone + noise`` is the two
sounds played together.

The functions in :doc:`sources` scale the sounds they make to an RMS of 1,
so set each sound's level before mixing. In the example below the tone is
10 dB above the noise:

.. code-block:: python

   quiet_tone = tone - 20*dB
   noise = so.gaussian_noise(0.5, fs, rng=0) - 30*dB
   mixture = quiet_tone + noise
   print(so.relative_db([quiet_tone, noise]))  # [0.0, -10.0], up to rounding

``so.relative_db`` gives the RMS level of each sound in decibels relative to
the first one. To set a level directly, ``normalize`` scales a sound to a
target RMS or, with ``peak=``, a target peak.

Working with several sounds
---------------------------

The functions in ``sonore.core.processing`` take a list of sounds.
``so.concat`` joins sounds end to end, and ``so.mix`` adds sounds that may have
different lengths, lining them up at the start, center, or end.
``so.match_lengths``, ``so.match_fs``, and ``so.match_channels`` bring a list
of sounds to a common length, sampling rate, or number of channels.
``so.splice`` cuts one sound into segments and joins them in a new order with
cross-fades; ``so.quilt``, in :doc:`views`, uses it to make sound quilts.

.. code-block:: python

   gap = so.silence(0.2, fs)
   sequence = so.concat([quiet_tone, gap, noise])
   overlap = so.mix([quiet_tone, noise[0:0.2]], align="center")

The same module has filters that need no analysis. ``so.bandpass`` and
``so.butter_filter`` apply Butterworth filters, and ``so.amplitude_modulate``
multiplies a sound by a sinusoidal envelope. ``so.resonator`` and
``so.antiresonator`` are the second-order filters that Klatt's synthesizer
uses for formants and antiformants, and they can be applied to any sound.

.. code-block:: python

   band = so.bandpass(noise, 500, 2000)                   # 500 to 2000 Hz
   modulated = so.amplitude_modulate(tone, 4, depth=0.5)  # 4 Hz, half depth

Units and frequency scales
--------------------------

``sonore.core.utils`` converts decibels to amplitude and power ratios and
back (``so.db_to_amp``, ``so.amp_to_db``, ``so.db_to_power``,
``so.power_to_db``). It also converts frequencies in hertz to the ERB-number
scale (Glasberg & Moore, 1990) and the mel scale, and frequency ratios to
cents. ``so.note_to_freq`` gives the frequency of a note name in equal
temperament. ``so.FrequencyScale`` describes a frequency axis, such as the
ERB-number scale, and the filterbanks in :doc:`frames` space their center
frequencies equally on one.

.. code-block:: python

   print(so.freq_to_erb(1000))      # about 15.6 Cams
   print(so.note_to_freq("A4"))     # 440.0 Hz
   print(so.ratio_to_cents(3 / 2))  # about 702 cents, a just fifth

``so.adaptive_tuning`` tunes a score the way singers and string players tune
a chord as it comes. Each voice is a list of (note name, length in beats), and
the result gives every note a frequency: each chord is pulled toward just
intervals, each voice's steps stay near their equal-tempered sizes, and the
lowest voice holds the key near equal temperament. The weights of these pulls
are arguments; the design note
`adaptive-tuning.md <https://github.com/choyun1/sonore/blob/main/docs/design/music/adaptive-tuning.md>`_
says what each one changes on a Bach chorale.

.. code-block:: python

   tuned = so.adaptive_tuning({
       "soprano": [("E4", 1), ("F4", 1), ("E4", 2)],
       "bass": [("C3", 1), ("D3", 1), ("C3", 2)],
   })
   print(tuned["soprano"])  # about 327, 350 and 328 Hz; equal temperament has 330, 349, 330

A few helpers are not in ``so`` and are imported from their module, such as
``sonore.core.utils.erb_bandwidth``, the equivalent rectangular bandwidth of
the auditory filter at a given frequency.

Streams and live input
----------------------

Most analyses in sonore take a whole sound. Some of them can also take a
sound that arrives in pieces, such as input from a microphone; running an
analysis this way is called streaming. ``so.blocks`` cuts a sound into blocks of a fixed number of
samples. ``so.stream`` passes the blocks to an analysis one at a time and
yields the part of the result that each block completes. Joined in order, the
parts equal the analysis of the whole sound, and sonore's tests check this
for each analysis that streams. The example below streams the STFT, from
:doc:`frames`, in blocks of 441 samples (10 ms):

.. code-block:: python

   stft_frame = so.GaborFrame(20e-3)  # 20 ms time windows
   parts = list(so.stream(stft_frame, so.blocks(noise, 441)))
   joined = so.STFT.concatenate(parts)
   whole = stft_frame.analyze(noise)
   print(np.array_equal(joined.data, whole.data))  # True

``so.live_blocks`` yields blocks from a microphone or sound card instead of
from a stored sound. It needs the optional ``sounddevice`` package
(``pip install 'sonore[live]'``). The example below tracks the pitch of
the microphone input, in blocks of 10 ms, and prints it until the program is
stopped. The tests do not run it, because the test machines have no
microphone.

.. not run: needs a microphone

.. code-block:: python

   tracker = so.F0TrackStream()
   for part in so.stream(tracker, so.live_blocks(16000, 160)):
       print(part.t, part.f0[0])

The analyses that stream are listed in the design document
`streaming.md <https://github.com/choyun1/sonore/blob/main/docs/design/streaming.md>`_.

FFT threads
-----------

Many analyses in sonore use long FFTs, which SciPy can split across threads.
By default sonore uses every processor core that the program may run on. When
several sonore programs run at once, for example one per core,
``so.set_fft_workers(1)`` keeps them from competing for the same cores. The
number of threads is meant to change only the speed. ``tests/core/test_fft.py``
checks that a filterbank analysis and its resynthesis give identical numbers
with one thread and with three.

Reference by module
-------------------

``sonore.core.utils``
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.core.utils

``sonore.core.tuning``
~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.core.tuning

``sonore.core.units``
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.core.units

``sonore.core.fft``
~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.core.fft

``sonore.core.sound``
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.core.sound

``sonore.core.stream``
~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.core.stream

``sonore.core.live``
~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.core.live

``sonore.core.processing``
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.core.processing
