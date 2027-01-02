frames
======

The frames folder holds the analyses that keep all of a sound. A ``Frame``
turns a sound into a set of numbers, its coefficients, and turns the
coefficients back into the same sound, up to rounding errors in the last few
digits. The two kinds of ``Frame`` in sonore are the short-time Fourier
transform (STFT), which cuts the sound into overlapping time windows and takes
the spectrum of each, and filterbanks, which split the sound into frequency
bands, as the cochlea does. A ``Frame`` is the right choice when the sound has
to come back, for example after the coefficients have been changed. Analyses that keep only
part of a sound, such as a spectrogram without its phases, are in
:doc:`views`.

The examples on this page assume that these lines have been run first. The
sound in them, named ``glide``, is a harmonic complex whose F0 falls from 200
to 150 Hz.

.. code-block:: python

   import numpy as np
   import sonore as so
   fs = 44100  # sampling rate [Hz]
   glide = so.harmonic_complex(1.0, fs, ([0, 1], [200, 150]))

What every Frame does
---------------------

Every ``Frame`` has the methods of ``so.Frame``. ``analyze`` takes a sound and
returns its coefficients, and ``synthesize`` takes coefficients and returns a
sound. When the coefficients come unchanged from ``analyze``, ``synthesize``
returns the original sound. When they have been changed, there is usually no
sound whose coefficients are exactly the changed ones, and ``synthesize``
returns the sound whose coefficients are nearest to them, in the
least-squares sense. The coefficients also have a ``to_sound`` method, which
calls the ``synthesize`` of the ``Frame`` that made them.

``frame_bounds`` gives two numbers, A and B. For any sound of a given length,
the energy of the coefficients (the sum of their squared magnitudes) lies
between A and B times the energy of the sound. When A is above 0, no sound is
lost in the analysis, and the ``Frame`` can be inverted. When A equals B, the
``Frame`` is called tight, and the coefficients' energy is the same multiple of
the sound's energy for every sound. A filterbank with a gap between its
filters has A equal to 0: it can still analyze a sound, but ``synthesize``
raises an error, because the part of the sound in the gap is lost.

Where the name comes from
-------------------------

The name comes from frame theory in mathematics. A frame is a set of vectors
that can represent every signal, like a basis, but it may have more vectors
than a basis needs, so the representation is redundant. What makes a set of
vectors a frame is the condition that ``frame_bounds`` measures: the energy
of the coefficients stays between A and B times the energy of the signal,
with A above 0. That condition is enough for an inverse to exist, and the
least-squares inverse is the one that ``synthesize`` computes. Frames were
introduced by Duffin and Schaeffer (1952), and Christensen (2003) is a
textbook on them. Daubechies, Grossmann, and Meyer (1986) described the
"painless" case, in which the inverse is a division by the sum of the squared
windows, one number per sample, instead of the inversion of a large matrix.
The STFTs in sonore are painless in that sense, because each window fits in
one FFT. Balazs et al. (2011) extended the idea to nonstationary Gabor
frames, whose windows change over time, as in ``TVGaborFrame``, or whose
filters change over frequency, as in a filterbank. For a filterbank the
division is by the sum of the squared filter responses at each frequency. In sonore,
"frame" means only this; one time window of an analysis is called a time
window, not a frame, as :doc:`conventions` explains.

- Balazs, P., Dörfler, M., Jaillet, F., Holighaus, N., & Velasco, G. (2011).
  Theory, implementation and applications of nonstationary Gabor frames.
  *Journal of Computational and Applied Mathematics*, 236(6), 1481–1496.
- Christensen, O. (2003). *An Introduction to Frames and Riesz Bases*.
  Birkhäuser.
- Daubechies, I., Grossmann, A., & Meyer, Y. (1986). Painless nonorthogonal
  expansions. *Journal of Mathematical Physics*, 27(5), 1271–1283.
- Duffin, R. J., & Schaeffer, A. C. (1952). A class of nonharmonic Fourier
  series. *Transactions of the American Mathematical Society*, 72(2),
  341–366. doi:10.1090/S0002-9947-1952-0047179-6

The STFT
--------

``so.STFT(glide)`` is the STFT of the sound ``glide``, with 20 ms time
windows by default.
Its ``data`` array has shape ``(n_channels, n_frequencies, n_windows)``, and
its ``f`` and ``t`` hold the frequencies [Hz] and the window center times [s].
The ``Frame`` behind it is a ``so.GaborFrame``, which holds the window length,
the hop between windows, and the window shape. A ``GaborFrame`` analyzes
any number of sounds with the same settings, and it can also stream, as
described in :doc:`core`.

.. code-block:: python

   stft = so.STFT(glide, win_dur=0.02)
   print(stft.data.shape)  # (1, 442, 205): 1 channel, 442 frequencies, 205 time windows
   back = stft.to_sound()
   print(np.max(np.abs(back.data - glide.data)))  # about 5e-15

   gabor_frame = so.GaborFrame(0.02)  # the same 20 ms windows
   print(np.array_equal(gabor_frame.analyze(glide).data, stft.data))  # True

``so.TVGaborFrame`` is a ``GaborFrame`` whose window length changes over time,
for example short windows at an onset and long ones where the sound is
steady. ``stft.griffin_lim`` makes a sound from the magnitudes alone, by
the fast Griffin-Lim method (Perraudin et al., 2013), which
estimates phases that fit them.

Filterbanks
-----------

``so.gammatone_filterbank`` makes a bank of gammatone filters, the usual
model of the cochlea's frequency analysis, spaced equally on the ERB-number
scale by default. ``so.cosine_filterbank`` makes half-cycle cosine filters,
as in McDermott and Simoncelli's (2011) texture model, and
``so.morlet_filterbank`` makes Morlet wavelets. All three return a
``so.Filterbank``. By default a bank also has a lowpass filter below its
lowest band and a highpass filter above its highest, so that the bank also
covers the frequencies outside its bands. A bank asked for 32 bands therefore has 34.

``analyze`` returns a ``so.Subbands``, which holds one band-limited sound
per filter and their center frequencies in ``cfs``. Its ``envelopes`` method
gives the Hilbert envelope of every band, the slow changes of each band's
amplitude, which plotted together make a cochleagram. Its ``tfs`` method
gives the temporal fine structure, the fast oscillation under each envelope.
The product of the two is the subbands again.

.. code-block:: python

   bank = so.gammatone_filterbank(32, 100, 8000)  # 32 bands from 100 to 8000 Hz
   subbands = bank.analyze(glide)
   print(len(subbands.cfs))  # 34, with the lowpass and highpass bands
   back = subbands.to_sound()
   envelopes = subbands.envelopes()

The envelopes of one sound and the fine structure of another make a vocoded
sound, as in the example below, where the envelopes of ``glide`` are imposed
on the fine structure of a noise:

.. code-block:: python

   carrier = so.gaussian_noise(1.0, fs, rng=0)
   vocoded = (envelopes * bank.analyze(carrier).tfs()).to_sound()

A ``Filterbank`` keeps every band at the full sampling rate, so its
coefficients take as many numbers as the sound, times the number of bands.
``so.DecimatedFilterbank`` keeps each band at a lower rate set by its
bandwidth, so it stores fewer numbers and is still exactly invertible.

Reference by module
-------------------

``sonore.frames.frame``
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.frames.frame

``sonore.frames.filterbank``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.frames.filterbank

``sonore.frames.gabor``
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.frames.gabor
