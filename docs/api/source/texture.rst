texture
=======

The texture folder holds sonore's version of the sound texture model of
McDermott and Simoncelli (2011). A sound texture is a sound made of many
similar events, such as rain, fire, wind, or applause, whose character stays
the same over time. The model describes a texture by a set of time-averaged
statistics measured from a filterbank's envelopes, and it makes a new sound
by changing a noise until its statistics match a target. sonore's code was
written from the paper. Where it differs on purpose from the authors' MATLAB
toolbox (version 1.7), the difference is listed in
``so.texture.DIFFERENCES_FROM_TOOLBOX``.

The folder is reached as ``so.texture``, not as names in ``so`` itself, and
synthesis is imported from ``sonore.texture.synth``. The examples on this
page assume that these lines have been run first. They make 4 s of a
rain-like sound from short noise bursts, as a stand-in for a recording:

.. code-block:: python

   import sonore as so
   from scipy import stats
   from sonore.texture.synth import synthesize

   fs = 44100  # sampling rate [Hz]
   drop = so.gaussian_noise(0.005, fs, band=(1000, 8000), rng=0).ramp(0.002)
   rain = so.event_train(drop, 4.0, stats.expon(scale=1 / 200), level_db=stats.norm(0, 6), rng=0)

Measuring the statistics
------------------------

``so.texture.TextureStats.measure`` measures a sound's statistics. It first
averages the channels to one, resamples the sound to the model's sampling
rate (20000 Hz), and scales it to the model's RMS (0.01). It then splits it into 30 cosine-filter bands plus a lowpass
and a highpass band, and takes the compressed envelope of each band. The
statistics are the mean, variance, skewness, and kurtosis of each envelope,
the correlations between the envelopes of different bands, the power of each
envelope's modulations at 20 rates from 0.5 to 200 Hz, and two kinds of
correlation between modulation bands, which the paper calls C1 and C2. C1
correlates the modulations of bands one or two
bands apart within the same octave of
modulation rate, and C2 correlates each octave of modulation rate with the
next one within one band. ``so.texture.TextureModel``
holds every setting of the model, and its defaults are the paper's.

.. code-block:: python

   target = so.texture.TextureStats.measure(rain)
   print(target.env_mean.shape)  # (32,): one value per band, with the lowpass and highpass

The slowest modulation band is at 0.5 Hz, so a sound shorter than about 2 s
holds less than one of its cycles. The paper's recordings were 7 s long.
``TextureStats`` is a view, as in :doc:`views`: it keeps only time-averaged
statistics and leaves out every event's timing.

Synthesizing a texture
----------------------

``synthesize`` starts from Gaussian noise and adjusts it, one iteration at a
time, until its statistics match the target or a number of iterations has
passed. It returns the sound and a report. The report's ``snr`` gives, for
each iteration and each class of statistic, how closely the sound's
statistics match the target's, as a signal-to-noise ratio in decibels:
10 log10 of the target's summed squares over the summed squared errors.

.. code-block:: python

   texture, report = synthesize(target, duration=2.0, max_iter=5, rng=0)
   print(report["average_snr"])  # the best iteration's SNR, averaged over the classes [dB]

The example stops after 5 iterations to run quickly. The defaults are
5 s of sound and 60 iterations, which take about 2 minutes on one core,
because the time is about 0.4 s per iteration per second of sound. The
returned sound is at the model's sampling rate and RMS, so it is resampled
and its level set before it is mixed with other sounds.

For textures made of loud, brief pops, such as a crackling fire,
``sonore.texture.synth.pop_start`` makes a starting sound that already has
pops, which ``synthesize`` takes through its ``init=`` argument.
``sonore.texture.synth.pop_rate`` counts the pops per second in a sound.
``sonore.texture.grad`` holds the statistics of one band with their
gradients, which synthesis uses, and most users do not need it directly.

Reference by module
-------------------

``sonore.texture.stats``
~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.texture.stats

``sonore.texture.grad``
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.texture.grad

``sonore.texture.synth``
~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.texture.synth
