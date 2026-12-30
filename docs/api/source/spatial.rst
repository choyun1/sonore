spatial
=======

The spatial folder holds what makes a sound seem to come from a place: the
differences between the two ears, the filtering by the head and outer ears,
and the echoes of a room. Its functions make two-channel sounds for
headphones, with the left ear in the first channel and the right ear in the
second. It also measures interaural cues from two-channel sounds, and room
reverberation from impulse responses.

The examples on this page assume that these lines have been run first:

.. code-block:: python

   import numpy as np
   import sonore as so
   fs = 44100  # sampling rate [Hz]
   burst = so.gaussian_noise(0.5, fs, rng=0).ramp(0.02)

Interaural differences
----------------------

The two simplest cues to where a sound is are the interaural time difference
(ITD), the difference between the times at which a sound reaches the two
ears, and the interaural level difference (ILD), the difference between its
levels at the two ears. ``so.apply_itd_ild`` gives a sound a chosen ITD [s]
and ILD [dB]. A positive ITD delays the left ear, so the right ear hears the
sound first, and a positive ILD makes the right ear louder.
``so.interaural_cues`` measures the ITD, the ILD, and the interaural
coherence in each time window of a two-channel sound.

.. code-block:: python

   placed = so.apply_itd_ild(burst, itd=500e-6, ild=6)  # 500 µs, 6 dB, both toward the right
   cues = so.interaural_cues(placed)
   print(np.median(cues.itd), np.median(cues.ild))  # about 0.0005 s and 6 dB

``so.correlated_noise`` makes two-channel noise with a chosen correlation
between the ears. ``so.oscor`` and ``so.phasewarp`` are noises whose
interaural correlation or phase changes over time (Siveke et al., 2008).

Head-related impulse responses
------------------------------

A head-related impulse response (HRIR) is the pair of impulse responses from
a point in space to the two eardrums, measured on a person or on a manikin.
Filtering a sound through the HRIR of a position adds all the cues the head
and ears give to that position, including the ITD, the ILD, and the spectral
changes that help to tell front from back and up from down.

``so.load_hrirs`` loads a public set of HRIRs as a ``so.HRIRSet``,
downloading it the first time it is used and keeping it in a cache folder.
The default set is PKU-IOA, measured on a KEMAR manikin (Qu et al., 2009),
and loading its 1 m distance downloads about 13 MB. ``so.spatialize`` puts a
mono sound at one position, and ``so.move_sound`` moves it along a path.
Positions are in meters from the center of the head, with x to the right,
y to the front, and z up. ``so.hcc_trajectory`` describes a path in
distance [cm], elevation [degrees], and azimuth [degrees, clockwise from the
front] instead, as functions of time.

.. not run: downloads HRIRs

.. code-block:: python

   hrirs = so.load_hrirs()
   to_the_right = so.spatialize(burst, [1, 0, 0], hrirs)  # 1 m to the right
   path = so.hcc_trajectory(100, 0, ([0, 0.5], [-90, 90]))  # left to right in front, at 1 m
   moving = so.move_sound(burst, path, hrirs)

The tests do not run this example, because it downloads the HRIRs.

Rooms
-----

``so.synth_ir`` makes a room impulse response from the statistics of real
rooms that Traer and McDermott (2016) measured. Its first argument is the
reverberation time, RT60, the time in seconds that the reverberation takes
to decay by 60 dB. Convolving a sound with the impulse response puts it in
that room. ``so.measure_rt60`` measures the RT60 in each frequency band of
an impulse response, recorded or synthesized.

.. code-block:: python

   room = so.synth_ir(0.5, fs, rng=0)  # RT60 of 0.5 s
   in_the_room = burst.convolve(room)
   band_centers, rt60s = so.measure_rt60(room)

Without ``drr_db=``, ``synth_ir`` returns only the reverberant tail. With it,
the impulse response also has the direct sound at time 0, and
``drr_db`` sets the ratio of the direct sound's energy to the reverberation's
in decibels. ``move_sound`` takes a room impulse response through its
``room=`` argument.

Reference by module
-------------------

``sonore.spatial.spatialization``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.spatial.spatialization

``sonore.spatial.hrir_data``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.spatial.hrir_data

``sonore.spatial.binaural``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.spatial.binaural

``sonore.spatial.reverb``
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: sonore.spatial.reverb
