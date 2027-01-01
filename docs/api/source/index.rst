sonore API reference
====================

Every public name in sonore, generated from the docstrings. The pages follow
the package's folders, which follow meaning: core, sounds made from parameters
(sources), invertible analyses (frames), one-way analyses (views), then the
topics spatial and texture (see `the layout notes
<https://github.com/choyun1/sonore/blob/main/docs/design/layout.md>`_).
After ``import sonore as so``, almost every name here is also reachable as
``so.<name>``; the few that are not, such as
``sonore.core.utils.erb_bandwidth``, are imported from their module.

The `listening gallery <https://choyun1.github.io/sonore/gallery/>`_ shows
these objects at work.

.. note::

   Cho audited the code one module at a time, reading an audit guide for each
   module and parts of the code (`issue #48
   <https://github.com/choyun1/sonore/issues/48>`_). Each page starts with a
   hand-written introduction to its folder, followed by the docstrings.

.. toctree::
   :maxdepth: 2

   conventions
   core
   sources
   frames
   views
   spatial
   texture
   plotting

.. toctree::
   :caption: Elsewhere

   sonore home page <https://choyun1.github.io/sonore/>
   Listening gallery <https://choyun1.github.io/sonore/gallery/>
   sonore on GitHub <https://github.com/choyun1/sonore>
