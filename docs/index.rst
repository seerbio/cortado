Cortado documentation
=====================

.. image:: _static/cortado_logo.png
   :height: 128px
   :alt: The logo of cortado, showing a stylized coffee cup

**Cortado** is a Python package that implements various methods to estimate
false discovery rates (FDR) in extreme-scale mass spectrometry proteomics
experiments. cortado is focused on gathering and reducing datasets to enable
applying efficient implementations to estimate FDR. An additional focus is
supporting peptide-centric searching through the "mixture-maximum" (MixMax)
approach, which also supports spectrum-centric searches.

Cortado is designed to be easy-to-use and flexible. Currently the following modes
are supported:

* :py:func:`~cortado.assign_confidence`:
    * Global PSM FDR
    * Global peptide or precursor FDR
    * MixMax *q*-value estimation (via :py:func:`blocking_mixmax <cortado.backends.blocking.run_blocking_mixmax>` or :py:func:`crema <cortado.backends.crema.run_crema>`)
    * Counting / "TDC" *q*-value estimation (via :py:func:`counting <cortado.backends.counting.run_counting>`)
* :py:func:`~cortado.protein.score_proteins`:
    * Protein scoring by rolling up PSM scores
    * Protein *q*-value estimation (via :py:func:`~cortado.protein.assign_protein_confidence`)

Getting Started
---------------

For help installing and running Cortado, see the :doc:`quickstart`.

Cortado Backends
----------------

Cortado supports consists of various backend modules that provide a variety of algorithmic
and computational behaviors. In addition to built-in backends, it's possible
to develop new workflows as plugins (for more, see :py:mod:`cortado.backends.registry`).

To learn more about the backends and how to configure them, see :doc:`backends`.

Contents
========

.. toctree::
    :maxdepth: 4

    quickstart
    backends
