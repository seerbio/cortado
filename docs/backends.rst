Backends
========

Cortado supports consists of various backend modules that provide a variety of
algorithmic and computational behaviors. In addition to built-in backends, it's
possible to develop new workflows as plugins (for more, see
:py:mod:`cortado.backends.registry`).


Built-in Backends
-----------------

Cortado has the following built-in backends:

* :py:func:`~cortado.backends.blocking_mixmax` -- Optimized MixMax implementation for large-scale datasets
* :py:func:`~cortado.backends.crema` -- Runs `crema <https://github.com/Noble-Lab/crema>`_ on a single node (inefficient for large datasets)
* :py:func:`~cortado.backends.counting` -- Basic counting/TDC implementation using Spark
* :py:func:`~cortado.backends.none` -- Does no calculations and returns pre-calculated *q*-values
