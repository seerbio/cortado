"""
`cortado.backends.crema`: estimate FDR by collecting results on a single node and running `crema`
"""
from pyspark.sql import DataFrame as _DataFrame


class CremaBackend:
    def __call__(self, dataframe: _DataFrame, **kwargs):
        raise NotImplementedError("TODO")  # TODO
