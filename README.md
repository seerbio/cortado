<img alt="cortado logo" src="./static/cortado_logo.png" height="128" align="left" style="margin: 8px">

**cortado** is a Python package that implements various methods to estimate
false discovery rates (FDR) in extreme-scale mass spectrometry proteomics
experiments. cortado is focused on gathering and reducing datasets to enable
applying efficient implementations to estimate FDR, such as those found in
[crema](https://github.com)

## Installation  

cortado requires Python 3.8+ and can be installed with pip:  

```shell
pip3 install git+https://github.com/seerbio/cortado.git@main
```

## Basic Usage  

Example usage:
```pycon
>>> from cortado import PsmDataset, assign_confidence
>>> import pandas as pd
>>> import pyspark
>>> spark = pyspark.sql.SparkSession.builder.getOrCreate()
>>> dset = PsmDataset(spark.createDataFrame(pd.DataFrame([{'spec': i, 'score': s, 'pep': i, 'tgt': t, 'prot':''} for (i, (s, t)) in enumerate([(s,True) for s in randn(16)]+[(s,False) for s in randn(16)-1])])), 'tgt', ['spec'], ['score'], 'pep', 'prot', ';')
>>> res = assign_confidence(dset, "score", desc=False)
>>> type(res)
<class 'tuple'>
>>> f'pi0={100*res[0]:.2f}%'
'pi0=35.51%'
>>> res[1]
    index     score   tgt  pep  spec   q-value
0       0  1.719589  True    3     3  0.000000
1       1  1.519995  True    2     2  0.000000
2       2  0.943046  True   10    10  0.000000
3       3  0.929505  True    4     4  0.000000
..    ...       ...   ...  ...   ...       ...
12     17 -0.569312  True   12    12  0.190144
13     26 -1.416906  True   15    15  0.413993
14     29 -2.094603  True    6     6  0.480838
15     31 -2.739677  True   11    11  0.513285

[16 rows x 6 columns]
```
