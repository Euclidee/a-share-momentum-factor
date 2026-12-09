"""冒烟测试：依赖能导入、包能导入。不涉及任何研究口径。"""


def test_imports():
    import baostock  # noqa: F401
    import matplotlib  # noqa: F401
    import numpy  # noqa: F401
    import pandas  # noqa: F401
    import pyarrow  # noqa: F401
    import scipy  # noqa: F401

    import momentum  # noqa: F401
