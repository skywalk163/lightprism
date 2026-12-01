"""T-0577 数据引擎：合成 / 校验 / 去重。

模块划分：
- ``model``     ：程序 AST（不可变元组）+ 骨架指纹
- ``generate``  ：按来源与类别采样程序
- ``emit``      ：AST → 光明源码 / Python 源码
- ``verify``    ：进程内 parse + codegen + exec 的「现跑」验证与缓存
- ``filters``   ：去重、评测集隔离、模板家族上限
- ``build``     ：五路来源装配、清单与报告
"""

from .model import Program, skeleton, canonical_hash
from .generate import sample_program, SOURCES, CATEGORIES
from .emit import to_light, to_python
from .verify import LightRunner, PythonRunner

__all__ = [
    "Program",
    "skeleton",
    "canonical_hash",
    "sample_program",
    "SOURCES",
    "CATEGORIES",
    "to_light",
    "to_python",
    "LightRunner",
    "PythonRunner",
]
