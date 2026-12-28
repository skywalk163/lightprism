#!/usr/bin/env python3
"""T-1358 OpenI 训练任务启动文件：把 openi_t1358_run.sh 跑起来。"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SH = os.path.join(HERE, "openi_t1358_run.sh")
if not os.path.exists(SH):
    sys.stderr.write("[t1358] missing %s\n" % SH)
    sys.exit(2)
sys.stderr.write("[t1358] exec %s cwd=%s\n" % (SH, os.getcwd()))
sys.stderr.flush()
sys.exit(subprocess.call(["bash", SH] + sys.argv[1:]))
