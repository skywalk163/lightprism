#!/usr/bin/env python3
"""OpenI 训练任务的「启动文件」入口。

平台会把「启动文件」当 Python 脚本执行（`python <启动文件> <运行参数>`），
不接受 `bash xxx.sh` 这种写法。所以这里只做一件事：把 openi_job.sh 原样跑起来，
让命令行入口和 shell 入口行为完全一致（doctor → selfcheck → run，产物 upload 走 c2net）。

想换行为不用改这个文件，仍然用环境变量：
    LP_MODE=doctor|selfcheck|run|all   （默认 all）
    LP_PRESET / LP_EPOCHS / ...         （见 scripts/openi_job.sh 头部）
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
JOB = os.path.join(HERE, "openi_job.sh")
MODE = os.environ.get("LP_MODE", "all")

if not os.path.exists(JOB):
    sys.stderr.write("[entry] 找不到 %s —— 检查仓库挂载路径\n" % JOB)
    sys.exit(2)

cmd = ["bash", JOB, MODE] + sys.argv[1:]
sys.stderr.write("[entry] exec: %s (cwd=%s)\n" % (" ".join(cmd), os.getcwd()))
sys.stderr.flush()
sys.exit(subprocess.call(cmd))
