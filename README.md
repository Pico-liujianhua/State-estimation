# LegRA Studio

TRON1 / TRON2 数据采集与 TRON1 机身姿态预测工作台。支持只读 SDK 订阅、实时波形、静止标定、时间同步质量报告和 JSONL 回放。E10 使用 100 Hz 网格上连续 20 帧输入，预测 50 ms 后的机身姿态。

![工作台](LegRA-Studio/preview.png)

## Windows 快速开始

1. 在 Windows 10/11 x64 安装 python.org 版 Python 3.12 x64（含 py、pip、Tcl/Tk）、Microsoft VC++ x64 运行库和 .NET Framework 4.x。
2. 首次运行 setup.cmd。安装脚本从本机 Python 复制独立运行环境，联网安装依赖并编译启动程序。实机端依赖 LimX SDK 4.1.0，若 pip 无法获取，请使用厂商提供的 Windows x64 wheel 安装至 LegRA/runtime 后重新运行脚本。
3. 运行 LegRA-Studio.exe 查看内置记录和模型评估，或运行 LegRA-Field-Fixed.exe 进行采集。详细操作见 [Windows 使用说明](LegRA-Studio/Windows使用说明.md)。

## 复现

包含 6 条同步样本、5 折推理权重及 seed 11 对照数据。进入 LegRA-Studio 后执行以下命令。

~~~powershell
..\LegRA\runtime\python.exe -X utf8 studio\check.py
..\LegRA\runtime\python.exe -X utf8 studio\validate_stream.py
~~~

TRON2 仅支持采集。TRON1 实机四元数默认 wxyz。网格超过 10 ms 的沿用帧会单独标注，超过 25 ms 会重置窗口。静止标定结果不会自动扣除。评估参考为机载姿态。

本仓库不含本机运行环境、SDK 二进制、现场采集记录或标定文件。新增源文件时请检查 .gitignore 中的允许列表。
