# LegRA Studio · E10 离线姿态预测工作台

针对有桌面的 Linux 主机。推荐 Ubuntu 22.04 / 24.04 x86_64，Python 3.10–3.13，带 venv。解压后进入 LegRA-Studio，运行 `bash launch.sh`。首次联网下载依赖，后续可离线启动。需要指定解释器时首次运行 `PYTHON=python3.12 bash launch.sh`。CPU 推理，无需 NVIDIA 显卡。若 Ubuntu 提示 xcb 插件缺少库，可安装 libxcb-cursor0、libxkbcommon-x11-0、libgl1 和中文字体 fonts-noto-cjk。

运行 `bash launch.sh --check` 可无显示器验证五折逐帧结果、六条记录的采集读写与界面操作。运行 `sha256sum -c SHA256SUMS` 验证解压文件。转移时直接复制原始压缩包，避免搬运已安装的 .venv。

启动后默认楼梯 2。定位到 76.00 秒，核对累计测地角 RMSE，姿态保持 1.1567°，角速度积分 0.3608°，LegRA 0.2294°。播放、倍速、拖动定位，点击顶部标签切换姿态、传感器和权重。采集仅用于截取回放，保存到 studio/captures，另有 CSV 导出。工作台使用六条同步缓存和模型重新计算预测。楼梯 1 为训练来源演示。包内 trace 文件仅保留用于自检的 seed 11 预测。未包含实机 SDK、Windows 端和原始 bag。
