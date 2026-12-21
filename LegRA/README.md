# LegRA Field · TRON1 / TRON2

从软件目录双击 LegRA-Field-Fixed.exe。保留旁边的 LegRA 文件夹，内含 Python 3.12 和 LimX SDK 4.1.0。Start.cmd 和 Demo.cmd 也优先使用该环境。

首页为 TRON1 上楼样本的静态预览。本地演示播放同一份数据。实机采集时先选择 TRON1 或 TRON2，再按实验室配置输入 IP 并连接。示例地址不代表设备实际地址。机型由操作者指定，软件不自动识别硬件。切换前先保存并断开。实机采用只读订阅。

- 两张图分别切换 IMU、电机和遥控器信号。点击图例隐藏或恢复曲线，悬停查看通道名称。编号从 0 开始，每页最多六路。四元数沿用原始顺序。时间窗只影响显示。单位按常用 SI 约定标注，需结合实际固件核对。
- 双流正常后可录制。F1–F6 标记事件。默认保存到 records，文件名以机型开头，header 的 model 保存机型。回放优先采用文件机型，无标识的外部文件标记 UNKNOWN。回放结束后保留波形。
- 本地演示仅含六个关节角与两路轮速，没有力矩或遥控器数据。

[TRON1 官方示例](https://github.com/limxdynamics/limxsdk-lowlevel/blob/master/python3/examples/api/example_tron1.py) · [TRON2 官方示例](https://github.com/limxdynamics/limxsdk-lowlevel/blob/master/python3/examples/api/example_tron2.py)

## 实机

用 Windows 网络菜单连接机器人 Wi-Fi。按实验室配置确认 IP，10.192.1.2 仅为 SDK 示例。若存在多个网络接口，先核对 Windows 到该 IP 的路由。只在可信机器人网络允许本程序必要的防火墙通信。确认所选机型与设备一致且固件允许正常遥控期间读取低层数据。不要为采集切换控制模式。点“连接 Wi-Fi 机器人”，等待 IMU 和电机两路持续刷新。软件不发布控制指令，不需要服务器。遥控器为可选流。

选场景和目录，先静置试录 10 秒，停录后检查两路报文、电机数量与顺序、时间戳和四元数。F1–F6 与界面六个事件一一对应。采集时每秒刷新文件缓冲，断流期间保留录制任务，恢复后继续写入，无法补回丢失的网络包。切换源前先保存。停止边界以界面已处理的报文为准。双流正常仅表示两路最近 1 秒有消息，Hz 是软件接收频率。队列丢弃仅统计本机队列溢出，不能推断无线网络无丢包。

## 文件

每行一个 JSON 对象。header 记录场景和来源。imu 包含 gyro、acc、quat，motor 包含 q、dq、tau、motor_names，joy 包含 axes 和 buttons。stamp 保留 SDK 原值，rx_ns 为电脑系统时间，mono_ns 为本机单调时钟。保留 SDK 原始数组顺序，TRON1 默认 wxyz，不假设两端时钟同步。event 记录标记，summary 记录报文数和队列丢弃数。出现写盘问题请检查末行和磁盘空间。

TRON1 可启动独立 E10 预测窗口。静止标定与质量报告见 [Windows 使用说明](../LegRA-Studio/Windows使用说明.md)。官方示例 https://github.com/limxdynamics/limxsdk-lowlevel/blob/master/python3/examples/api/example_tron1.py
