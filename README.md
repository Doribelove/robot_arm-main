# piper_robot_arm


## 启动realsense相机节点Start the camera node
  
  #### with ros2 run:
    ros2 run realsense2_camera realsense2_camera_node


# piper机械臂相关ros和驱动


###  寻找can模块

执行

```bash
bash find_all_can_port.sh
```

输入密码后，如果can模块插入了电脑，并被电脑检测到，输出类似如下：

```bash
Both ethtool and can-utils are installed.
Interface can0 is connected to USB port 3-1.4:1.0
```

如果有多个，输出类似如下：

```bash
Both ethtool and can-utils are installed.
Interface can0 is connected to USB port 3-1.4:1.0
Interface can1 is connected to USB port 3-1.1:1.0
```

有多少个can模块就会有多少行类似`Interface can1 is connected to USB port 3-1.1:1.0`的输出

其中`can1`是系统找到的can模块名字，`3-1.1:1.0`是该can模块所链接的usb端口

如果之前已经激活过can模块并其名为其它名字，这里假设名字为`can_piper`则输出如下

```bash
Both ethtool and can-utils are installed.
Interface can_piper is connected to USB port 3-1.4:1.0
Interface can0 is connected to USB port 3-1.1:1.0
```

如果没有检测到can模块，则只会输出如下：

```bash
Both ethtool and can-utils are installed.
```

### 2.2 激活单个can模块, **此处使用`can_activate.sh`脚本**

激活单个can模块的情况分两种，一种是电脑只链接了一个can模块，一种是多个can模块插入电脑但是只激活其中一个。

#### 2.2.1 pc只插入一个usb转can模块

直接执行

```bash
bash can_activate.sh can_piper 1000000 "1-1.3:1.0"
```

此处`can_piper`可以改为任意名字，`1000000`为波特率，使用机械臂的情况下，不可更改


解释：**3-1.4:1.0硬件编码的usb端口插入的can设备，名字被重命名为can_piper，设定波特率为1000000，并激活**

(3) 检查是否激活成功

执行`ifconfig`查看是否有`can_piper`，如果有则can模块设置成功


## 3 运行节点


```shell
cd ~/piper_ros
source install/setup.bash
```

### 3.1 单个机械臂

节点名`piper_single_ctrl`

param


启动控制节点，以下几种方式任选一种运行即可

```shell
# 启动节点
ros2 run piper piper_single_ctrl --ros-args -r joint_ctrl_single:=/joint_states -p can_port:=can_piper -p auto_enable:=true -p gripper_exist:=true -p gripper_val_mutiple:=2
# 也可以用launch节点
ros2 launch piper start_single_piper.launch.py can_port:=can_piper auto_enable:=true gripper_exist:=false gripper_val_mutiple:=2
```

`ros2 topic list`

```shell
/arm_status #机械臂状态，详见下文
/enable_flag #使能标志位，发送给节点，发送true用来使能
/end_pose #机械臂末端位姿状态反馈
/joint_states #订阅关节消息，给这个消息发送关节位置能控制机械臂运动
/joint_states_single #机械臂关节状态反馈
/pos_cmd #末端控制消息
```

发布关节消息

注意，机械臂会抬起，请确保机械臂工作范围内无障碍

机械臂会以默认速度的百分之10运动，夹爪力矩设定0.5N

速度范围限制为1-100,小于1时视为1

位置如下

```shell
ros2 topic pub /joint_states sensor_msgs/msg/JointState "{header: {stamp: {sec: 0, nanosec: 0}, frame_id: 'piper_single'}, name: ['joint1', 'joint2','joint3','joint4','joint5','joint6','joint7'], position: [0.2,0.2,-0.2,0.3,-0.2,0.5,0.01], velocity: [0,0,0,0,0,0,10], effort: [0,0,0,0,0,0,0.5]}"

```
# 启动mivii摄像头节点
```shell
cd /Main/MobiMind
source install/setup.bash
bash script/run_camera.sh

```

# 启动数据采集节点
```shell
cd /path/to/robot_arm-main
python3 collect_data_ros2_1126_down.py
python3 collect_data_ros2_1126_up.py
# --dataset_dir 存放的位置
# --max_timesteps 500 最大步
# --episode_idx 0 文件序号
# --frame_rate 采样频率
# 会默认存放在Elements这个硬盘里
```

## 单相机采集回归测试

在装有 ROS 2 Humble 的 Ubuntu 22.04 上，从项目根目录运行。测试在本机独立话题上发布合成关节状态、RGB 图像和 16 位深度图，无需连接相机或机械臂。

```bash
sudo apt-get install python3-venv ros-humble-cv-bridge ros-humble-rclpy ros-humble-sensor-msgs
python3 -m venv --system-site-packages /tmp/recorder-venv
/tmp/recorder-venv/bin/python -m pip install dm-env==2.0 h5py==3.11.0
source /opt/ros/humble/setup.bash
/tmp/recorder-venv/bin/python -u tests/integration/recorder_camera_gap.py
```

默认依次运行两个用例，也可以用 `--case rgb` 或 `--case delayed-depth` 单独运行。

- `rgb` 在两张彩色图之间暂停至少 1.3 秒，验证采集器遇到空队列后能恢复采集。
- `delayed-depth` 先送达第二张彩色图。同一采集时间戳的深度图会延迟至少 1.3 秒，直到采集器实际观察到彩色图已入队、深度队列仍为空。

两个用例都会用项目的保存函数写入临时 HDF5 文件并重新打开，核对两帧的数量、顺序以及像素值。深度用例还会核对 `[1001, 2002]` 按 `uint16` 保存。每个用例有独立的 20 秒超时。

# 部署代码

## 离线检查策略输入

在装有 NumPy 的 Python 环境中，从仓库根目录运行以下测试。测试使用模拟的 ROS 节点和策略服务，无需连接机械臂。

```bash
python -m unittest discover -s tests -p "test_live_observations.py" -v
```

测试用像素值不同的两帧 RGB 图像，核对策略收到的 `observation/image` 来自主相机、`observation/wrist_image` 来自腕部相机，同时检查七维关节状态和呼梯方向。上行与下行脚本分别发送 `UP` 和 `DOWN` 指令。

## 连接策略服务

机械臂通过策略服务执行电梯按钮操作。在部署了策略模型的服务器上，从策略项目目录启动服务。按所使用的模型调整配置。

```bash
python scripts/serve_policy.py --env THU_VLNA --port 6006 policy:default
```

在小车上启动摄像头节点和机械臂节点，然后使用自己的 SSH 连接信息建立端口转发。

```bash
ssh -p <SSH端口> -L 6006:localhost:6006 <用户名>@<服务器地址> -N
```

保持 SSH 连接，在小车上的另一个终端从本项目根目录启动控制程序。

```bash
python3 main_dns_1128_offset_from_real_up.py
```

实机控制默认要求最近 1 秒内收到关节反馈、主相机和腕部相机的数据。任一路超时，控制程序停止发送动作并退出。恢复输入后重新启动程序即可。如需调整时间上限，可在启动命令后加 `--max-observation-age 1.5`（单位为秒）。
