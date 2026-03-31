# Limo Deployment Guide

这份文档面向当前仓库 `navigation-memory`，用于把当前算法部署到松灵 Limo 小车上。

默认假设：

- 工作目录：`/home/whs/wanghaosen/code/navigation-memory`
- Conda 环境：`apexnav`
- 机器人里程计话题：`/odom`
- RGB 话题：`/camera/color/image_raw/compressed`
- 深度话题：`/camera/depth/image_raw/compressedDepth`

如果你的话题名不同，文末给了覆盖方式。

## 0. 首次准备

### 0.1 编译 ROS 工程

```bash
cd /home/whs/wanghaosen/code/navigation-memory
conda activate apexnav
catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3
```

### 0.2 确认模型权重存在

```bash
cd /home/whs/wanghaosen/code/navigation-memory
ls -lh yolo11n.pt yolov8s-world.pt data/groundingdino_swint_ogc.pth data/mobile_sam.pt
```

## 1. 推荐启动顺序

建议开 6 个终端，按下面顺序执行。

### 1.0 Limo 实机直接运行（可复制）

下面是当前推荐的最短可运行指令，直接按终端复制执行即可。

#### 终端 0（一次性，先编译）

```bash
cd /home/whs/wanghaosen/code/navigation-memory
source /home/whs/anaconda3/etc/profile.d/conda.sh
conda activate apexnav
catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3
```

#### 终端 1（GroundingDINO）

```bash
cd /home/whs/wanghaosen/code/navigation-memory
source /home/whs/anaconda3/etc/profile.d/conda.sh
conda activate apexnav
python -m vlm.detector.grounding_dino --port 12181
```

#### 终端 2（BLIP2 ITM）

```bash
cd /home/whs/wanghaosen/code/navigation-memory
source /home/whs/anaconda3/etc/profile.d/conda.sh
conda activate apexnav
python -m vlm.itm.blip2itm --port 12182
```

#### 终端 3（MobileSAM）

```bash
cd /home/whs/wanghaosen/code/navigation-memory
source /home/whs/anaconda3/etc/profile.d/conda.sh
conda activate apexnav
python -m vlm.segmentor.sam --port 12183
```

#### 终端 4（YOLO11）

```bash
cd /home/whs/wanghaosen/code/navigation-memory
source /home/whs/anaconda3/etc/profile.d/conda.sh
conda activate apexnav
python -m vlm.detector.yolov7 --port 12184
```

#### 终端 5（规划器 + FSE 实机模式）

```bash
cd /home/whs/wanghaosen/code/navigation-memory
source /home/whs/anaconda3/etc/profile.d/conda.sh
conda activate apexnav
source ./devel/setup.bash
roslaunch exploration_manager exploration_traj.launch use_fse_real_world:=true
```

#### 终端 6（Limo 桥接，示例目标：chair）

```bash
cd /home/whs/wanghaosen/code/navigation-memory
source /home/whs/anaconda3/etc/profile.d/conda.sh
conda activate apexnav
source ./devel/setup.bash
python ./real_world_test_example/real_world_test_limo.py chair
```

#### 终端 7（可选：RViz 实时可视化）

```bash
cd /home/whs/wanghaosen/code/navigation-memory
source ./devel/setup.bash && roslaunch exploration_manager rviz_traj.launch
```

#### 启动后快速确认（建议执行）

```bash
rostopic hz /habitat/plan_action
```

```bash
rostopic hz /habitat/state
```

```bash
rostopic hz /habitat/odom
```

### 终端 1：GroundingDINO / YOLO-World 服务

```bash
cd /home/whs/wanghaosen/code/navigation-memory
conda activate apexnav
python -m vlm.detector.grounding_dino --port 12181
```

### 终端 2：BLIP2 ITM 服务

```bash
cd /home/whs/wanghaosen/code/navigation-memory
conda activate apexnav
python -m vlm.itm.blip2itm --port 12182
```

### 终端 3：MobileSAM 服务

```bash
cd /home/whs/wanghaosen/code/navigation-memory
conda activate apexnav
python -m vlm.segmentor.sam --port 12183
```

### 终端 4：YOLO11 服务

```bash
cd /home/whs/wanghaosen/code/navigation-memory
conda activate apexnav
python -m vlm.detector.yolov7 --port 12184
```

### 终端 5：规划器与轨迹控制

如果你先用当前默认内参测试，直接运行：

```bash
cd /home/whs/wanghaosen/code/navigation-memory
conda activate apexnav
source ./devel/setup.bash
roslaunch exploration_manager exploration_traj.launch use_fse_real_world:=true
```

当前仓库默认已经写入 ApexNav 实机部署时记录的 Limo 深度相机内参：

- `fx = 478.223999`
- `fy = 478.223999`
- `cx = 326.556854`
- `cy = 197.689438`

这组值已经和当前设备实际输出的 `/camera/depth/camera_info` 对齐，可直接作为默认值使用。

当前默认还额外启用了低机位 Limo 的近距离防撞策略：

- FSE 前进步长默认降为 `0.12m`
- FSE 前进速度默认降为 `0.12m/s`
- 前向深度急停阈值默认设为 `0.45m`
- FSE 安全停靠半径默认增大到 `0.55m`
- 建图障碍高度下限默认降到 `0.10m`，用于纳入椅子腿等低矮结构

这组默认值就是为了避免“靠近椅子后只能看到局部，最后一步撞上去”的问题。

### 当前设备相机内参备忘

#### RGB 相机 `/camera/color/camera_info`

- `width = 640`
- `height = 480`
- `fx = 489.255249`
- `fy = 489.255249`
- `cx = 317.915100`
- `cy = 216.179108`

#### Depth 相机 `/camera/depth/camera_info`

- `width = 640`
- `height = 400`
- `fx = 478.223999`
- `fy = 478.223999`
- `cx = 326.556854`
- `cy = 197.689438`

说明：

- 当前规划/建图链默认使用的是深度相机内参。
- RGB 图像会在桥接节点中自动对齐到 depth 分辨率后再参与检测和点云投影。

所以通常不需要再手工传参。

如果以后你换了相机，才需要覆盖：

```bash
cd /home/whs/wanghaosen/code/navigation-memory
conda activate apexnav
source ./devel/setup.bash
roslaunch exploration_manager exploration_traj.launch cx:=326.556854 cy:=197.689438 fx:=478.223999 fy:=478.223999
```

### 终端 6：Limo 感知桥接与自动启动

下面命令中的 `chair` 是目标类别，可以替换成 `plant`、`toilet`、`couch` 等。

```bash
cd /home/whs/wanghaosen/code/navigation-memory
conda activate apexnav
source ./devel/setup.bash
python ./real_world_test_example/real_world_test_limo.py chair
```

## 2. 运行前快速检查

### 检查机器人话题是否存在

```bash
rostopic list | egrep "/odom|/cmd_vel|/camera/color/image_raw|/camera/depth/image_raw"
```

### 检查深度相机内参

```bash
rostopic echo -n 1 /camera/depth/camera_info
```

### 检查里程计是否在刷新

```bash
rostopic hz /odom
```

### 2.1 FSE 实机改造必须保留的话题清单（用于保持 RViz 实时可视化）

当你把实机链路改造成 FSE 时，下面这些话题名建议保持不变；如果必须改名，要同步改
`src/planner/exploration_manager/config/ApexNav_Traj.rviz` 对应订阅项，否则 RViz 会“看不到”。

#### A. RViz 核心状态与传感器话题（必须保留）

- `/habitat/odom`
- `/habitat/sensor_pose`
- `/habitat/camera_depth`
- `/habitat/camera_rgb`
- `/robot`
- `/detector/detect_img`

#### B. RViz 地图与点云话题（建议全部保留）

- `/grid_map/occupied`
- `/grid_map/occupied_inflate`
- `/grid_map/unknown`
- `/grid_map/free`
- `/grid_map/esdf`
- `/grid_map/value_map`
- `/grid_map/confidence_map`
- `/grid_map/depth_cloud`
- `/grid_map/filtered_depth_cloud`
- `/grid_map/occupancy_object`
- `/grid_map/all_object_cloud`
- `/grid_map/filtered_object_cloud`
- `/grid_map/over_depth_object_cloud`

#### C. FSE 控制闭环话题（改造时必须保留）

- `/habitat/plan_action`（FSE 输出离散动作）
- `/habitat/state`（动作执行完成反馈）
- `/ros/state`
- `/ros/expl_state`
- `/ros/expl_result`
- `/ros/verified_stop`

#### D. 一键检查命令

检查 A + B 话题是否都在：

```bash
rostopic list | egrep "/habitat/odom|/habitat/sensor_pose|/habitat/camera_depth|/habitat/camera_rgb|/robot|/detector/detect_img|/grid_map/occupied|/grid_map/occupied_inflate|/grid_map/unknown|/grid_map/free|/grid_map/esdf|/grid_map/value_map|/grid_map/confidence_map|/grid_map/depth_cloud|/grid_map/filtered_depth_cloud|/grid_map/occupancy_object|/grid_map/all_object_cloud|/grid_map/filtered_object_cloud|/grid_map/over_depth_object_cloud"
```

检查 FSE 闭环话题是否都在：

```bash
rostopic list | egrep "/habitat/plan_action|/habitat/state|/ros/state|/ros/expl_state|/ros/expl_result|/ros/verified_stop"
```

检查 FSE 动作闭环是否正在刷新（执行时应看到有频率）：

```bash
rostopic hz /habitat/plan_action
```

```bash
rostopic hz /habitat/state
```

检查关键实时刷新率：

```bash
rostopic hz /habitat/odom
```

```bash
rostopic hz /habitat/camera_depth
```

```bash
rostopic hz /grid_map/occupied
```

```bash
rostopic hz /detector/detect_img
```

## 3. 如果你的话题名不同

`real_world_test_limo.py` 支持用 ROS 参数覆盖话题。

例如：

```bash
cd /home/whs/wanghaosen/code/navigation-memory
conda activate apexnav
source ./devel/setup.bash
python ./real_world_test_example/real_world_test_limo.py chair \
  _rgb_topic:=/camera/color/image_raw/compressed \
  _depth_topic:=/camera/depth/image_raw/compressedDepth \
  _odom_topic:=/odom \
  _cmd_vel_topic:=/cmd_vel
```

如果你使用未压缩图像：

```bash
cd /home/whs/wanghaosen/code/navigation-memory
conda activate apexnav
source ./devel/setup.bash
python ./real_world_test_example/real_world_test_limo.py chair \
  _use_compressed_rgb:=false \
  _use_compressed_depth:=false \
  _rgb_topic:=/camera/color/image_raw \
  _depth_topic:=/camera/depth/image_raw
```

## 4. 如果你只想先验证桥接节点

先不开规划器，只运行桥接节点：

```bash
cd /home/whs/wanghaosen/code/navigation-memory
conda activate apexnav
source ./devel/setup.bash
python ./real_world_test_example/real_world_test_limo.py chair
```

然后另开终端检查桥接后的话题：

```bash
rostopic list | egrep "/habitat/camera_rgb|/habitat/camera_depth|/habitat/odom|/habitat/sensor_pose"
```

```bash
rostopic hz /habitat/camera_rgb
```

```bash
rostopic hz /habitat/camera_depth
```

## 5. 常见问题

### 5.1 `Waiting for target label on /detector/label`

说明桥接节点还没收到目标标签。正常情况下，`real_world_test_limo.py chair` 会自动发布 `chair`。

你也可以手动发：

```bash
rostopic pub -1 /detector/label std_msgs/String "data: 'chair'"
```

### 5.2 `No subscribers on /cmd_vel`

说明底盘控制节点还没准备好，先确认底盘驱动是否已经启动：

```bash
rostopic info /cmd_vel
```

### 5.3 机器人原地转圈但不前进

通常优先检查：

- `/odom` 是否正常
- 深度图是否正常
- 相机内参 `fx fy cx cy` 是否与真实设备一致
- `/habitat/camera_depth` 是否在持续发布

### 5.4 识别不到目标

先看四个模型服务是否都还活着，再检查：

```bash
rostopic hz /detector/clouds_with_scores
```

```bash
rostopic echo -n 1 /blip2/cosine_score
```

## 6. 一套最常用命令汇总

### 启动四个模型服务

```bash
cd /home/whs/wanghaosen/code/navigation-memory && conda activate apexnav && python -m vlm.detector.grounding_dino --port 12181
```

```bash
cd /home/whs/wanghaosen/code/navigation-memory && conda activate apexnav && python -m vlm.itm.blip2itm --port 12182
```

```bash
cd /home/whs/wanghaosen/code/navigation-memory && conda activate apexnav && python -m vlm.segmentor.sam --port 12183
```

```bash
cd /home/whs/wanghaosen/code/navigation-memory && conda activate apexnav && python -m vlm.detector.yolov7 --port 12184
```

### 启动规划器

```bash
cd /home/whs/wanghaosen/code/navigation-memory && conda activate apexnav && source ./devel/setup.bash && roslaunch exploration_manager exploration_traj.launch use_fse_real_world:=true
```

### 启动 Limo 桥接并指定目标

```bash
cd /home/whs/wanghaosen/code/navigation-memory && conda activate apexnav && source ./devel/setup.bash && python ./real_world_test_example/real_world_test_limo.py chair
```

## 7. 对应文件

- Limo 桥接脚本：[/home/whs/wanghaosen/code/navigation-memory/real_world_test_example/real_world_test_limo.py](/home/whs/wanghaosen/code/navigation-memory/real_world_test_example/real_world_test_limo.py)
- Limo 配置：[/home/whs/wanghaosen/code/navigation-memory/real_world_test_example/config/real_world_test_limo.yaml](/home/whs/wanghaosen/code/navigation-memory/real_world_test_example/config/real_world_test_limo.yaml)
- 实机 launch：[/home/whs/wanghaosen/code/navigation-memory/src/planner/exploration_manager/launch/exploration_traj.launch](/home/whs/wanghaosen/code/navigation-memory/src/planner/exploration_manager/launch/exploration_traj.launch)
