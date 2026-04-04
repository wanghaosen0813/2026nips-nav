# VERIFY → SUCCESS 低机位优化修改说明

## 修改日期
2026-04-03（初版）
2026-04-04（极度放宽版）

## 修改目的
解决 Limo 低机位相机（16cm 高度）在 VERIFY 状态下，近距离感知退化导致无法转换到 SUCCESS 状态的问题。

**问题表现**：小车到达目标附近后，左右摆动但就是不停止。

**根本原因**：近距离只能看到局部特征（椅子腿），导致验证窗口内的检测不稳定，无法满足原有的严格验证条件。

## 问题分析

### 根本原因
- **Limo 相机高度**: 0.16m（仅 16cm）
- **Habitat 仿真高度**: 0.88m（88cm）
- **高度差异**: 实机仅为仿真的 18%

### 感知退化链
```
远距离（1.0m）：✅ 看到完整目标，检测稳定
近距离（0.4m）：❌ 只看到局部特征（椅子腿），检测不稳定
```

### 两大硬门槛
1. **verify_target_hits_ >= 2**: 验证窗口内必须新增 2 次检测
2. **verify_itm_avg >= 0.12-0.28**: ITM 分数必须达到阈值

低机位近距离无法满足这两个条件，导致即使已经靠近目标（< 0.5m），仍然无法成功。

## 修改方案

### 核心思路
**信任远距离累积的强证据 + 近距离轻量确认**

### 修改位置
- **文件**: `src/planner/exploration_manager/src/exploration_fsm.cpp`
- **函数**: `executeVerifyState()`
- **行号**: 2269-2315（在原有验证逻辑之前插入）

### 新增验证路径（路径 0）

#### 版本 1（2026-04-03）- 初始放宽版本
**强历史证据条件**：
```cpp
target_observation_count >= 4      // 历史观测 >= 4 次
confidence >= 0.50                 // 历史置信度 >= 50%
consistency_score >= 0.30          // 一致性 >= 30%
itm_score_ema >= 0.10             // ITM 历史均值 >= 0.10
```

**轻量近距离确认条件**：
```cpp
verify_best_distance_ <= 0.50      // 距离 <= 0.5m
verify_target_hits_ >= 1           // 近距离至少看到 1 次
verify_itm_avg >= 0.08            // ITM >= 0.08
```

#### 版本 2（2026-04-04）- 极度放宽版本（当前版本）✅

**问题**：版本 1 仍然无法解决小车在目标附近左右摆动不停的问题。

**解决方案**：极度放宽所有阈值，近距离只看距离。

**强历史证据条件**（极度放宽）：
```cpp
target_observation_count >= 3      // 历史观测 >= 3 次（放宽：4→3）
confidence >= 0.35                 // 历史置信度 >= 35%（放宽：0.50→0.35）
consistency_score >= 0.20          // 一致性 >= 20%（放宽：0.30→0.20）
itm_score_ema >= 0.05             // ITM 历史均值 >= 0.05（放宽：0.10→0.05）
```

**近距离确认条件**（极度简化）：
```cpp
verify_best_distance_ <= 0.50      // 只要距离 <= 0.5m 即可
// 删除了 verify_target_hits_ >= 1
// 删除了 verify_itm_avg >= 0.08
```

**核心逻辑**：
```
如果（历史观测3次 && 置信度35% && 一致性20% && ITM 5%）
   && 距离 <= 0.5m
   → 直接 SUCCESS 停止！
```

## 执行逻辑

### 验证路径优先级
```
VERIFY 状态执行流程：
    ↓
【新增】路径 0：强历史 + 轻量确认？
    ├─ YES → SUCCESS ✅
    └─ NO ↓
【原有】路径 1：直接近距离验证停止？
    ├─ YES → SUCCESS ✅
    └─ NO ↓
【原有】路径 2：后期放松停止？
    ├─ YES → SUCCESS ✅
    └─ NO ↓
【原有】路径 3：恢复目标后期停止？
    ├─ YES → SUCCESS ✅
    └─ NO ↓
验证失败 → FAILOVER ❌
```

### 向后兼容性
- 新路径优先执行（最宽松）
- 如果新路径不满足，回退到原有 3 条路径
- 仿真环境不受影响（原路径仍然有效）

## 参数对比

| 条件 | 原路径 1 | 原路径 2 | 原路径 3 | 新路径 0 (v1) | **新路径 0 (v2)** ✅ |
|------|---------|---------|---------|--------------|-------------------|
| **距离** | <= 0.48m | < 0.8m | <= 0.47m | <= 0.50m | **<= 0.50m** |
| **验证窗口命中** | >= 2 | >= 2 | >= 2 | >= 1 | **不要求** ✅ |
| **ITM 分数** | >= 0.14 | >= 0.28 | >= 0.16 | >= 0.08 | **不要求** ✅ |
| **历史观测** | 间接 | >= 5 | >= 5 | >= 4 | **>= 3** ✅ |
| **历史置信度** | 间接 | >= 0.62 | >= 0.50 | >= 0.50 | **>= 0.35** ✅ |
| **历史 ITM** | - | - | - | >= 0.10 | **>= 0.05** ✅ |
| **一致性** | >= 0.42 | - | - | >= 0.30 | **>= 0.20** ✅ |

**降低幅度（v1 → v2）**：
- 历史观测：4 → 3（-25%）
- 历史置信度：0.50 → 0.35（-30%）
- 历史 ITM：0.10 → 0.05（-50%）
- 一致性：0.30 → 0.20（-33%）
- 验证窗口命中：1 → 0（完全删除）
- 验证 ITM：0.08 → 0（完全删除）

## 预期效果

### 版本 1（初始放宽）- 仍然失败
```
远距离累积（1.0-0.8m）：
  ✅ 观测 5 次
  ✅ 置信度 0.52
  ✅ 一致性 0.35
  ✅ ITM 均值 0.12
  
近距离（0.47m）：
  ⚠️ 验证窗口命中 1 次（满足 v1 要求）
  ❌ 验证 ITM 0.06（不满足 v1 的 0.08 要求）
  
结果：
  ❌ 仍然失败 → 小车继续左右摆动
```

### 版本 2（极度放宽）- 应该成功 ✅
```
远距离累积（1.0-0.8m）：
  ✅ 观测 4 次（满足 >= 3）
  ✅ 置信度 0.40（满足 >= 0.35）
  ✅ 一致性 0.25（满足 >= 0.20）
  ✅ ITM 均值 0.08（满足 >= 0.05）
  
近距离（0.48m）：
  ❌ 看不到目标（verify_hits=0）
  ❌ ITM 很低（0.03）
  
结果：
  ✅ 历史证据满足 + 距离满足
  ✅ SUCCESS 停止！不再摆动！
```

### 仿真场景（Habitat）
```
远距离（1.0m）：
  ✅ 累积观测 5 次
  ✅ 置信度 0.45
  
近距离（0.45m）：
  ✅ 验证窗口命中 3 次
  ✅ 验证 ITM 0.25
  
结果：
  ✅ 新路径 0 满足 → SUCCESS
  ✅ 原路径 1 也满足 → SUCCESS
  （两条路径都能成功，不影响仿真性能）
```

## 日志输出

### 成功时的日志
```
[VERIFY] Adaptive low-camera SUCCESS: hist_obs=5 conf=0.52 consistency=0.35 itm_ema=0.12 | verify_hits=1 verify_itm_avg=0.09 dist=0.47
[FSE] Transition: VERIFY -> SUCCESS (VERIFY adaptive low-camera: strong historical + light confirm)
```

### 如果新路径不满足，回退到原路径
```
[VERIFY] Window confirmed (dist=0.42 hits=3 itm_avg=0.25 best=0.42)
[VERIFY] Direct close verified stop triggered (dist=0.42 hits=3 obs=7 conf=0.55 itm_avg=0.25)
[FSE] Transition: VERIFY -> SUCCESS (VERIFY direct close verified stop)
```

## 安全性分析

### 版本 1（初始放宽）
**多重检查机制**：
1. ✅ 历史观测 >= 4 次
2. ✅ 历史置信度 >= 0.50
3. ✅ 历史 ITM >= 0.10
4. ✅ 一致性 >= 0.30
5. ✅ 近距离至少看到 1 次
6. ✅ 近距离 ITM >= 0.08
7. ✅ 距离 <= 0.50m

**误报风险**：⚠️ 中等

### 版本 2（极度放宽）- 当前版本
**多重检查机制**：
1. ✅ 历史观测 >= 3 次（降低）
2. ✅ 历史置信度 >= 0.35（降低）
3. ✅ 历史 ITM >= 0.05（降低）
4. ✅ 一致性 >= 0.20（降低）
5. ❌ 近距离检查完全删除
6. ✅ 距离 <= 0.50m

**误报风险**：⚠️⚠️ 较高

**风险说明**：
- 历史证据要求很低（3次观测、35%置信度）
- 近距离完全不验证（可能在看不到目标时也停止）
- 可能在相似物体前误停

**适用场景**：
- ✅ 低机位相机（< 0.3m）
- ✅ 近距离感知严重退化
- ✅ 宁可误停也不要一直摆动
- ⚠️ 需要接受一定的误报率

## 测试步骤

### 1. 编译代码
```bash
cd /home/whs/wanghaosen/code/navigation-memory
source /opt/ros/noetic/setup.bash
source /home/whs/anaconda3/etc/profile.d/conda.sh
conda activate apexnav
catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3
```

### 2. 启动 VLM 服务（4 个终端）
```bash
# 终端 1
python -m vlm.detector.grounding_dino --port 12181

# 终端 2
python -m vlm.itm.blip2itm --port 12182

# 终端 3
python -m vlm.segmentor.sam --port 12183

# 终端 4
python -m vlm.detector.yolov7 --port 12184
```

### 3. 启动规划器
```bash
# 终端 5
roslaunch exploration_manager exploration_traj.launch use_fse_real_world:=true
```

### 4. 启动 Limo 桥接
```bash
# 终端 6
python ./real_world_test_example/real_world_test_limo.py chair
```

### 5. 观察日志
查找以下关键日志：
- `[VERIFY] Adaptive low-camera SUCCESS` - 新路径成功
- `verify_hits=1` - 验证窗口命中次数
- `verify_itm_avg=0.0X` - 验证 ITM 分数
- `hist_obs=X conf=X.XX` - 历史证据

## 回滚方法

如果需要回滚到原始代码：

### 方法 1：使用备份
```bash
cp src/planner/exploration_manager/src/exploration_fsm.cpp.backup \
   src/planner/exploration_manager/src/exploration_fsm.cpp
catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3
```

### 方法 2：使用 git
```bash
git checkout HEAD -- src/planner/exploration_manager/src/exploration_fsm.cpp
catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3
```

## 进一步优化建议

### 如果误报率高（停在错误目标前）
可以适当提高历史证据要求：
```cpp
bool strong_historical_evidence =
    candidate->target_observation_count >= 4 &&      // 3 → 4
    candidate->confidence >= 0.40 &&                 // 0.35 → 0.40
    candidate->consistency_score >= 0.25 &&          // 0.20 → 0.25
    candidate->itm_score_ema >= 0.08;               // 0.05 → 0.08
```

### 如果成功率仍不够（仍然摆动不停）
可以进一步放宽历史证据：
```cpp
bool strong_historical_evidence =
    candidate->target_observation_count >= 2 &&      // 3 → 2
    candidate->confidence >= 0.30 &&                 // 0.35 → 0.30
    candidate->consistency_score >= 0.15 &&          // 0.20 → 0.15
    candidate->itm_score_ema >= 0.03;               // 0.05 → 0.03
```

### 如果需要恢复近距离验证
可以添加回轻量的近距离检查：
```cpp
bool light_verify_confirm =
    verify_best_distance_ <= 0.50 &&
    (verify_target_hits_ >= 1 || verify_itm_avg >= 0.05);  // 任一满足即可
```

## 相关文档
- [低机位相机VERIFY失败深度分析.md](./低机位相机VERIFY失败深度分析.md)
- [项目分析报告.md](./项目分析报告.md)
- [DEPLOY_LIMO.md](./real_world_test_example/DEPLOY_LIMO.md)

## 作者
- 修改人：Claude Opus 4.6
- 需求方：wanghaosen0813
- 日期：2026-04-03
