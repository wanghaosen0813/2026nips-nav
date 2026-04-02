# VERIFY → SUCCESS 低机位优化修改说明

## 修改日期
2026-04-03

## 修改目的
解决 Limo 低机位相机（16cm 高度）在 VERIFY 状态下，近距离感知退化导致无法转换到 SUCCESS 状态的问题。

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

#### 强历史证据条件
```cpp
bool strong_historical_evidence =
    candidate->target_observation_count >= 4 &&      // 历史观测 >= 4 次
    candidate->confidence >= 0.50 &&                 // 历史置信度 >= 50%
    candidate->consistency_score >= 0.30 &&          // 一致性 >= 30%
    candidate->itm_score_ema >= 0.10;               // ITM 历史均值 >= 0.10
```

#### 轻量近距离确认条件
```cpp
bool light_verify_confirm =
    verify_best_distance_ <= 0.50 &&                 // 距离 <= 0.5m
    verify_target_hits_ >= 1 &&                      // 近距离至少看到 1 次
    verify_itm_avg >= 0.08;                         // ITM >= 0.08
```

#### 成功条件
```cpp
if (strong_historical_evidence && light_verify_confirm) {
    transitionExecutiveState(ExecutiveState::SUCCESS, 
        "VERIFY adaptive low-camera: strong historical + light confirm");
    return ACTION::STOP;
}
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

| 条件 | 原路径 1 | 原路径 2 | 原路径 3 | 新路径 0 |
|------|---------|---------|---------|---------|
| **距离** | <= 0.48m | < 0.8m | <= 0.47m | <= 0.50m |
| **验证窗口命中** | >= 2 | >= 2 | >= 2 | >= 1 ✅ |
| **ITM 分数** | >= 0.14 | >= 0.28 | >= 0.16 | >= 0.08 ✅ |
| **历史观测** | 间接 | >= 5 | >= 5 | >= 4 ✅ |
| **历史置信度** | 间接 | >= 0.62 | >= 0.50 | >= 0.50 ✅ |
| **历史 ITM** | - | - | - | >= 0.10 ✅ |
| **一致性** | >= 0.42 | - | - | >= 0.30 ✅ |

**降低幅度**：
- 验证窗口命中：2 → 1（-50%）
- ITM 分数：0.14 → 0.08（-43%）
- 历史观测：5 → 4（-20%）
- 一致性：0.42 → 0.30（-29%）

## 预期效果

### 低机位场景（Limo）
```
远距离累积（1.0-0.8m）：
  ✅ 观测 5 次
  ✅ 置信度 0.52
  ✅ 一致性 0.35
  ✅ ITM 均值 0.12
  
近距离（0.47m）：
  ⚠️ 验证窗口命中 1 次（原要求 2 次）
  ⚠️ 验证 ITM 0.09（原要求 0.14）
  
结果：
  ✅ 新路径 0 满足 → SUCCESS！
  （原路径 1/2/3 都不满足 → 会失败）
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

### 多重检查机制
新路径仍然要求：
1. ✅ 历史观测 >= 4 次（不是单次误检）
2. ✅ 历史置信度 >= 0.50（累积证据强）
3. ✅ 历史 ITM >= 0.10（语义匹配可接受）
4. ✅ 一致性 >= 0.30（观测稳定）
5. ✅ 近距离至少看到 1 次（不是完全盲目）
6. ✅ 近距离 ITM >= 0.08（基本语义确认）
7. ✅ 距离 <= 0.50m（确实靠近）

### 误报风险评估
| 维度 | 评估 | 说明 |
|------|------|------|
| **误报风险** | ⚠️ 中等 | 历史观测 4 次可能不够稳定 |
| **成功率提升** | ✅ 高 | 大幅降低门槛，低机位场景更容易成功 |
| **仿真影响** | ✅ 无 | 仿真场景仍能满足原路径 |
| **距离精度** | ✅ 好 | 0.5m 停止距离合理 |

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

### 如果误报率高
可以调整为更保守的参数：
```cpp
bool strong_historical_evidence =
    candidate->target_observation_count >= 5 &&      // 4 → 5
    candidate->confidence >= 0.55 &&                 // 0.50 → 0.55
    candidate->consistency_score >= 0.35 &&          // 0.30 → 0.35
    candidate->itm_score_ema >= 0.12;               // 0.10 → 0.12
```

### 如果成功率仍不够
可以进一步放宽：
```cpp
bool strong_historical_evidence =
    candidate->target_observation_count >= 3 &&      // 4 → 3
    candidate->confidence >= 0.45 &&                 // 0.50 → 0.45
    candidate->consistency_score >= 0.25 &&          // 0.30 → 0.25
    candidate->itm_score_ema >= 0.08;               // 0.10 → 0.08
```

## 相关文档
- [低机位相机VERIFY失败深度分析.md](./低机位相机VERIFY失败深度分析.md)
- [项目分析报告.md](./项目分析报告.md)
- [DEPLOY_LIMO.md](./real_world_test_example/DEPLOY_LIMO.md)

## 作者
- 修改人：Claude Opus 4.6
- 需求方：wanghaosen0813
- 日期：2026-04-03
