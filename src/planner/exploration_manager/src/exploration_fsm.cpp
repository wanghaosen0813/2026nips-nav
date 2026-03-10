
#include <exploration_manager/exploration_manager.h>
#include <exploration_manager/exploration_fsm.h>
#include <exploration_manager/exploration_data.h>
#include <vis_utils/planning_visualization.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace apexnav_planner {
namespace {
inline int executiveStateToIdx(ExecutiveState state)
{
  return static_cast<int>(state);
}
}  // namespace

void ExplorationFSM::init(ros::NodeHandle& nh)
{
  nh_ = nh;
  fp_.reset(new FSMParam);
  fd_.reset(new FSMData);

  /* Initialize main modules */
  expl_manager_.reset(new ExplorationManager);
  expl_manager_->initialize(nh);
  visualization_.reset(new PlanningVisualization(nh));
  fp_->vis_scale_ = expl_manager_->sdf_map_->getResolution() * FSMConstants::VIS_SCALE_FACTOR;

  state_ = ROS_STATE::INIT;
  resetExecutiveMemory();
  loadExecutiveRosParams();

  /* ROS Timer */
  exec_timer_ = nh.createTimer(
      ros::Duration(FSMConstants::EXEC_TIMER_DURATION), &ExplorationFSM::FSMCallback, this);
  frontier_timer_ = nh.createTimer(ros::Duration(FSMConstants::FRONTIER_TIMER_DURATION),
      &ExplorationFSM::frontierCallback, this);

  /* ROS Subscriber */
  trigger_sub_ = nh.subscribe("/move_base_simple/goal", 10, &ExplorationFSM::triggerCallback, this);
  odom_sub_ = nh.subscribe("/odom_world", 10, &ExplorationFSM::odometryCallback, this);
  habitat_state_sub_ =
      nh.subscribe("/habitat/state", 10, &ExplorationFSM::habitatStateCallback, this);
  confidence_threshold_sub_ = node_.subscribe(
      "/detector/confidence_threshold", 10, &ExplorationFSM::confidenceThresholdCallback, this);
    itm_score_sub_ = nh.subscribe("/blip2/cosine_score", 10, &ExplorationFSM::itmScoreCallback, this);

  /* ROS Publisher */
  ros_state_pub_ = nh.advertise<std_msgs::Int32>("/ros/state", 10);
  expl_state_pub_ = nh.advertise<std_msgs::Int32>("/ros/expl_state", 10);
  action_pub_ = nh.advertise<std_msgs::Int32>("/habitat/plan_action", 10);
  expl_result_pub_ = nh.advertise<std_msgs::Int32>("/ros/expl_result", 10);
  robot_marker_pub_ = nh.advertise<visualization_msgs::Marker>("/robot", 10);
}

// FSM between ROS and Habitat for action planning and execution
void ExplorationFSM::FSMCallback(const ros::TimerEvent& e)
{
  exec_timer_.stop();
  std_msgs::Int32 ros_state_msg;
  ros_state_msg.data = state_;
  ros_state_pub_.publish(ros_state_msg);
  switch (state_) {
    case ROS_STATE::INIT: {
      // Wait for odometry and target confidence threshold
      if (!fd_->have_odom_ || !fd_->have_confidence_) {
        ROS_WARN_THROTTLE(1.0, "No odom || No target confidence threshold.");
        exec_timer_.start();
        return;
      }
      // Go to WAIT_TRIGGER when prerequisites are ready
      clearVisMarker();
      transitState(ROS_STATE::WAIT_TRIGGER, "FSM");
      break;
    }

    case ROS_STATE::WAIT_TRIGGER: {
      // Do nothing but wait for trigger
      ROS_WARN_THROTTLE(1.0, "Wait for trigger.");
      break;
    }

    case ROS_STATE::FINISH: {
      if (!fd_->have_finished_) {
        fd_->have_finished_ = true;
        clearVisMarker();
        std_msgs::Int32 action_msg;
        action_msg.data = ACTION::STOP;
        action_pub_.publish(action_msg);
      }
      ROS_WARN_THROTTLE(1.0, "Finish One Episode!!!");
      break;
    }

    case ROS_STATE::PLAN_ACTION: {
      // Initial action sequence: perform orientation calibration turns
      if (fd_->init_action_count_ < 1 + 12 + 1 + 12) {
        if (fd_->init_action_count_ < 1)
          fd_->newest_action_ = ACTION::TURN_DOWN;
        else if (fd_->init_action_count_ < 1 + 12)
          fd_->newest_action_ = ACTION::TURN_LEFT;
        else if (fd_->init_action_count_ < 1 + 12 + 1)
          fd_->newest_action_ = ACTION::TURN_UP;
        else
          fd_->newest_action_ = ACTION::TURN_LEFT;
        ROS_WARN("Init Mode Process -----> (%d/26)", fd_->init_action_count_);
        fd_->init_action_count_++;
        transitState(ROS_STATE::PUB_ACTION, "FSM");
        updateFrontierAndObject();
      }
      else {
        // Main planning phase: determine robot pose and call action planner
        fd_->start_pt_ = fd_->odom_pos_;
        fd_->start_yaw_(0) = fd_->odom_yaw_;

        auto t1 = ros::Time::now();
        fd_->final_result_ = callActionPlanner();
        double call_action_planner_time = (ros::Time::now() - t1).toSec();
        ROS_INFO_THROTTLE(
            10.0, "[Calculating Time] Planning process time = %.3f s", call_action_planner_time);

        std_msgs::Int32 expl_state_msg;
        expl_state_msg.data = fd_->final_result_;
        expl_state_pub_.publish(expl_state_msg);
        if (fd_->final_result_ == FINAL_RESULT::EXPLORE ||
            fd_->final_result_ == FINAL_RESULT::SEARCH_OBJECT)
          transitState(ROS_STATE::PUB_ACTION, "FSM");
        else
          transitState(ROS_STATE::FINISH, "FSM");
      }
      visualize();
      break;
    }

    case ROS_STATE::PUB_ACTION: {
      std_msgs::Int32 action_msg;
      action_msg.data = fd_->newest_action_;
      action_pub_.publish(action_msg);
      transitState(ROS_STATE::WAIT_ACTION_FINISH, "FSM");
      break;
    }

    case ROS_STATE::WAIT_ACTION_FINISH: {
      exec_timer_.start();
      break;
    }
  }
  exec_timer_.start();
}

void ExplorationFSM::resetExecutiveMemory()
{
  executive_state_ = ExecutiveState::SEARCH;
  executive_state_enter_time_ = ros::Time::now().toSec();
  executive_state_enter_step_ = 0;
  next_candidate_id_ = 0;
  suspect_candidate_id_ = -1;
  active_candidate_id_ = -1;
  verify_turn_count_ = 0;
  verify_detection_confirmed_ = false;
  current_subgoal_ = SubgoalDecision();
  object_memory_.clear();
  recently_visited_cells_.clear();
  failed_subgoals_.clear();
  spin_accumulator_ = 0.0;
  translation_accumulator_ = 0.0;
  subgoal_stall_count_ = 0;
  legacy_fallback_mode_ = true;
  approach_recovery_step_ = 0;
  approach_recovery_active_ = false;
  executive_failover_count_ = 0;
  frontier_change_flag_ = false;
  last_exec_time_ = -1.0;
  last_exec_yaw_ = 0.0;
  last_exec_pos_ = Vector2d::Zero();
  current_subgoal_start_time_ = -1.0;
  current_subgoal_start_pose_ = Vector2d::Zero();
  called_frontier_planner_ = false;

  episode_history_.reset();
  state_diag_.reset();
  state_diag_.state_entries[executiveStateToIdx(executive_state_)] = 1;
  adaptive_params_.params_computed = false;
  latest_itm_score_ = 0.0;
}

void ExplorationFSM::loadExecutiveRosParams()
{
  nh_.param("executive/itm_confirm_threshold", itm_confirm_threshold_, itm_confirm_threshold_);

  nh_.param("executive/search_force_suspect_step", adaptive_params_.search_force_suspect_step,
      adaptive_params_.search_force_suspect_step);
  nh_.param("executive/search_late_candidate_step", adaptive_params_.search_late_candidate_step,
      adaptive_params_.search_late_candidate_step);
  nh_.param("executive/approach_force_verify_step", adaptive_params_.approach_force_verify_step,
      adaptive_params_.approach_force_verify_step);
  nh_.param("executive/approach_verify_extra_radius", adaptive_params_.approach_verify_extra_radius,
      adaptive_params_.approach_verify_extra_radius);

  nh_.param("executive/search_stall_reselect_count", adaptive_params_.search_stall_reselect_count,
      adaptive_params_.search_stall_reselect_count);
  nh_.param("executive/search_stall_legacy_count", adaptive_params_.search_stall_legacy_count,
      adaptive_params_.search_stall_legacy_count);
  nh_.param("executive/approach_stall_trigger_count", adaptive_params_.approach_stall_trigger_count,
      adaptive_params_.approach_stall_trigger_count);
  nh_.param("executive/approach_recovery_clear_count", adaptive_params_.approach_recovery_clear_count,
      adaptive_params_.approach_recovery_clear_count);

  nh_.param("executive/verify_turn_limit", adaptive_params_.verify_turn_limit,
      adaptive_params_.verify_turn_limit);
  nh_.param("executive/verify_detect_delay", adaptive_params_.verify_detect_delay,
      adaptive_params_.verify_detect_delay);
  nh_.param("executive/verify_confirm_confidence", adaptive_params_.verify_confirm_confidence,
      adaptive_params_.verify_confirm_confidence);
  nh_.param("executive/verify_confirm_obs", adaptive_params_.verify_confirm_obs,
      adaptive_params_.verify_confirm_obs);
  nh_.param(
      "executive/verify_itm_gate_floor", adaptive_params_.verify_itm_gate_floor,
      adaptive_params_.verify_itm_gate_floor);

  nh_.param("executive/late_stop_min_step", adaptive_params_.late_stop_min_step,
      adaptive_params_.late_stop_min_step);
  nh_.param("executive/late_stop_extra_radius", adaptive_params_.late_stop_extra_radius,
      adaptive_params_.late_stop_extra_radius);
  nh_.param("executive/late_stop_confidence", adaptive_params_.late_stop_confidence,
      adaptive_params_.late_stop_confidence);
  nh_.param("executive/late_stop_obs", adaptive_params_.late_stop_obs,
      adaptive_params_.late_stop_obs);
  nh_.param("executive/late_stop_itm_margin", adaptive_params_.late_stop_itm_margin,
      adaptive_params_.late_stop_itm_margin);

  nh_.param("executive/state_diag_log_interval_steps", adaptive_params_.state_diag_log_interval_steps,
      adaptive_params_.state_diag_log_interval_steps);
  nh_.param("executive/state_diag_warn_state_steps", adaptive_params_.state_diag_warn_state_steps,
      adaptive_params_.state_diag_warn_state_steps);

  ROS_INFO("[Executive Params] itm_th=%.3f verify_turn=%d verify_conf=%.2f verify_obs=%d "
           "late_stop(step=%d, extra_r=%.2f, conf=%.2f, obs=%d, itm_margin=%.2f)",
      itm_confirm_threshold_, adaptive_params_.verify_turn_limit,
      adaptive_params_.verify_confirm_confidence, adaptive_params_.verify_confirm_obs,
      adaptive_params_.late_stop_min_step, adaptive_params_.late_stop_extra_radius,
      adaptive_params_.late_stop_confidence, adaptive_params_.late_stop_obs,
      adaptive_params_.late_stop_itm_margin);
  ROS_INFO("[Executive Params] search_force=%d search_late=%d search_stall=(%d,%d) "
           "approach_stall=%d approach_force_verify=%d approach_extra_r=%.2f",
      adaptive_params_.search_force_suspect_step, adaptive_params_.search_late_candidate_step,
      adaptive_params_.search_stall_reselect_count, adaptive_params_.search_stall_legacy_count,
      adaptive_params_.approach_stall_trigger_count, adaptive_params_.approach_force_verify_step,
      adaptive_params_.approach_verify_extra_radius);
}

void ExplorationFSM::computeAdaptiveParams()
{
  if (adaptive_params_.params_computed)
    return;

  // Extract scene features
  double resolution = expl_manager_->sdf_map_->getResolution();
  Vector2d bmin, bmax;
  expl_manager_->sdf_map_->getMapBoundary(bmin, bmax);
  double map_diagonal = (bmax - bmin).norm();

  adaptive_params_.resolution = resolution;
  adaptive_params_.map_diagonal = map_diagonal;

  // Stucking detection: based on resolution
  adaptive_params_.stucking_distance = std::max(0.03, std::min(0.08, resolution * 1.0));

  // Stucking count: based on map size (larger maps get more attempts)
  // Increased base values for complex scenes
  double size_factor = std::min(2.0, map_diagonal / 50.0);
  adaptive_params_.max_stucking_count = 30 + static_cast<int>(15 * size_factor);
  adaptive_params_.max_stucking_next_pos_count = 15 + static_cast<int>(8 * size_factor);

  // Navigation distances: scaled by map diagonal
  adaptive_params_.local_distance = std::max(0.5, std::min(1.5, map_diagonal / 100.0));
  adaptive_params_.force_dormant_distance = std::max(0.2, std::min(0.5, resolution * 7.0));

  // VERIFY radius: based on resolution
  adaptive_params_.verify_radius = std::max(0.5, std::min(1.2, resolution * 15.0));

  // Subgoal stall distance - reduced threshold for more tolerance
  adaptive_params_.subgoal_stall_distance = std::max(0.15, std::min(0.4, resolution * 5.0));

  // Time windows: based on map diagonal
  adaptive_params_.t_suspect = std::max(4.0, std::min(10.0, map_diagonal / 15.0));
  adaptive_params_.recent_detection_window = std::max(2.0, std::min(5.0, map_diagonal / 30.0));
  adaptive_params_.candidate_freshness = std::max(1.5, std::min(3.0, map_diagonal / 40.0));

  // A* search parameters: based on resolution
  adaptive_params_.astar_step = resolution;
  adaptive_params_.astar_tolerance = resolution * 0.2;

  // Candidate merge radius: based on resolution
  adaptive_params_.candidate_merge_radius = std::max(0.4, std::min(1.0, resolution * 12.0));

  // Confidence boost: based on detection statistics
  adaptive_params_.confidence_boost = 0.08;

  // Anti-spin threshold: larger maps tolerate more consecutive turns
  int spin_base = 4 + static_cast<int>(map_diagonal / 30.0);
  adaptive_params_.anti_spin_threshold = std::max(4, std::min(10, spin_base));

  // Legacy-to-executive transition: preserve stricter configured budgets instead of shrinking them.
  int exec_base = 15 + static_cast<int>(map_diagonal / 5.0);
  int adaptive_exec_base = std::max(15, std::min(50, exec_base));
  adaptive_params_.legacy_to_executive_steps =
      std::max(adaptive_params_.legacy_to_executive_steps, adaptive_exec_base);

  // Semantic weight: scale with map size (sparse scenes need less amplification)
  adaptive_params_.semantic_weight = std::max(20.0, std::min(80.0, map_diagonal * 1.0));

  adaptive_params_.params_computed = true;

  ROS_INFO("[Adaptive] resolution=%.3f, map_diagonal=%.2f", resolution, map_diagonal);
  ROS_INFO("[Adaptive] stucking_dist=%.3f, max_stucking_count=%d, max_stucking_next_pos=%d",
      adaptive_params_.stucking_distance, adaptive_params_.max_stucking_count,
      adaptive_params_.max_stucking_next_pos_count);
  ROS_INFO("[Adaptive] local_dist=%.2f, verify_radius=%.2f, subgoal_stall=%.2f",
      adaptive_params_.local_distance, adaptive_params_.verify_radius,
      adaptive_params_.subgoal_stall_distance);
  ROS_INFO("[Adaptive] t_suspect=%.1f, recent_window=%.1f, candidate_fresh=%.1f",
      adaptive_params_.t_suspect, adaptive_params_.recent_detection_window,
      adaptive_params_.candidate_freshness);
  ROS_INFO("[Adaptive] astar_step=%.3f, astar_tol=%.3f, merge_radius=%.2f",
      adaptive_params_.astar_step, adaptive_params_.astar_tolerance,
      adaptive_params_.candidate_merge_radius);
  ROS_INFO("[Adaptive] anti_spin=%d, legacy_to_exec=%d, semantic_weight=%.1f",
      adaptive_params_.anti_spin_threshold, adaptive_params_.legacy_to_executive_steps,
      adaptive_params_.semantic_weight);

  expl_manager_->semantic_weight_ = adaptive_params_.semantic_weight;
}

void ExplorationFSM::updateEpisodeHistory(const Vector2d& current_pos)
{
  if (episode_history_.step_count > 0) {
    double dist = (current_pos - episode_history_.last_position).norm();
    episode_history_.total_distance += dist;
  }
  episode_history_.last_position = current_pos;
  episode_history_.step_count++;

  if (adaptive_params_.params_computed && episode_history_.total_distance > 20.0) {
    int spin_base = 4 + static_cast<int>(adaptive_params_.map_diagonal / 30.0);
    adaptive_params_.anti_spin_threshold = std::max(4, std::min(10, spin_base + 2));
  }
}

void ExplorationFSM::logStateDurationDiagnostics(const string& tag) const
{
  ROS_INFO(
      "[EpisodeDiag][%s] total_steps=%d dist=%.2f escape=%d failover=%d "
      "SEARCH=%d/%d SUSPECT=%d/%d APPROACH=%d/%d VERIFY=%d/%d FAILOVER=%d/%d SUCCESS=%d/%d",
      tag.c_str(), episode_history_.step_count, episode_history_.total_distance,
      episode_history_.escape_attempts, executive_failover_count_,
      state_diag_.state_steps[0], state_diag_.state_entries[0],
      state_diag_.state_steps[1], state_diag_.state_entries[1],
      state_diag_.state_steps[2], state_diag_.state_entries[2],
      state_diag_.state_steps[3], state_diag_.state_entries[3],
      state_diag_.state_steps[4], state_diag_.state_entries[4],
      state_diag_.state_steps[5], state_diag_.state_entries[5]);
}

void ExplorationFSM::recordDetectionResult(bool success)
{
  if (!current_target_label_.empty()) {
    detection_stats_[current_target_label_].update(success);
    double threshold = detection_stats_[current_target_label_].adaptive_threshold;
    ROS_INFO("[DetectionStats] target=%s success=%d new_threshold=%.3f",
        current_target_label_.c_str(), success, threshold);
  }
}

void ExplorationFSM::transitionExecutiveState(ExecutiveState new_state, const string& reason)
{
  if (new_state == executive_state_)
    return;

  bool valid_transition = false;
  switch (executive_state_) {
    case ExecutiveState::SEARCH:
      valid_transition = (new_state == ExecutiveState::SUSPECT);
      break;
    case ExecutiveState::SUSPECT:
      valid_transition =
          (new_state == ExecutiveState::APPROACH || new_state == ExecutiveState::SEARCH);
      break;
    case ExecutiveState::APPROACH:
      valid_transition = (new_state == ExecutiveState::VERIFY || new_state == ExecutiveState::FAILOVER);
      break;
    case ExecutiveState::VERIFY:
      valid_transition = (new_state == ExecutiveState::SUCCESS || new_state == ExecutiveState::FAILOVER);
      break;
    case ExecutiveState::FAILOVER:
      valid_transition =
          (new_state == ExecutiveState::APPROACH || new_state == ExecutiveState::SEARCH);
      break;
    case ExecutiveState::SUCCESS:
      valid_transition = (new_state == ExecutiveState::SEARCH || new_state == ExecutiveState::FAILOVER);
      break;
  }
  ROS_ASSERT_MSG(valid_transition, "Invalid executive transition: %d -> %d",
      static_cast<int>(executive_state_), static_cast<int>(new_state));

  const int prev_idx = executiveStateToIdx(executive_state_);
  const int prev_steps = std::max(0, episode_history_.step_count - executive_state_enter_step_);
  if (prev_steps >= adaptive_params_.state_diag_warn_state_steps) {
    ROS_WARN("[ExecutiveDiag] prolonged state %d (%d steps) before transition: %s",
        prev_idx, prev_steps, reason.c_str());
  }

  ROS_INFO("[Executive] %s: %d -> %d", reason.c_str(), static_cast<int>(executive_state_),
      static_cast<int>(new_state));
  executive_state_ = new_state;
  executive_state_enter_time_ = ros::Time::now().toSec();
  executive_state_enter_step_ = episode_history_.step_count;
  const int new_idx = executiveStateToIdx(new_state);
  if (new_idx >= 0 && new_idx < 6)
    state_diag_.state_entries[new_idx]++;
  spin_accumulator_ = 0.0;
  translation_accumulator_ = 0.0;
  subgoal_stall_count_ = 0;
  current_subgoal_start_time_ = -1.0;
  current_subgoal_start_pose_ = Vector2d::Zero();
  if (new_state == ExecutiveState::FAILOVER) {
    executive_failover_count_++;
  }
  if (new_state == ExecutiveState::SUCCESS) {
    executive_failover_count_ = 0;
    legacy_fallback_mode_ = false;
  }

  if (new_state == ExecutiveState::SEARCH || new_state == ExecutiveState::SUSPECT) {
    active_candidate_id_ = -1;
  }
  if (new_state != ExecutiveState::APPROACH) {
    current_subgoal_ = SubgoalDecision();
  }
  if (new_state == ExecutiveState::SUSPECT)
    current_subgoal_ = SubgoalDecision();
  if (new_state == ExecutiveState::VERIFY) {
    verify_turn_count_ = 0;
    verify_detection_confirmed_ = false;
  }
  if (new_state != ExecutiveState::APPROACH) {
    approach_recovery_active_ = false;
    approach_recovery_step_ = 0;
  }
}

ObjectCandidate* ExplorationFSM::getCandidate(int id)
{
  for (auto& candidate : object_memory_) {
    if (candidate.id == id)
      return &candidate;
  }
  return nullptr;
}

const ObjectCandidate* ExplorationFSM::getCandidate(int id) const
{
  for (const auto& candidate : object_memory_) {
    if (candidate.id == id)
      return &candidate;
  }
  return nullptr;
}

void ExplorationFSM::updateExplorationMemory(
    double now, const Vector2d& current_pos, double current_yaw)
{
  Eigen::Vector2i idx;
  expl_manager_->sdf_map_->posToIndex(current_pos, idx);
  if (expl_manager_->sdf_map_->isInMap(idx)) {
    int adr = expl_manager_->sdf_map_->toAddress(idx);
    recently_visited_cells_[adr] = now;
  }

  if (last_exec_time_ > 0.0) {
    double dt = std::max(1e-3, now - last_exec_time_);
    double delta_yaw = current_yaw - last_exec_yaw_;
    wrapAngle(delta_yaw);
    double translation = (current_pos - last_exec_pos_).norm();
    translation_accumulator_ += translation;
    if (translation_accumulator_ >= 0.5) {
      spin_accumulator_ = 0.0;
      translation_accumulator_ = 0.0;
    }
    else if (translation < 0.05 && std::fabs(delta_yaw) > 1e-3) {
      spin_accumulator_ += dt;
    }

    if (translation < 0.05) {
      subgoal_stall_count_++;
    }
    else if (translation > 0.10) {
      subgoal_stall_count_ = 0;
    }
  }

  last_exec_time_ = now;
  last_exec_yaw_ = current_yaw;
  last_exec_pos_ = current_pos;
}

void ExplorationFSM::updateObjectMemory(double now)
{
  auto& averages = expl_manager_->ed_->object_averages_;
  auto& labels = expl_manager_->ed_->object_labels_;
  int num = std::min((int)averages.size(), (int)labels.size());

  int target_detections = 0;
  for (int i = 0; i < num; ++i) {
    const Vector2d& det_pos = averages[i];
    const bool is_target_detection = (labels[i] == 0);
    if (is_target_detection) target_detections++;
    const double confidence_gain =
        is_target_detection ? ExecutiveConstants::ALPHA : ExecutiveConstants::ALPHA * 0.05;
    int matched_idx = -1;
    double best_dist = adaptive_params_.candidate_merge_radius;
    for (int j = 0; j < (int)object_memory_.size(); ++j) {
      double dist = (object_memory_[j].position - det_pos).norm();
      if (dist <= best_dist) {
        best_dist = dist;
        matched_idx = j;
      }
    }

    if (matched_idx >= 0) {
      auto& candidate = object_memory_[matched_idx];
      candidate.position = 0.7 * candidate.position + 0.3 * det_pos;
      if (is_target_detection) {
        candidate.target_observation_count++;
        candidate.confidence = std::min(1.0, candidate.confidence + confidence_gain);
        ROS_WARN_THROTTLE(1.0, "[ObjMem] Updated target candidate id=%d conf=%.2f obs=%d age=%.2f",
            candidate.id, candidate.confidence, candidate.target_observation_count, now - candidate.last_seen_time);
      }
      else {
        candidate.non_target_observation_count++;
        if (candidate.target_observation_count > 0)
          candidate.confidence = std::min(1.0, candidate.confidence + confidence_gain);
        else
          candidate.confidence = std::min(0.18, candidate.confidence + confidence_gain);
      }
      candidate.last_seen_time = now;
    }
    else {
      ObjectCandidate candidate;
      candidate.id = next_candidate_id_++;
      candidate.position = det_pos;
      candidate.confidence = confidence_gain;
      candidate.first_seen_time = now;
      candidate.last_seen_time = now;
      if (is_target_detection) {
        candidate.target_observation_count = 1;
        ROS_WARN("[ObjMem] New target candidate id=%d at (%.2f, %.2f)", candidate.id, det_pos.x(), det_pos.y());
      }
      else
        candidate.non_target_observation_count = 1;
      object_memory_.push_back(candidate);
    }
  }
}

double ExplorationFSM::computeRevisitPenalty(const Vector2d& pos, double now) const
{
  Eigen::Vector2i idx;
  expl_manager_->sdf_map_->posToIndex(pos, idx);
  if (!expl_manager_->sdf_map_->isInMap(idx))
    return 0.0;
  int adr = expl_manager_->sdf_map_->toAddress(idx);
  auto iter = recently_visited_cells_.find(adr);
  if (iter == recently_visited_cells_.end())
    return 0.0;
  double dt = std::max(0.0, now - iter->second);
  return ExecutiveConstants::REVISIT_PENALTY_K *
         std::exp(-dt / ExecutiveConstants::REVISIT_PENALTY_TAU);
}

double ExplorationFSM::computeFailurePenalty(const Vector2d& pos) const
{
  Eigen::Vector2i idx;
  expl_manager_->sdf_map_->posToIndex(pos, idx);
  if (!expl_manager_->sdf_map_->isInMap(idx))
    return 0.0;

  double penalty = 0.0;
  for (int dx = -1; dx <= 1; ++dx) {
    for (int dy = -1; dy <= 1; ++dy) {
      Eigen::Vector2i nbr = idx + Eigen::Vector2i(dx, dy);
      if (!expl_manager_->sdf_map_->isInMap(nbr))
        continue;
      int adr = expl_manager_->sdf_map_->toAddress(nbr);
      auto iter = failed_subgoals_.find(adr);
      if (iter != failed_subgoals_.end())
        penalty = std::max(penalty, iter->second);
    }
  }
  return penalty;
}

void ExplorationFSM::addFailedSubgoalPenalty(const Vector2d& pos)
{
  Eigen::Vector2i idx;
  expl_manager_->sdf_map_->posToIndex(pos, idx);
  if (!expl_manager_->sdf_map_->isInMap(idx))
    return;
  int adr = expl_manager_->sdf_map_->toAddress(idx);
  failed_subgoals_[adr] += ExecutiveConstants::FAILURE_PENALTY_INC;
}

int ExplorationFSM::selectBestCandidate(double now, bool allow_visited) const
{
  int best_id = -1;
  double best_priority = -std::numeric_limits<double>::max();
  for (const auto& candidate : object_memory_) {
    if (candidate.failed)
      continue;
    if (!allow_visited && candidate.visited)
      continue;
    if (candidate.target_observation_count <= 0)
      continue;

    double obs_bonus = 0.05 * std::min(5, candidate.target_observation_count);
    double priority = candidate.confidence - candidate.negative_evidence + obs_bonus -
                      computeRevisitPenalty(candidate.position, now) -
                      computeFailurePenalty(candidate.position);
    if (priority > best_priority) {
      best_priority = priority;
      best_id = candidate.id;
    }
  }
  if (best_id >= 0) {
    const auto* candidate = getCandidate(best_id);
    ROS_ASSERT_MSG(candidate != nullptr && !candidate->failed,
        "Failed candidate selected in executive layer");
  }
  return best_id;
}

bool ExplorationFSM::hasRecentDetection(int candidate_id, double now) const
{
  const ObjectCandidate* candidate = getCandidate(candidate_id);
  if (candidate == nullptr)
    return false;
  if (candidate->target_observation_count < 1)
    return false;

  double conf_threshold = adaptive_params_.confidence_threshold;
  if (!current_target_label_.empty()) {
    auto it = detection_stats_.find(current_target_label_);
    if (it != detection_stats_.end()) {
      conf_threshold = it->second.adaptive_threshold;
    }
  }

  double dynamic_window = adaptive_params_.recent_detection_window + 
                          episode_history_.total_distance / 100.0;
  return (now - candidate->last_seen_time) <= dynamic_window && candidate->confidence >= conf_threshold;
}

bool ExplorationFSM::findApproachSubgoal(
    int candidate_id, const Vector2d& current_pos, SubgoalDecision& decision) const
{
  const ObjectCandidate* candidate = getCandidate(candidate_id);
  if (candidate == nullptr)
    return false;

  vector<Vector2d> best_path;
  Vector2d best_pos = candidate->position;
  double best_len = std::numeric_limits<double>::max();
  auto* path_finder = expl_manager_->path_finder_.get();
  path_finder->reset();
  const double astar_step = adaptive_params_.astar_step;
  const double astar_tol = adaptive_params_.astar_tolerance;
  if (path_finder->astarSearch(current_pos, candidate->position, astar_step, astar_tol) == Astar2D::REACH_END) {
    best_path = path_finder->getPath();
    best_len = Astar2D::pathLength(best_path);
  }

  const vector<double> radii = { 0.30, 0.50, 0.70, 0.90 };
  const vector<double> angles = { 0.0, M_PI / 6.0, -M_PI / 6.0, M_PI / 3.0, -M_PI / 3.0,
    M_PI / 2.0, -M_PI / 2.0, 2.0 * M_PI / 3.0, -2.0 * M_PI / 3.0, M_PI };
  for (double radius : radii) {
    for (double angle : angles) {
      Vector2d view_pos = candidate->position + Vector2d(std::cos(angle), std::sin(angle)) * radius;
      if (!expl_manager_->sdf_map_->isInMap(view_pos))
        continue;
      if (expl_manager_->sdf_map_->getInflateOccupancy(view_pos) == 1)
        continue;
      path_finder->reset();
      if (path_finder->astarSearch(current_pos, view_pos, astar_step, astar_tol) != Astar2D::REACH_END)
        continue;
      vector<Vector2d> path = path_finder->getPath();
      double path_len = Astar2D::pathLength(path);
      if (path_len < best_len) {
        best_len = path_len;
        best_pos = view_pos;
        best_path = path;
      }
    }
  }

  if (best_path.empty())
    return false;

  decision.type = SubgoalType::CANDIDATE;
  decision.candidate_id = candidate_id;
  decision.position = best_pos;
  decision.path = best_path;
  decision.valid = true;
  return true;
}

bool ExplorationFSM::findFrontierSubgoal(
    const Vector2d& current_pos, double now, SubgoalDecision& decision, double min_distance)
{
  called_frontier_planner_ = true;
  auto& frontier_averages = expl_manager_->ed_->frontier_averages_;
  auto& frontiers = expl_manager_->ed_->frontiers_;
  if (frontier_averages.empty())
    return false;

  auto* path_finder = expl_manager_->path_finder_.get();
  double best_score = -std::numeric_limits<double>::max();
  double best_len = std::numeric_limits<double>::max();
  Vector2d best_pos = Vector2d::Zero();
  vector<Vector2d> best_path;
  const double astar_step = adaptive_params_.astar_step;
  const double astar_tol = adaptive_params_.astar_tolerance;

  int num = std::min((int)frontier_averages.size(), (int)frontiers.size());
  for (int i = 0; i < num; ++i) {
    const Vector2d& frontier_pos = frontier_averages[i];
    path_finder->reset();
    if (path_finder->astarSearch(current_pos, frontier_pos, astar_step, astar_tol) != Astar2D::REACH_END)
      continue;
    vector<Vector2d> path = path_finder->getPath();
    if (path.empty())
      continue;
    double path_len = Astar2D::pathLength(path);
    if (path_len + 1e-6 < min_distance)
      continue;
    double info_gain = static_cast<double>(frontiers[i].size());
    double efficiency = info_gain / (path_len + 1.0);
    double semantic_value = expl_manager_->sdf_map_->value_map_->getValue(frontier_pos);
    double semantic_bonus = semantic_value * adaptive_params_.semantic_weight;
    double revisit_pen = computeRevisitPenalty(frontier_pos, now);
    double failure_pen = computeFailurePenalty(frontier_pos);
    double score = efficiency + semantic_bonus - revisit_pen - failure_pen;
    ROS_INFO_THROTTLE(2.0, "[ExecFrontier] i=%d pos=(%.2f,%.2f) path=%.2f gain=%.0f eff=%.3f sem=%.3f rev=%.3f fail=%.3f score=%.3f",
        i, frontier_pos(0), frontier_pos(1), path_len, info_gain, efficiency, semantic_bonus, revisit_pen, failure_pen, score);
    if (score > best_score || (std::fabs(score - best_score) < 1e-6 && path_len < best_len)) {
      best_score = score;
      best_len = path_len;
      best_pos = frontier_pos;
      best_path = path;
    }
  }

  if (best_path.empty())
    return false;

  ROS_WARN_THROTTLE(2.0, "[ExecFrontier] BEST pos=(%.2f,%.2f) score=%.3f out of %d frontiers",
      best_pos(0), best_pos(1), best_score, num);

  decision.type = SubgoalType::FRONTIER;
  decision.candidate_id = -1;
  decision.position = best_pos;
  decision.path = best_path;
  decision.valid = true;
  return true;
}

bool ExplorationFSM::findTranslationSubgoal(
    const Vector2d& current_pos, double current_yaw, SubgoalDecision& decision) const
{
  auto* path_finder = expl_manager_->path_finder_.get();
  const vector<double> distances = { ExecutiveConstants::MIN_TRANSLATION, 0.8, 1.0, 1.2 };
  const vector<double> yaw_offsets = { 0.0, M_PI / 6.0, -M_PI / 6.0, M_PI / 3.0, -M_PI / 3.0,
    M_PI / 2.0, -M_PI / 2.0, 2.0 * M_PI / 3.0, -2.0 * M_PI / 3.0, M_PI };
  const double astar_step = adaptive_params_.astar_step;
  const double astar_tol = adaptive_params_.astar_tolerance;

  for (double dist : distances) {
    for (double yaw_offset : yaw_offsets) {
      double heading = current_yaw + yaw_offset;
      Vector2d target = current_pos + Vector2d(std::cos(heading), std::sin(heading)) * dist;
      if (!expl_manager_->sdf_map_->isInMap(target))
        continue;
      if (expl_manager_->sdf_map_->getInflateOccupancy(target) == 1)
        continue;
      path_finder->reset();
      if (path_finder->astarSearch(current_pos, target, astar_step, astar_tol) != Astar2D::REACH_END)
        continue;
      decision.type = SubgoalType::FRONTIER;
      decision.candidate_id = -1;
      decision.position = target;
      decision.path = path_finder->getPath();
      decision.valid = !decision.path.empty();
      if (decision.valid)
        return true;
    }
  }
  return false;
}

bool ExplorationFSM::commitmentSatisfied(double now, const Vector2d& current_pos) const
{
  if (current_subgoal_start_time_ < 0.0)
    return true;
  if ((now - current_subgoal_start_time_) >= ExecutiveConstants::T_COMMIT)
    return true;
  if ((current_pos - current_subgoal_start_pose_).norm() >= ExecutiveConstants::D_COMMIT)
    return true;
  return false;
}

void ExplorationFSM::startCommitment(
    double now, const Vector2d& current_pos, const SubgoalDecision& subgoal)
{
  current_subgoal_ = subgoal;
  current_subgoal_start_time_ = now;
  current_subgoal_start_pose_ = current_pos;
  subgoal_stall_count_ = 0;
}

double ExplorationFSM::distanceToSubgoal(
    const SubgoalDecision& subgoal, const Vector2d& current_pos) const
{
  if (!subgoal.valid)
    return std::numeric_limits<double>::max();
  return (subgoal.position - current_pos).norm();
}

int ExplorationFSM::planActionFromSubgoal(
    const SubgoalDecision& subgoal, const Vector2d& current_pos, double current_yaw)
{
  if (!subgoal.valid || subgoal.path.empty())
    return ACTION::STOP;
  return planNextBestAction(current_pos, current_yaw, subgoal.path);
}

int ExplorationFSM::callLegacyPlannerStep(
    double now, const Vector2d& current_pos, double current_yaw, int& final_res)
{
  (void)now;
  Vector2d last_pos(fd_->last_start_pos_(0), fd_->last_start_pos_(1));

  computeAdaptiveParams();
  updateEpisodeHistory(current_pos);

  const double stucking_distance = adaptive_params_.stucking_distance;

  int last_action = fd_->newest_action_;
  if (!fd_->escape_stucking_flag_ && (current_pos - last_pos).norm() < stucking_distance &&
      last_action == ACTION::MOVE_FORWARD) {
    bool past_stucking_flag = false;
    for (auto stucking_point : fd_->stucking_points_) {
      Vector2d stucking_pos = Vector2d(stucking_point(0), stucking_point(1));
      double stucking_yaw = stucking_point(2);
      if ((stucking_pos - current_pos).norm() < stucking_distance &&
          std::fabs(stucking_yaw - current_yaw) < FSMConstants::ACTION_ANGLE) {
        past_stucking_flag = true;
        break;
      }
    }
    if (!past_stucking_flag) {
      fd_->escape_stucking_flag_ = true;
      fd_->escape_stucking_count_ = 0;
      fd_->escape_stucking_pos_ = current_pos;
      fd_->escape_stucking_yaw_ = current_yaw;
    }
  }

  if (fd_->escape_stucking_flag_ && (current_pos - last_pos).norm() >= stucking_distance) {
    fd_->escape_stucking_flag_ = false;
  }

  if (fd_->escape_stucking_flag_) {
    bool use_aggressive_escape = (episode_history_.escape_attempts > 2);

    if (use_aggressive_escape) {
      if (fd_->escape_stucking_count_ == 0)
        fd_->newest_action_ = ACTION::TURN_RIGHT;
      else if (fd_->escape_stucking_count_ == 1)
        fd_->newest_action_ = ACTION::TURN_RIGHT;
      else if (fd_->escape_stucking_count_ == 2)
        fd_->newest_action_ = ACTION::MOVE_FORWARD;
      else if (fd_->escape_stucking_count_ == 3)
        fd_->newest_action_ = ACTION::TURN_LEFT;
      else if (fd_->escape_stucking_count_ == 4)
        fd_->newest_action_ = ACTION::TURN_LEFT;
      else if (fd_->escape_stucking_count_ == 5)
        fd_->newest_action_ = ACTION::TURN_LEFT;
      else if (fd_->escape_stucking_count_ == 6)
        fd_->newest_action_ = ACTION::MOVE_FORWARD;
      else if (fd_->escape_stucking_count_ == 7)
        fd_->newest_action_ = ACTION::MOVE_FORWARD;
    } else {
      if (fd_->escape_stucking_count_ == 0)
        fd_->newest_action_ = ACTION::TURN_RIGHT;
      else if (fd_->escape_stucking_count_ == 1)
        fd_->newest_action_ = ACTION::MOVE_FORWARD;
      else if (fd_->escape_stucking_count_ == 2)
        fd_->newest_action_ = ACTION::TURN_RIGHT;
      else if (fd_->escape_stucking_count_ == 3)
        fd_->newest_action_ = ACTION::MOVE_FORWARD;
      else if (fd_->escape_stucking_count_ == 4)
        fd_->newest_action_ = ACTION::TURN_LEFT;
      else if (fd_->escape_stucking_count_ == 5)
        fd_->newest_action_ = ACTION::TURN_LEFT;
      else if (fd_->escape_stucking_count_ == 6)
        fd_->newest_action_ = ACTION::TURN_LEFT;
      else if (fd_->escape_stucking_count_ == 7)
        fd_->newest_action_ = ACTION::MOVE_FORWARD;
      else if (fd_->escape_stucking_count_ == 8)
        fd_->newest_action_ = ACTION::TURN_LEFT;
      else if (fd_->escape_stucking_count_ == 9)
        fd_->newest_action_ = ACTION::MOVE_FORWARD;
    }

    int max_escape_count = use_aggressive_escape ? 8 : 10;
    if (fd_->escape_stucking_count_ >= max_escape_count) {
      fd_->escape_stucking_flag_ = false;
      expl_manager_->sdf_map_->setForceOccGrid(current_pos);
      double forward_distance = FSMConstants::FORWARD_DISTANCE;
      Eigen::Vector2d forward_pos = fd_->escape_stucking_pos_;
      forward_pos(0) += forward_distance * cos(fd_->escape_stucking_yaw_);
      forward_pos(1) += forward_distance * sin(fd_->escape_stucking_yaw_);
      expl_manager_->sdf_map_->setForceOccGrid(forward_pos);
      forward_distance = FSMConstants::FORWARD_DISTANCE * 2.0;
      forward_pos = fd_->escape_stucking_pos_;
      forward_pos(0) += forward_distance * cos(fd_->escape_stucking_yaw_);
      forward_pos(1) += forward_distance * sin(fd_->escape_stucking_yaw_);
      expl_manager_->sdf_map_->setForceOccGrid(forward_pos);
      fd_->dormant_frontier_flag_ = true;
      Vector3d stucking_point(
          fd_->escape_stucking_pos_(0), fd_->escape_stucking_pos_(1), fd_->escape_stucking_yaw_);
      fd_->stucking_points_.push_back(stucking_point);
    }

    if (fd_->escape_stucking_flag_) {
      fd_->escape_stucking_count_++;
      final_res = fd_->final_result_;
      return fd_->newest_action_;
    }
  }

  vector<Vector2d> last_next_best_path = expl_manager_->ed_->next_best_path_;
  Vector2d last_next_pos = expl_manager_->ed_->next_pos_;
  if (fd_->dormant_frontier_flag_) {
    fd_->replan_flag_ = true;
    fd_->dormant_frontier_flag_ = false;
    episode_history_.frontier_switches++;
  }
  else if (fd_->final_result_ == FINAL_RESULT::EXPLORE && !frontier_change_flag_) {
    fd_->replan_flag_ = false;
  }
  else if (frontier_change_flag_) {
    episode_history_.frontier_switches++;
  }

  int expl_res = expl_manager_->planNextBestPoint(fd_->start_pt_, fd_->start_yaw_(0));
  if (expl_res != EXPL_RESULT::EXPLORATION) {
    fd_->replan_flag_ = true;
  }
  if (expl_res == EXPL_RESULT::EXPLORATION && !fd_->replan_flag_) {
    expl_manager_->ed_->next_best_path_ = last_next_best_path;
    expl_manager_->ed_->next_pos_ = last_next_pos;
    fd_->replan_flag_ = true;
  }

  if (expl_res == EXPL_RESULT::EXPLORATION)
    final_res = FINAL_RESULT::EXPLORE;
  else if (expl_res == EXPL_RESULT::NO_COVERABLE_FRONTIER ||
           expl_res == EXPL_RESULT::NO_PASSABLE_FRONTIER)
    final_res = FINAL_RESULT::NO_FRONTIER;
  else
    final_res = FINAL_RESULT::SEARCH_OBJECT;

  if (final_res == FINAL_RESULT::NO_FRONTIER || expl_manager_->ed_->next_best_path_.empty()) {
    return ACTION::STOP;
  }

  Eigen::Vector2d end_pos = expl_manager_->ed_->next_pos_;
  Eigen::Vector2d last_end_pos = fd_->last_next_pos_;
  fd_->last_next_pos_ = end_pos;
  double min_dist = (current_pos - end_pos).norm();

  if (final_res == FINAL_RESULT::EXPLORE) {
    if (min_dist < adaptive_params_.force_dormant_distance) {
      expl_manager_->frontier_map2d_->setForceDormantFrontier(end_pos);
      fd_->dormant_frontier_flag_ = true;
    }

    if ((end_pos - last_end_pos).norm() < 1e-3 &&
        (current_pos - last_pos).norm() < stucking_distance) {
      fd_->stucking_next_pos_count_++;
    }
    else {
      fd_->stucking_next_pos_count_ = 0;
    }

    if (fd_->stucking_next_pos_count_ >= adaptive_params_.max_stucking_next_pos_count) {
      fd_->stucking_action_count_ = 0;
      fd_->stucking_next_pos_count_ = 0;
      expl_manager_->frontier_map2d_->setForceDormantFrontier(end_pos);
      fd_->dormant_frontier_flag_ = true;
    }
  }

  if ((current_pos - last_pos).norm() < stucking_distance) {
    fd_->stucking_action_count_++;
  }
  else {
    fd_->stucking_action_count_ = 0;
  }

  if (fd_->stucking_action_count_ >= adaptive_params_.max_stucking_count) {
    episode_history_.escape_attempts++;
    ROS_WARN("[Adaptive] STUCKING detected after %d actions (threshold=%d, escape_attempts=%d)",
        fd_->stucking_action_count_, adaptive_params_.max_stucking_count, episode_history_.escape_attempts);
    
    // Allow up to 5 escape attempts before giving up
    if (episode_history_.escape_attempts < 5) {
      fd_->stucking_action_count_ = 0;
      fd_->stucking_next_pos_count_ = 0;
      // Random escape action: alternate between turn and move
      int escape_action = (episode_history_.escape_attempts % 2 == 0) ? ACTION::TURN_LEFT : ACTION::TURN_RIGHT;
      if (episode_history_.escape_attempts >= 3) {
        escape_action = ACTION::MOVE_FORWARD;
      }
      ROS_WARN("[Adaptive] Attempting escape action %d (attempt %d/5)", escape_action, episode_history_.escape_attempts);
      return escape_action;
    }
    
    final_res = FINAL_RESULT::STUCKING;
    return ACTION::STOP;
  }

  int planned_action;
  if (expl_res == EXPL_RESULT::SEARCH_EXTREME) {
    planned_action = planNextBestAction(current_pos, current_yaw, expl_manager_->ed_->next_best_path_, false);
  } else {
    planned_action = planNextBestAction(current_pos, current_yaw, expl_manager_->ed_->next_best_path_);
  }

  if (planned_action == ACTION::TURN_LEFT || planned_action == ACTION::TURN_RIGHT) {
    episode_history_.consecutive_turn_count++;
    if (episode_history_.consecutive_turn_count >= adaptive_params_.anti_spin_threshold) {
      ROS_WARN("[AntiSpin] %d consecutive turns (threshold=%d), forcing MOVE_FORWARD",
          episode_history_.consecutive_turn_count, adaptive_params_.anti_spin_threshold);
      episode_history_.consecutive_turn_count = 0;
      return ACTION::MOVE_FORWARD;
    }
  } else {
    episode_history_.consecutive_turn_count = 0;
  }

  return planned_action;
}

int ExplorationFSM::runApproachRecovery()
{
  static const int kRecoverySequence[] = {
    ACTION::TURN_RIGHT, ACTION::TURN_RIGHT, ACTION::MOVE_FORWARD, 
    ACTION::TURN_RIGHT, ACTION::MOVE_FORWARD, ACTION::MOVE_FORWARD,
    ACTION::TURN_LEFT, ACTION::TURN_LEFT, ACTION::TURN_LEFT, ACTION::TURN_LEFT,
    ACTION::MOVE_FORWARD, ACTION::MOVE_FORWARD,
    ACTION::TURN_LEFT, ACTION::MOVE_FORWARD,
    ACTION::TURN_RIGHT, ACTION::TURN_RIGHT, ACTION::MOVE_FORWARD
  };
  static const int kRecoverySequenceSize =
      static_cast<int>(sizeof(kRecoverySequence) / sizeof(kRecoverySequence[0]));

  if (!approach_recovery_active_) {
    return ACTION::STOP;
  }
  if (approach_recovery_step_ >= kRecoverySequenceSize) {
    return ACTION::STOP;
  }
  int action = kRecoverySequence[approach_recovery_step_];
  approach_recovery_step_++;
  ROS_INFO("[Recovery] Step %d/%d action=%d", approach_recovery_step_, kRecoverySequenceSize, action);
  return action;
}

int ExplorationFSM::executeSearchState(
    double now, const Vector2d& current_pos, double current_yaw, int& final_res)
{
  final_res = FINAL_RESULT::EXPLORE;
  
  int target_count = 0;
  double best_age = 999.0;
  for (const auto& c : object_memory_) {
    if (c.target_observation_count > 0) {
      target_count++;
      double age = now - c.last_seen_time;
      if (age < best_age) best_age = age;
    }
  }
  ROS_WARN_THROTTLE(0.5, "[Executive SEARCH] legacy=%d failover=%d targets=%d best_age=%.2f mem_size=%d",
      legacy_fallback_mode_, executive_failover_count_, target_count, best_age, (int)object_memory_.size());

  if (legacy_fallback_mode_ && episode_history_.step_count > adaptive_params_.legacy_to_executive_steps && target_count > 0) {
    legacy_fallback_mode_ = false;
    ROS_WARN("[Executive] Auto-transition from legacy to executive after %d steps (threshold=%d) with %d targets",
        episode_history_.step_count, adaptive_params_.legacy_to_executive_steps, target_count);
  }

  if (legacy_fallback_mode_) {
    ROS_WARN_THROTTLE(1.0, "[Executive] Using legacy fallback mode");
    return callLegacyPlannerStep(now, current_pos, current_yaw, final_res);
  }
  const bool spin_budget_exceeded = spin_accumulator_ > ExecutiveConstants::SPIN_BUDGET;
  const double min_translation = ExecutiveConstants::MIN_TRANSLATION - 1e-3;
  int recent_candidate = -1;
  double best_recent_priority = -std::numeric_limits<double>::max();
  for (const auto& candidate : object_memory_) {
    if (candidate.failed)
      continue;
    if (candidate.target_observation_count <= 0)
      continue;
    if ((now - candidate.last_seen_time) > adaptive_params_.candidate_freshness)
      continue;
    double obs_bonus = 0.05 * std::min(5, candidate.target_observation_count);
    double priority = candidate.confidence - candidate.negative_evidence + obs_bonus -
                      computeRevisitPenalty(candidate.position, now) -
                      computeFailurePenalty(candidate.position);
    if (priority > best_recent_priority) {
      best_recent_priority = priority;
      recent_candidate = candidate.id;
    }
  }
  double base_thresh = 0.05 - 0.01 * (episode_history_.total_distance / 50.0);
  if (!detection_stats_.empty()) {
    double avg_success = 0.0;
    for (const auto& kv : detection_stats_)
      avg_success += static_cast<double>(kv.second.successful_verifies) / std::max(1, kv.second.total_approaches);
    avg_success /= detection_stats_.size();
    base_thresh *= (1.0 - 0.5 * avg_success);
  }
  double suspect_threshold = std::max(0.01, base_thresh);
  ROS_WARN_THROTTLE(1.0, "[Executive SEARCH detail] recent=%d priority=%.3f threshold=%.3f",
      recent_candidate, best_recent_priority, suspect_threshold);
  const bool force_suspect_by_step =
      (recent_candidate >= 0 && episode_history_.step_count >= adaptive_params_.search_force_suspect_step);
  if (recent_candidate >= 0 && (best_recent_priority >= suspect_threshold || force_suspect_by_step)) {
    legacy_fallback_mode_ = false;
    executive_failover_count_ = 0;
    suspect_candidate_id_ = recent_candidate;
    transitionExecutiveState(ExecutiveState::SUSPECT,
        force_suspect_by_step ? "SEARCH->SUSPECT (force by step)" : "SEARCH->SUSPECT");
    return executeSuspectState(now, current_pos, current_yaw, final_res);
  }

  if (recent_candidate < 0 &&
      episode_history_.step_count > adaptive_params_.search_late_candidate_step) {
    int fallback_candidate = selectBestCandidate(now, true);
    if (fallback_candidate >= 0) {
      legacy_fallback_mode_ = false;
      executive_failover_count_ = 0;
      suspect_candidate_id_ = fallback_candidate;
      transitionExecutiveState(ExecutiveState::SUSPECT, "SEARCH late fallback candidate");
      return executeSuspectState(now, current_pos, current_yaw, final_res);
    }
  }
  if (executive_failover_count_ >= 3) {
    legacy_fallback_mode_ = true;
    return callLegacyPlannerStep(now, current_pos, current_yaw, final_res);
  }

  bool need_new_subgoal = !current_subgoal_.valid || current_subgoal_.type != SubgoalType::FRONTIER ||
                          distanceToSubgoal(current_subgoal_, current_pos) < adaptive_params_.subgoal_stall_distance;
  if (current_subgoal_.valid &&
      subgoal_stall_count_ >= adaptive_params_.search_stall_reselect_count) {
    addFailedSubgoalPenalty(current_subgoal_.position);
    need_new_subgoal = true;
    ROS_WARN_THROTTLE(
        1.0, "[Executive] SEARCH subgoal stalled, reselect frontier/candidate.");
    if (subgoal_stall_count_ >= adaptive_params_.search_stall_legacy_count) {
      legacy_fallback_mode_ = true;
      return callLegacyPlannerStep(now, current_pos, current_yaw, final_res);
    }
  }

  SubgoalDecision decision;
  if (spin_budget_exceeded) {
    if (findTranslationSubgoal(current_pos, current_yaw, decision)) {
      need_new_subgoal = true;
      ROS_WARN("[Executive] Spin budget exceeded. Force translational subgoal.");
    }
    else if (current_subgoal_.valid &&
             distanceToSubgoal(current_subgoal_, current_pos) >= min_translation) {
      need_new_subgoal = false;
      ROS_WARN_THROTTLE(
          1.0, "[Executive] Keep current translational subgoal under spin budget constraint.");
    }
    else {
      need_new_subgoal = true;
      ROS_WARN_THROTTLE(1.0,
          "[Executive] Spin budget exceeded and no direct translation subgoal found. "
          "Fallback to distant frontier.");
    }
  }

  if (need_new_subgoal) {
    double frontier_min_distance = spin_budget_exceeded ? min_translation : 0.0;
    if (!decision.valid && !findFrontierSubgoal(current_pos, now, decision, frontier_min_distance)) {
      legacy_fallback_mode_ = true;
      return callLegacyPlannerStep(now, current_pos, current_yaw, final_res);
    }
    startCommitment(now, current_pos, decision);
  }

  ROS_ASSERT_MSG(current_subgoal_.valid, "SEARCH state requires a valid subgoal.");
  ROS_ASSERT_MSG(!spin_budget_exceeded || distanceToSubgoal(current_subgoal_, current_pos) >= min_translation,
      "SEARCH state violated spin budget translational constraint.");

  expl_manager_->ed_->next_pos_ = current_subgoal_.position;
  expl_manager_->ed_->next_best_path_ = current_subgoal_.path;
  int action = planActionFromSubgoal(current_subgoal_, current_pos, current_yaw);
  if (spin_budget_exceeded && (action == ACTION::TURN_LEFT || action == ACTION::TURN_RIGHT)) {
    ROS_WARN_THROTTLE(1.0,
        "[Executive] Spin budget exceeded, keep translational subgoal and allow heading alignment.");
  }
  return action;
}

int ExplorationFSM::executeSuspectState(
    double now, const Vector2d& current_pos, double current_yaw, int& final_res)
{
  final_res = FINAL_RESULT::SEARCH_OBJECT;
  if (suspect_candidate_id_ < 0)
    suspect_candidate_id_ = selectBestCandidate(now, true);
  if (suspect_candidate_id_ < 0) {
    transitionExecutiveState(ExecutiveState::SEARCH, "SUSPECT no candidate");
    return executeSearchState(now, current_pos, current_yaw, final_res);
  }

  ObjectCandidate* candidate = getCandidate(suspect_candidate_id_);
  if (candidate == nullptr || candidate->failed) {
    transitionExecutiveState(ExecutiveState::SEARCH, "SUSPECT invalid candidate");
    return executeSearchState(now, current_pos, current_yaw, final_res);
  }

  const int suspect_state_steps = std::max(0, episode_history_.step_count - executive_state_enter_step_);
  const bool has_recent_signal =
      (candidate->last_seen_time > executive_state_enter_time_ - 1e-3) ||
      hasRecentDetection(suspect_candidate_id_, now);
  const bool timed_soft_promotion = suspect_state_steps >= 4 &&
                                    candidate->target_observation_count >= 1 &&
                                    candidate->confidence >= 0.12;
  if (has_recent_signal || timed_soft_promotion) {
    candidate->confidence = std::min(1.0, candidate->confidence + ExecutiveConstants::ALPHA);
    legacy_fallback_mode_ = false;
    executive_failover_count_ = 0;
    active_candidate_id_ = candidate->id;
    transitionExecutiveState(ExecutiveState::APPROACH,
        timed_soft_promotion && !has_recent_signal ? "SUSPECT timed soft promotion" : "SUSPECT confirmed");
    return executeApproachState(now, current_pos, current_yaw, final_res);
  }

  if ((now - executive_state_enter_time_) > adaptive_params_.t_suspect) {
    candidate->confidence *= ExecutiveConstants::DECAY_FACTOR;
    transitionExecutiveState(ExecutiveState::SEARCH, "SUSPECT timeout");
    return executeSearchState(now, current_pos, current_yaw, final_res);
  }

  SubgoalDecision decision;
  if (!findApproachSubgoal(suspect_candidate_id_, current_pos, decision)) {
    executive_failover_count_++;
    candidate->failed = true;
    addFailedSubgoalPenalty(candidate->position);
    transitionExecutiveState(ExecutiveState::SEARCH, "SUSPECT unreachable");
    return executeSearchState(now, current_pos, current_yaw, final_res);
  }

  current_subgoal_ = decision;
  expl_manager_->ed_->next_pos_ = current_subgoal_.position;
  expl_manager_->ed_->next_best_path_ = current_subgoal_.path;
  return planActionFromSubgoal(current_subgoal_, current_pos, current_yaw);
}

int ExplorationFSM::executeApproachState(
    double now, const Vector2d& current_pos, double current_yaw, int& final_res)
{
  final_res = FINAL_RESULT::SEARCH_OBJECT;
  ROS_ASSERT_MSG(current_subgoal_.type != SubgoalType::FRONTIER,
      "APPROACH state must not use frontier planning.");

  if (active_candidate_id_ < 0)
    active_candidate_id_ = selectBestCandidate(now, false);
  if (active_candidate_id_ < 0) {
    transitionExecutiveState(ExecutiveState::FAILOVER, "APPROACH no candidate");
    return executeFailoverState(now, current_pos, current_yaw, final_res);
  }

  ObjectCandidate* candidate = getCandidate(active_candidate_id_);
  if (candidate == nullptr || candidate->failed) {
    transitionExecutiveState(ExecutiveState::FAILOVER, "APPROACH candidate failed");
    return executeFailoverState(now, current_pos, current_yaw, final_res);
  }
  ROS_ASSERT_MSG(!candidate->failed, "Failed candidate selected in APPROACH.");

  if (approach_recovery_active_) {
    if (subgoal_stall_count_ < adaptive_params_.approach_recovery_clear_count) {
      approach_recovery_active_ = false;
      approach_recovery_step_ = 0;
    }
    else {
      int recovery_action = runApproachRecovery();
      if (recovery_action != ACTION::STOP) {
        return recovery_action;
      }
      approach_recovery_active_ = false;
      approach_recovery_step_ = 0;
      candidate->failed = true;
      addFailedSubgoalPenalty(candidate->position);
      transitionExecutiveState(ExecutiveState::FAILOVER, "APPROACH stalled after recovery");
      return executeFailoverState(now, current_pos, current_yaw, final_res);
    }
  }

  if (subgoal_stall_count_ >= adaptive_params_.approach_stall_trigger_count) {
    approach_recovery_active_ = true;
    approach_recovery_step_ = 0;
    int recovery_action = runApproachRecovery();
    if (recovery_action != ACTION::STOP) {
      return recovery_action;
    }
    approach_recovery_active_ = false;
    approach_recovery_step_ = 0;
    candidate->failed = true;
    addFailedSubgoalPenalty(candidate->position);
    transitionExecutiveState(ExecutiveState::FAILOVER, "APPROACH stalled");
    return executeFailoverState(now, current_pos, current_yaw, final_res);
  }

  double dist_to_cand = (current_pos - candidate->position).norm();
  const int approach_state_steps = std::max(0, episode_history_.step_count - executive_state_enter_step_);
  const bool force_verify_by_step = approach_state_steps >= adaptive_params_.approach_force_verify_step;
  const double verify_trigger_radius = adaptive_params_.verify_radius +
                                       (force_verify_by_step ? adaptive_params_.approach_verify_extra_radius : 0.0);
  ROS_WARN_THROTTLE(1.0, "[APPROACH] dist=%.2f verify_r=%.2f trigger_r=%.2f stall=%d steps=%d",
      dist_to_cand, adaptive_params_.verify_radius, verify_trigger_radius, subgoal_stall_count_,
      approach_state_steps);
  if (dist_to_cand < verify_trigger_radius) {
    transitionExecutiveState(ExecutiveState::VERIFY, "APPROACH close to candidate");
    return executeVerifyState(now, current_pos, current_yaw, final_res);
  }

  bool need_new_subgoal = !current_subgoal_.valid || current_subgoal_.candidate_id != active_candidate_id_ ||
                          distanceToSubgoal(current_subgoal_, current_pos) < adaptive_params_.subgoal_stall_distance * 0.6;
  if (need_new_subgoal) {
    SubgoalDecision decision;
    if (!findApproachSubgoal(active_candidate_id_, current_pos, decision)) {
      candidate->failed = true;
      addFailedSubgoalPenalty(candidate->position);
      transitionExecutiveState(ExecutiveState::FAILOVER, "APPROACH unreachable");
      return executeFailoverState(now, current_pos, current_yaw, final_res);
    }

    if (current_subgoal_.valid && current_subgoal_.candidate_id != -1 &&
        current_subgoal_.candidate_id != decision.candidate_id) {
      ROS_ASSERT_MSG(commitmentSatisfied(now, current_pos),
          "Switching candidate before commitment is satisfied.");
    }
    startCommitment(now, current_pos, decision);
  }

  expl_manager_->ed_->next_pos_ = current_subgoal_.position;
  expl_manager_->ed_->next_best_path_ = current_subgoal_.path;
  return planActionFromSubgoal(current_subgoal_, current_pos, current_yaw);
}

int ExplorationFSM::executeVerifyState(
    double now, const Vector2d& current_pos, double current_yaw, int& final_res)
{
  final_res = FINAL_RESULT::SEARCH_OBJECT;
  ROS_ASSERT_MSG(!called_frontier_planner_, "VERIFY state must not call global frontier planning.");

  ObjectCandidate* candidate = getCandidate(active_candidate_id_);
  if (candidate == nullptr || candidate->failed) {
    transitionExecutiveState(ExecutiveState::FAILOVER, "VERIFY candidate missing");
    return ACTION::STOP;
  }

  double dist_to_candidate = (current_pos - candidate->position).norm();
  bool detected_during_verify =
      (candidate->last_seen_time > executive_state_enter_time_ + adaptive_params_.verify_detect_delay);
  double itm_gate = itm_confirm_threshold_;
  if (candidate->target_observation_count >= 3 || candidate->confidence >= 0.45) {
    itm_gate -= 0.05;
  }
  itm_gate = std::max(adaptive_params_.verify_itm_gate_floor, itm_gate);

  ROS_WARN_THROTTLE(1.0, "[VERIFY] dist=%.2f conf=%.2f obs=%d itm=%.3f gate=%.3f detected_in_verify=%d turn=%d",
      dist_to_candidate, candidate->confidence, candidate->target_observation_count,
      latest_itm_score_, itm_gate, detected_during_verify, verify_turn_count_);

  if (verify_turn_count_ < adaptive_params_.verify_turn_limit) {
    verify_turn_count_++;
    if (verify_turn_count_ <= 2) {
      return ACTION::TURN_LEFT;
    } else if (verify_turn_count_ == 3) {
      return ACTION::TURN_DOWN;
    } else if (verify_turn_count_ <= 5) {
      return ACTION::TURN_RIGHT;
    } else if (verify_turn_count_ == 6) {
      return ACTION::TURN_UP;
    } else {
      return ACTION::MOVE_FORWARD;
    }
  }

  if (detected_during_verify && dist_to_candidate < adaptive_params_.verify_radius &&
      candidate->confidence >= adaptive_params_.verify_confirm_confidence &&
      candidate->target_observation_count >= adaptive_params_.verify_confirm_obs &&
      latest_itm_score_ >= itm_gate) {
    verify_detection_confirmed_ = true;
    recordDetectionResult(true);
    ROS_WARN("[VERIFY] Candidate confirmed (dist=%.2f conf=%.2f obs=%d itm=%.3f), delegating to legacy for final approach",
        dist_to_candidate, candidate->confidence, candidate->target_observation_count, latest_itm_score_);
    legacy_fallback_mode_ = true;
    transitionExecutiveState(ExecutiveState::FAILOVER, "VERIFY confirmed -> legacy");
    return callLegacyPlannerStep(now, current_pos, current_yaw, final_res);
  }

  const double late_stop_itm_gate = std::max(0.0, itm_gate - adaptive_params_.late_stop_itm_margin);
  const double late_stop_radius = adaptive_params_.verify_radius + adaptive_params_.late_stop_extra_radius;
  if (episode_history_.step_count > adaptive_params_.late_stop_min_step && detected_during_verify &&
      dist_to_candidate < late_stop_radius &&
      candidate->confidence >= adaptive_params_.late_stop_confidence &&
      candidate->target_observation_count >= adaptive_params_.late_stop_obs &&
      latest_itm_score_ >= late_stop_itm_gate) {
    verify_detection_confirmed_ = true;
    recordDetectionResult(true);
    final_res = FINAL_RESULT::REACH_OBJECT;
    transitionExecutiveState(ExecutiveState::SUCCESS, "VERIFY late relaxed stop");
    ROS_WARN("[VERIFY] Late relaxed stop triggered (step=%d dist=%.2f conf=%.2f obs=%d itm=%.3f)",
        episode_history_.step_count, dist_to_candidate, candidate->confidence,
        candidate->target_observation_count, latest_itm_score_);
    return ACTION::STOP;
  }

  candidate->visited = true;
  candidate->negative_evidence += ExecutiveConstants::BETA;
  candidate->confidence *= ExecutiveConstants::DECAY_FACTOR;
  addFailedSubgoalPenalty(candidate->position);
  recordDetectionResult(false);
  transitionExecutiveState(ExecutiveState::FAILOVER, "VERIFY failed");
  return executeFailoverState(now, current_pos, current_yaw, final_res);
}

int ExplorationFSM::executeFailoverState(
    double now, const Vector2d& current_pos, double current_yaw, int& final_res)
{
  int max_failover = std::max(3, 5 - static_cast<int>(episode_history_.escape_attempts));
  if (executive_failover_count_ >= max_failover) {
    legacy_fallback_mode_ = true;
    transitionExecutiveState(ExecutiveState::SEARCH, "FAILOVER->SEARCH legacy fallback");
    return executeSearchState(now, current_pos, current_yaw, final_res);
  }

  int next_candidate_id = selectBestCandidate(now, false);
  if (next_candidate_id >= 0) {
    const auto* candidate = getCandidate(next_candidate_id);
    ROS_ASSERT_MSG(candidate != nullptr && !candidate->failed,
        "FAILOVER selected failed candidate.");
    active_candidate_id_ = next_candidate_id;
    transitionExecutiveState(ExecutiveState::APPROACH, "FAILOVER->APPROACH");
    return executeApproachState(now, current_pos, current_yaw, final_res);
  }

  transitionExecutiveState(ExecutiveState::SEARCH, "FAILOVER->SEARCH");
  return executeSearchState(now, current_pos, current_yaw, final_res);
}

int ExplorationFSM::callActionPlanner()
{
  frontier_change_flag_ = updateFrontierAndObject();
  called_frontier_planner_ = false;

  Vector2d current_pos(fd_->start_pt_(0), fd_->start_pt_(1));
  Vector2d last_pos(fd_->last_start_pos_(0), fd_->last_start_pos_(1));
  double current_yaw = fd_->start_yaw_(0);
  double now = ros::Time::now().toSec();
  int prev_action = fd_->newest_action_;

  updateExplorationMemory(now, current_pos, current_yaw);
  updateObjectMemory(now);
  const int current_exec_idx = executiveStateToIdx(executive_state_);
  if (current_exec_idx >= 0 && current_exec_idx < 6)
    state_diag_.state_steps[current_exec_idx]++;

  ROS_WARN_THROTTLE(1.0, "[ActionPlanner] exec_state=%d legacy=%d failover=%d obj_mem=%d",
      (int)executive_state_, legacy_fallback_mode_, executive_failover_count_, (int)object_memory_.size());

  int final_res = FINAL_RESULT::EXPLORE;
  int next_action = ACTION::STOP;
  switch (executive_state_) {
    case ExecutiveState::SEARCH:
      next_action = executeSearchState(now, current_pos, current_yaw, final_res);
      break;
    case ExecutiveState::SUSPECT:
      next_action = executeSuspectState(now, current_pos, current_yaw, final_res);
      break;
    case ExecutiveState::APPROACH:
      next_action = executeApproachState(now, current_pos, current_yaw, final_res);
      break;
    case ExecutiveState::VERIFY:
      next_action = executeVerifyState(now, current_pos, current_yaw, final_res);
      break;
    case ExecutiveState::FAILOVER:
      next_action = executeFailoverState(now, current_pos, current_yaw, final_res);
      break;
    case ExecutiveState::SUCCESS:
      final_res = FINAL_RESULT::SEARCH_OBJECT;
      legacy_fallback_mode_ = true;
      next_action = callLegacyPlannerStep(now, current_pos, current_yaw, final_res);
      break;
  }

  computeAdaptiveParams();
  updateEpisodeHistory(current_pos);
  if (adaptive_params_.state_diag_log_interval_steps > 0 && episode_history_.step_count > 0 &&
      (episode_history_.step_count % adaptive_params_.state_diag_log_interval_steps) == 0) {
    logStateDurationDiagnostics("periodic");
  }

  if ((current_pos - last_pos).norm() < adaptive_params_.stucking_distance &&
      prev_action == ACTION::MOVE_FORWARD) {
    fd_->stucking_action_count_++;
  }
  else {
    fd_->stucking_action_count_ = 0;
  }

  if (fd_->stucking_action_count_ >= adaptive_params_.max_stucking_count) {
    episode_history_.escape_attempts++;
    ROS_WARN("[Adaptive] FSE STUCKING detected (escape_attempts=%d)", episode_history_.escape_attempts);
    
    // Allow up to 5 escape attempts before giving up
    if (episode_history_.escape_attempts < 5) {
      fd_->stucking_action_count_ = 0;
      int escape_action = (episode_history_.escape_attempts % 2 == 0) ? ACTION::TURN_LEFT : ACTION::TURN_RIGHT;
      if (episode_history_.escape_attempts >= 3) {
        escape_action = ACTION::MOVE_FORWARD;
      }
      ROS_WARN("[Adaptive] FSE escape action %d (attempt %d/5)", escape_action, episode_history_.escape_attempts);
      next_action = escape_action;
    } else {
      final_res = FINAL_RESULT::STUCKING;
      next_action = ACTION::STOP;
    }
  }

  fd_->last_start_pos_ = fd_->start_pt_;
  fd_->newest_action_ = next_action;
  fd_->final_result_ = final_res;
  if (current_subgoal_.valid) {
    fd_->last_next_pos_ = current_subgoal_.position;
  }

  int expl_res = EXPL_RESULT::EXPLORATION;
  if (final_res == FINAL_RESULT::NO_FRONTIER)
    expl_res = EXPL_RESULT::NO_PASSABLE_FRONTIER;
  else if (final_res == FINAL_RESULT::SEARCH_OBJECT || executive_state_ == ExecutiveState::SUSPECT ||
           executive_state_ == ExecutiveState::APPROACH || executive_state_ == ExecutiveState::VERIFY ||
           executive_state_ == ExecutiveState::SUCCESS)
    expl_res = EXPL_RESULT::SEARCH_BEST_OBJECT;
  std_msgs::Int32 expl_result_msg;
  expl_result_msg.data = expl_res;
  expl_result_pub_.publish(expl_result_msg);

  return final_res;
}

int ExplorationFSM::planNextBestAction(
    Vector2d current_pos, double current_yaw, const vector<Vector2d>& path, bool need_safety)
{
  const double local_distance = adaptive_params_.local_distance;

  // Update target position based on path and local distance
  Vector2d local_pos = selectLocalTarget(current_pos, path, local_distance);
  fd_->local_pos_ = local_pos;

  // Compute the best step considering obstacles and safety
  Vector2d best_step;
  if ((current_pos - path.back()).norm() > FSMConstants::ACTION_DISTANCE && need_safety)
    best_step = computeBestStep(current_pos, current_yaw, local_pos);
  else
    best_step = local_pos;

  // Calculate target orientation from best step direction
  double target_yaw = std::atan2(best_step(1) - current_pos(1), best_step(0) - current_pos(0));
  return decideNextAction(current_yaw, target_yaw);
}

Vector2d ExplorationFSM::selectLocalTarget(
    const Vector2d& current_pos, const vector<Vector2d>& path, const double& local_distance)
{
  Vector2d target_pos = path.back();

  // Find the closest path point to current position as starting search index
  int start_path_id = 0;
  double min_dist = std::numeric_limits<double>::max();
  for (int i = 0; i < (int)path.size() - 1; i++) {
    Eigen::Vector2d pos = path[i];
    if ((pos - current_pos).norm() < min_dist) {
      min_dist = (pos - current_pos).norm();
      start_path_id = i + 1;
    }
  }

  // Select a local target position within the specified distance
  double len = (path[start_path_id] - current_pos).norm();
  for (int i = start_path_id + 1; i < (int)path.size(); i++) {
    len += (path[i] - path[i - 1]).norm();
    if (len > local_distance && (current_pos - path[i - 1]).norm() > 0.30) {
      target_pos = path[i - 1];
      break;
    }
  }

  return target_pos;
}

Vector2d ExplorationFSM::computeBestStep(
    const Vector2d& current_pos, double current_yaw, const Vector2d& target_pos)
{
  Vector2d best_step = target_pos;

  double min_cost = std::numeric_limits<double>::max();
  for (auto step : fp_->action_steps_) {
    double cost = computeActionTotalCost(current_pos, current_yaw, target_pos, step);
    if (cost < min_cost) {
      best_step = current_pos + step;
      min_cost = cost;
    }
  }

  return best_step;
}

// Compute total cost of taking a step towards target
// Considers distance-to-target, movement efficiency, and collision safety
double ExplorationFSM::computeActionTotalCost(const Vector2d& current_pos, double current_yaw,
    const Vector2d& target_pos, const Vector2d& step)
{
  const double traget_weight = FSMConstants::TARGET_WEIGHT;
  const double traget_close_weight1 = FSMConstants::TARGET_CLOSE_WEIGHT_1;
  const double traget_close_weight2 = FSMConstants::TARGET_CLOSE_WEIGHT_2;
  const double safety_weight = FSMConstants::SAFETY_WEIGHT;
  double cost = 0.0;

  // Distance-to-target cost
  Vector2d step_pos = current_pos + step;
  double target_cost = traget_weight * (step_pos - target_pos).norm();

  // Change-in-distance cost (negative if moving closer)
  double target_close_cost = (step_pos - target_pos).norm() - (current_pos - target_pos).norm();
  if (target_close_cost > 0)
    target_close_cost *= traget_close_weight1;
  else
    target_close_cost *= traget_close_weight2;

  // Safety distance cost
  double safety_cost = safety_weight * computeActionSafetyCost(current_pos, step);

  cost += target_cost + target_close_cost + safety_cost;
  return cost;
}

// Compute safety cost along the step using SDF distance to obstacles
// Returns higher cost for paths that go too close to obstacles
double ExplorationFSM::computeActionSafetyCost(const Vector2d& current_pos, const Vector2d& step)
{
  const double min_safe_distance = FSMConstants::MIN_SAFE_DISTANCE;
  const double sample_num = FSMConstants::SAMPLE_NUM;

  Vector2d dir = step;
  double len = dir.norm();
  dir.normalize();

  double safety_cost = 0.0;
  for (double l = len / sample_num; l < len; l += len / sample_num) {
    Vector2d ckpt = current_pos + l * dir;
    Vector2d grad;
    double dist_to_occ = expl_manager_->sdf_map_->getDistWithGrad(ckpt, grad);
    if (dist_to_occ < min_safe_distance)
      safety_cost += 1 / (dist_to_occ + 1e-2);
  }

  return safety_cost;
}

// Decide whether to turn or move forward based on yaw difference
// Uses action angle threshold to determine if orientation adjustment is needed
int ExplorationFSM::decideNextAction(double current_yaw, double target_yaw)
{
  wrapAngle(target_yaw);
  wrapAngle(current_yaw);
  double yaw_diff = target_yaw - current_yaw;
  wrapAngle(yaw_diff);

  int next_action;
  if (std::fabs(yaw_diff) > FSMConstants::ACTION_ANGLE / 1.9) {
    if (yaw_diff > 0)
      next_action = ACTION::TURN_LEFT;
    else
      next_action = ACTION::TURN_RIGHT;
  }
  else
    next_action = ACTION::MOVE_FORWARD;

  return next_action;
}

void ExplorationFSM::visualize()
{
  auto ed_ptr = expl_manager_->ed_;

  // Lambda function to convert 2D vectors to 3D for visualization
  auto vec2dTo3d = [](const vector<Eigen::Vector2d>& vec2d, double z = 0.15) {
    vector<Eigen::Vector3d> vec3d;
    for (auto v : vec2d) vec3d.push_back(Vector3d(v(0), v(1), z));
    return vec3d;
  };

  // Draw frontier
  static int last_ftr2d_num = 0;
  for (int i = 0; i < (int)ed_ptr->frontiers_.size(); ++i) {
    visualization_->drawCubes(vec2dTo3d(ed_ptr->frontiers_[i]), fp_->vis_scale_,
        visualization_->getColor(double(i) / ed_ptr->frontiers_.size(), 1.0), "frontier", i, 4);
  }
  for (int i = ed_ptr->frontiers_.size(); i < last_ftr2d_num; ++i) {
    visualization_->drawCubes({}, fp_->vis_scale_, Vector4d(0, 0, 0, 1), "frontier", i, 4);
  }
  last_ftr2d_num = ed_ptr->frontiers_.size();

  // Draw dormant frontier
  static int last_dftr2d_num = 0;
  for (int i = 0; i < (int)ed_ptr->dormant_frontiers_.size(); ++i) {
    visualization_->drawCubes(vec2dTo3d(ed_ptr->dormant_frontiers_[i]), fp_->vis_scale_,
        Vector4d(0, 0, 0, 1), "dormant_frontier", i, 4);
  }
  for (int i = ed_ptr->dormant_frontiers_.size(); i < last_dftr2d_num; ++i) {
    visualization_->drawCubes({}, fp_->vis_scale_, Vector4d(0, 0, 0, 1), "dormant_frontier", i, 4);
  }
  last_dftr2d_num = ed_ptr->dormant_frontiers_.size();

  // Draw object
  // static int last_obj_num = 0;
  // for (int i = 0; i < (int)ed_ptr->objects_.size(); ++i) {
  //   visualization_->drawCubes(vec2dTo3d(ed_ptr->objects_[i]), fp_->vis_scale_,
  //       visualization_->getColor(double(i) / ed_ptr->objects_.size(), 1.0), "object", i, 4);
  // }
  // for (int i = ed_ptr->objects_.size(); i < last_obj_num; ++i) {
  //   visualization_->drawCubes({}, fp_->vis_scale_, Vector4d(0, 0, 0, 1), "object", i, 4);
  // }
  // last_obj_num = ed_ptr->objects_.size();

  static int last_obj_num = 0;
  for (int i = 0; i < (int)ed_ptr->objects_.size(); ++i) {
    int label = ed_ptr->object_labels_[i];
    visualization_->drawCubes(vec2dTo3d(ed_ptr->objects_[i]), fp_->vis_scale_,
        visualization_->getColor(double(label) / 5.0, 1.0), "object", i, 4);
  }
  for (int i = ed_ptr->objects_.size(); i < last_obj_num; ++i) {
    visualization_->drawCubes({}, fp_->vis_scale_, Vector4d(0, 0, 0, 1), "object", i, 4);
  }
  last_obj_num = ed_ptr->objects_.size();

  // Draw next best path
  visualization_->drawLines(vec2dTo3d(ed_ptr->next_best_path_), fp_->vis_scale_,
      Vector4d(1, 0.2, 0.2, 1), "next_path", 1, 6);

  // Draw next local point
  vector<Vector2d> local_points;
  local_points.push_back(fd_->local_pos_);
  visualization_->drawSpheres(vec2dTo3d(local_points), fp_->vis_scale_ * 3,
      Vector4d(0.2, 0.2, 1.0, 1), "local_point", 1, 6);

  visualization_->drawLines(vec2dTo3d(ed_ptr->tsp_tour_), fp_->vis_scale_ / 1.25,
      Vector4d(0.2, 1, 0.2, 1), "tsp_tour", 0, 6);

  visualization_->drawSpheres(vec2dTo3d(fd_->traveled_path_), fp_->vis_scale_ * 1.5,
      Vector4d(2.0 / 255.0, 111.0 / 255.0, 197.0 / 255.0, 1), "traveled_path", 1, 6);
}

void ExplorationFSM::clearVisMarker()
{
  auto ed_ptr = expl_manager_->ed_;
  for (int i = 0; i < 500; ++i) {
    visualization_->drawCubes({}, fp_->vis_scale_, Vector4d(0, 0, 0, 1), "frontier", i, 4);
    visualization_->drawCubes({}, fp_->vis_scale_, Vector4d(0, 0, 0, 1), "dormant_frontier", i, 4);
    visualization_->drawCubes({}, fp_->vis_scale_, Vector4d(0, 0, 0, 1), "object", i, 4);
  }

  visualization_->drawLines({}, fp_->vis_scale_, Vector4d(0, 0, 1, 1), "next_path", 1, 6);
}

bool ExplorationFSM::updateFrontierAndObject()
{
  bool change_flag = false;
  auto frt_map = expl_manager_->frontier_map2d_;
  auto obj_map = expl_manager_->object_map2d_;
  auto ed = expl_manager_->ed_;
  Eigen::Vector2d start_pos2d = Eigen::Vector2d(fd_->start_pt_(0), fd_->start_pt_(1));

  change_flag = frt_map->isAnyFrontierChanged();
  frt_map->searchFrontiers();
  change_flag |= frt_map->dormantSeenFrontiers(start_pos2d, fd_->start_yaw_(0));
  frt_map->getFrontiers(ed->frontiers_, ed->frontier_averages_);
  frt_map->getDormantFrontiers(ed->dormant_frontiers_, ed->dormant_frontier_averages_);
  obj_map->getObjects(ed->objects_, ed->object_averages_, ed->object_labels_);

  return change_flag;
}

// Receive Habitat state messages
void ExplorationFSM::habitatStateCallback(const std_msgs::Int32ConstPtr& msg)
{
  if (msg->data == HABITAT_STATE::ACTION_FINISH && state_ == ROS_STATE::WAIT_ACTION_FINISH)
    transitState(PLAN_ACTION, "Habitat Finish Action");
  if (msg->data == HABITAT_STATE::EPISODE_FINISH) {
    logStateDurationDiagnostics("episode_finish");
    init(nh_);
  }
  return;
}

// Periodically update frontiers and visualize in idle states
void ExplorationFSM::frontierCallback(const ros::TimerEvent& e)
{
  if (state_ != ROS_STATE::WAIT_TRIGGER && state_ != ROS_STATE::FINISH)
    return;

  updateFrontierAndObject();
  visualize();
}

// Receive user trigger to start exploration
void ExplorationFSM::triggerCallback(const geometry_msgs::PoseStampedConstPtr& msg)
{
  if (state_ != ROS_STATE::WAIT_TRIGGER)
    return;
  fd_->trigger_ = true;
  cout << "Triggered!" << endl;
  transitState(PLAN_ACTION, "triggerCallback");
}

// Receive robot odometry and update traveled path + marker
void ExplorationFSM::odometryCallback(const nav_msgs::OdometryConstPtr& msg)
{
  fd_->odom_pos_(0) = msg->pose.pose.position.x;
  fd_->odom_pos_(1) = msg->pose.pose.position.y;
  fd_->odom_pos_(2) = msg->pose.pose.position.z;

  fd_->odom_orient_.w() = msg->pose.pose.orientation.w;
  fd_->odom_orient_.x() = msg->pose.pose.orientation.x;
  fd_->odom_orient_.y() = msg->pose.pose.orientation.y;
  fd_->odom_orient_.z() = msg->pose.pose.orientation.z;

  Eigen::Vector3d rot_x = fd_->odom_orient_.toRotationMatrix().block<3, 1>(0, 0);
  fd_->odom_yaw_ = atan2(rot_x(1), rot_x(0));

  fd_->have_odom_ = true;

  Vector2d odom_pos2d = Vector2d(fd_->odom_pos_(0), fd_->odom_pos_(1));
  if (fd_->traveled_path_.empty())
    fd_->traveled_path_.push_back(odom_pos2d);
  else if ((fd_->traveled_path_.back() - odom_pos2d).norm() > 1e-2)
    fd_->traveled_path_.push_back(odom_pos2d);

  publishRobotMarker();
}

void ExplorationFSM::publishRobotMarker()
{
  const double robot_height = FSMConstants::ROBOT_HEIGHT;
  const double robot_radius = FSMConstants::ROBOT_RADIUS;

  // Create robot body cylinder marker
  visualization_msgs::Marker robot_marker;
  robot_marker.header.frame_id = "world";
  robot_marker.header.stamp = ros::Time::now();
  robot_marker.ns = "robot_position";
  robot_marker.id = 0;
  robot_marker.type = visualization_msgs::Marker::CYLINDER;
  robot_marker.action = visualization_msgs::Marker::ADD;

  // Set cylinder position
  robot_marker.pose.position.x = fd_->odom_pos_(0);
  robot_marker.pose.position.y = fd_->odom_pos_(1);
  robot_marker.pose.position.z = fd_->odom_pos_(2) + robot_height / 2.0;

  // Set cylinder orientation
  robot_marker.pose.orientation.x = fd_->odom_orient_.x();
  robot_marker.pose.orientation.y = fd_->odom_orient_.y();
  robot_marker.pose.orientation.z = fd_->odom_orient_.z();
  robot_marker.pose.orientation.w = fd_->odom_orient_.w();

  // Set cylinder dimensions
  robot_marker.scale.x = robot_radius * 2;  // Diameter
  robot_marker.scale.y = robot_radius * 2;  // Diameter
  robot_marker.scale.z = robot_height;      // Height

  // Set cylinder color (blue)
  robot_marker.color.r = 50.0 / 255.0;
  robot_marker.color.g = 50.0 / 255.0;
  robot_marker.color.b = 255.0 / 255.0;
  robot_marker.color.a = 1.0;

  // Create direction arrow marker
  visualization_msgs::Marker arrow_marker;
  arrow_marker.header.frame_id = "world";
  arrow_marker.header.stamp = ros::Time::now();
  arrow_marker.ns = "robot_direction";
  arrow_marker.id = 1;
  arrow_marker.type = visualization_msgs::Marker::ARROW;
  arrow_marker.action = visualization_msgs::Marker::ADD;

  // Set arrow position
  arrow_marker.pose.position.x = fd_->odom_pos_(0);
  arrow_marker.pose.position.y = fd_->odom_pos_(1);
  arrow_marker.pose.position.z = fd_->odom_pos_(2) + robot_height;

  // Set arrow orientation
  arrow_marker.pose.orientation.x = fd_->odom_orient_.x();
  arrow_marker.pose.orientation.y = fd_->odom_orient_.y();
  arrow_marker.pose.orientation.z = fd_->odom_orient_.z();
  arrow_marker.pose.orientation.w = fd_->odom_orient_.w();

  // Set arrow dimensions
  arrow_marker.scale.x = robot_radius + 0.13;  // Arrow length
  arrow_marker.scale.y = 0.08;                 // Arrow width
  arrow_marker.scale.z = 0.08;                 // Arrow thickness

  // Set arrow color (green)
  arrow_marker.color.r = 10.0 / 255.0;
  arrow_marker.color.g = 255.0 / 255.0;
  arrow_marker.color.b = 10.0 / 255.0;
  arrow_marker.color.a = 1.0;

  // Publish both markers
  robot_marker_pub_.publish(robot_marker);
  robot_marker_pub_.publish(arrow_marker);
}

void ExplorationFSM::confidenceThresholdCallback(const std_msgs::Float64ConstPtr& msg)
{
  if (fd_->have_confidence_)
    return;
  fd_->have_confidence_ = true;
  expl_manager_->sdf_map_->object_map2d_->setConfidenceThreshold(msg->data);
}

void ExplorationFSM::itmScoreCallback(const std_msgs::Float64ConstPtr& msg)
{
  latest_itm_score_ = msg->data;
}

// Transition FSM state and log the change
void ExplorationFSM::transitState(ROS_STATE new_state, string pos_call)
{
  int pre_s = int(state_);
  state_ = new_state;
  cout << "[ " + pos_call + "]: from " + fd_->state_str_[pre_s] + " to " +
              fd_->state_str_[int(new_state)]
       << endl;
}
}  // namespace apexnav_planner
