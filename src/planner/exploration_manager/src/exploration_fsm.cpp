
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

inline double clamp01(double v)
{
  return std::max(0.0, std::min(1.0, v));
}

inline bool labelContainsAnyToken(const std::string& label, std::initializer_list<const char*> tokens)
{
  for (const char* token : tokens) {
    if (label.find(token) != std::string::npos)
      return true;
  }
  return false;
}

inline bool isConservativeTarget(const std::string& label)
{
  return labelContainsAnyToken(label, {"toilet", "couch", "chair", "cabinet"});
}

inline bool isGenerousTarget(const std::string& label)
{
  return labelContainsAnyToken(label, {"potted plant", "bed", "tv", "pillow"});
}

inline bool isRecoveryPriorityTarget(const std::string& label)
{
  return labelContainsAnyToken(label, {"toilet", "cabinet", "chair", "potted plant", "couch",
      "table", "desk", "seating", "picture", "framed photograph", "pillow"});
}

inline bool hasDominantCandidateEvidence(
    const ObjectCandidate& candidate, const AdaptiveParams& params, bool recovery_priority)
{
  const int min_obs =
      std::max(recovery_priority ? 3 : 4, params.verify_confirm_obs + (recovery_priority ? 1 : 2));
  const int target_margin = recovery_priority ? 1 : 2;
  const double min_conf = std::max(
      recovery_priority ? 0.34 : 0.42,
      params.verify_confirm_confidence + (recovery_priority ? 0.00 : 0.06));
  const double min_consistency =
      std::max(0.45, params.candidate_consistency_min - (recovery_priority ? 0.10 : 0.02));
  return candidate.target_observation_count >= min_obs &&
         candidate.target_observation_count >= candidate.non_target_observation_count + target_margin &&
         candidate.confidence >= min_conf && candidate.consistency_score >= min_consistency &&
         (candidate.recent_confirmation_count >= 1 || candidate.itm_score_ema >= params.verify_itm_gate_floor);
}

inline bool hasRescueCandidateEvidence(
    const ObjectCandidate& candidate, const AdaptiveParams& params, bool recovery_priority)
{
  const int min_obs = std::max(1, params.verify_confirm_obs - (recovery_priority ? 1 : 0));
  const int target_margin = recovery_priority ? 0 : 1;
  const double min_conf = std::max(
      recovery_priority ? 0.22 : 0.28,
      params.verify_confirm_confidence - (recovery_priority ? 0.10 : 0.04));
  const double min_consistency = std::max(
      recovery_priority ? 0.22 : 0.30,
      params.candidate_consistency_min - (recovery_priority ? 0.12 : 0.06));
  return candidate.target_observation_count >= min_obs &&
         candidate.target_observation_count >= candidate.non_target_observation_count + target_margin &&
         candidate.confidence >= min_conf &&
         candidate.consistency_score >= min_consistency &&
         (candidate.recent_confirmation_count >= 1 ||
          candidate.itm_score_ema >= std::max(0.05, params.verify_itm_gate_floor - 0.03));
}

inline bool hasCloseRecoveryEvidence(const ObjectCandidate& candidate, const AdaptiveParams& params)
{
  return candidate.target_observation_count >= std::max(5, params.verify_confirm_obs + 2) &&
         candidate.target_observation_count >= candidate.non_target_observation_count + 3 &&
         candidate.confidence >= std::max(0.45, params.verify_confirm_confidence + 0.04) &&
         candidate.consistency_score >= std::max(0.48, params.candidate_consistency_min - 0.05) &&
         candidate.itm_score_ema >= params.verify_itm_gate_floor;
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
  label_sub_ = nh.subscribe("/detector/label", 10, &ExplorationFSM::labelCallback, this);
  room_hint_sub_ = nh.subscribe("/detector/room_hint", 10, &ExplorationFSM::roomHintCallback, this);

  /* ROS Publisher */
  ros_state_pub_ = nh.advertise<std_msgs::Int32>("/ros/state", 10);
  expl_state_pub_ = nh.advertise<std_msgs::Int32>("/ros/expl_state", 10);
  action_pub_ = nh.advertise<std_msgs::Int32>("/habitat/plan_action", 10);
  expl_result_pub_ = nh.advertise<std_msgs::Int32>("/ros/expl_result", 10);
  verified_stop_pub_ = nh.advertise<std_msgs::Int32>("/ros/verified_stop", 10);
  robot_marker_pub_ = nh.advertise<visualization_msgs::Marker>("/robot", 10);

  std_msgs::Int32 verified_stop_msg;
  verified_stop_msg.data = 0;
  verified_stop_pub_.publish(verified_stop_msg);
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
      // In real-world Limo deployment, the bridge node already performs the startup
      // spin. Skip the legacy init-action sequence here and plan immediately.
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
  final_approach_close_count_ = 0;
  final_stop_point_locked_ = false;
  final_locked_stop_score_ = -std::numeric_limits<double>::infinity();
  final_locked_stop_clearance_ = 0.0;
  verify_window_start_time_ = -1.0;
  verify_target_hits_ = 0;
  verify_itm_sum_ = 0.0;
  verify_itm_count_ = 0;
  verify_max_confidence_ = 0.0;
  verify_best_distance_ = std::numeric_limits<double>::infinity();
  verify_start_target_obs_ = 0;
  current_subgoal_ = SubgoalDecision();
  object_memory_.clear();
  recently_visited_cells_.clear();
  failed_subgoals_.clear();
  frontier_scan_budget_.clear();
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
  candidate_progress_best_distance_ = std::numeric_limits<double>::infinity();
  candidate_progress_nonimprove_count_ = 0;
  final_stop_point_locked_ = false;
  final_locked_stop_score_ = -std::numeric_limits<double>::infinity();
  final_locked_stop_clearance_ = 0.0;
  search_scan_active_ = false;
  search_scan_step_ = 0;
  search_scan_frontier_adr_ = -1;
  failover_bad_stop_count_ = 0;

  episode_history_.reset();
  state_diag_.reset();
  state_diag_.state_entries[executiveStateToIdx(executive_state_)] = 1;
  adaptive_params_.params_computed = false;
  latest_itm_score_ = 0.0;
  current_target_label_.clear();
  current_target_room_.clear();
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
  nh_.param("executive/confirmed_stop_radius", adaptive_params_.confirmed_stop_radius,
      adaptive_params_.confirmed_stop_radius);
  nh_.param("executive/confirmed_near_stop_radius", adaptive_params_.confirmed_near_stop_radius,
      adaptive_params_.confirmed_near_stop_radius);
  nh_.param("executive/confirmed_near_stop_steps", adaptive_params_.confirmed_near_stop_steps,
      adaptive_params_.confirmed_near_stop_steps);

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
  nh_.param("executive/verify_failure_hard_threshold",
      adaptive_params_.verify_failure_hard_threshold,
      adaptive_params_.verify_failure_hard_threshold);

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

  nh_.param("executive/candidate_consistency_min", adaptive_params_.candidate_consistency_min,
      adaptive_params_.candidate_consistency_min);
  nh_.param("executive/candidate_reselect_cooldown_sec",
      adaptive_params_.candidate_reselect_cooldown_sec,
      adaptive_params_.candidate_reselect_cooldown_sec);
  nh_.param("executive/candidate_failure_penalty", adaptive_params_.candidate_failure_penalty,
      adaptive_params_.candidate_failure_penalty);
  nh_.param("executive/suspect_persistence_ticks", adaptive_params_.suspect_persistence_ticks,
      adaptive_params_.suspect_persistence_ticks);
  nh_.param("executive/frontier_shortlist_k", adaptive_params_.frontier_shortlist_k,
      adaptive_params_.frontier_shortlist_k);
  nh_.param("executive/stop_point_shortlist_k", adaptive_params_.stop_point_shortlist_k,
      adaptive_params_.stop_point_shortlist_k);
  nh_.param("executive/room_prior_frontier_bonus", adaptive_params_.room_prior_frontier_bonus,
      adaptive_params_.room_prior_frontier_bonus);
  nh_.param("executive/frontier_scan_budget_per_cluster",
      adaptive_params_.frontier_scan_budget_per_cluster,
      adaptive_params_.frontier_scan_budget_per_cluster);
  nh_.param("executive/final_stop_point_min_radius", adaptive_params_.final_stop_point_min_radius,
      adaptive_params_.final_stop_point_min_radius);
  nh_.param("executive/final_stop_point_max_radius", adaptive_params_.final_stop_point_max_radius,
      adaptive_params_.final_stop_point_max_radius);
  nh_.param("executive/approach_progress_epsilon", adaptive_params_.approach_progress_epsilon,
      adaptive_params_.approach_progress_epsilon);
  nh_.param("executive/final_progress_epsilon", adaptive_params_.final_progress_epsilon,
      adaptive_params_.final_progress_epsilon);
  nh_.param("executive/approach_progress_window", adaptive_params_.approach_progress_window,
      adaptive_params_.approach_progress_window);
  nh_.param("executive/final_progress_window", adaptive_params_.final_progress_window,
      adaptive_params_.final_progress_window);
  nh_.param("executive/final_close_hold_ticks", adaptive_params_.final_close_hold_ticks,
      adaptive_params_.final_close_hold_ticks);
  nh_.param("executive/benchmark_mode", adaptive_params_.benchmark_mode,
      adaptive_params_.benchmark_mode);

  ROS_INFO("[Executive Params] itm_th=%.3f verify_turn=%d verify_conf=%.2f verify_obs=%d "
           "late_stop(step=%d, extra_r=%.2f, conf=%.2f, obs=%d, itm_margin=%.2f) final_stop=[%.2f,%.2f]",
      itm_confirm_threshold_, adaptive_params_.verify_turn_limit,
      adaptive_params_.verify_confirm_confidence, adaptive_params_.verify_confirm_obs,
      adaptive_params_.late_stop_min_step, adaptive_params_.late_stop_extra_radius,
      adaptive_params_.late_stop_confidence, adaptive_params_.late_stop_obs,
      adaptive_params_.late_stop_itm_margin, adaptive_params_.final_stop_point_min_radius,
      adaptive_params_.final_stop_point_max_radius);
  ROS_INFO("[Executive Params] search_force=%d search_late=%d search_stall=(%d,%d) "
           "approach_stall=%d approach_force_verify=%d approach_extra_r=%.2f confirmed_stop_r=%.2f near_stop=(%.2f,%d)",
      adaptive_params_.search_force_suspect_step, adaptive_params_.search_late_candidate_step,
      adaptive_params_.search_stall_reselect_count, adaptive_params_.search_stall_legacy_count,
      adaptive_params_.approach_stall_trigger_count, adaptive_params_.approach_force_verify_step,
      adaptive_params_.approach_verify_extra_radius, adaptive_params_.confirmed_stop_radius,
      adaptive_params_.confirmed_near_stop_radius, adaptive_params_.confirmed_near_stop_steps);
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

  // Step-based pacing: derive from episode budget instead of fixed absolute counts.
  constexpr int kEpisodeBudget = 500;
  const double budget_scale = std::max(0.7, std::min(1.4, map_diagonal / 20.0));
  adaptive_params_.confirmed_near_stop_radius =
      std::max(adaptive_params_.confirmed_stop_radius + 0.03,
          std::min(0.28, adaptive_params_.verify_radius * 0.55));
  adaptive_params_.confirmed_near_stop_steps =
      std::max(6, std::min(10, 6 + static_cast<int>(map_diagonal / 35.0)));
  adaptive_params_.approach_progress_window =
      std::max(6, std::min(12, adaptive_params_.approach_progress_window));
  adaptive_params_.final_progress_window =
      std::max(4, std::min(8, adaptive_params_.final_progress_window));
  adaptive_params_.legacy_to_executive_steps =
      std::max(45, std::min(140, static_cast<int>(kEpisodeBudget * 0.16 * budget_scale)));
  adaptive_params_.search_force_suspect_step =
      std::max(70, std::min(180, static_cast<int>(kEpisodeBudget * 0.22 * budget_scale)));
  adaptive_params_.search_late_candidate_step =
      std::max(110, std::min(260, static_cast<int>(kEpisodeBudget * 0.38 * budget_scale)));
  adaptive_params_.approach_force_verify_step =
      std::max(18, std::min(48, static_cast<int>(kEpisodeBudget * 0.055 * budget_scale)));
  adaptive_params_.late_stop_min_step =
      std::max(220, std::min(420, static_cast<int>(kEpisodeBudget * 0.68 * budget_scale)));
  adaptive_params_.state_diag_log_interval_steps =
      std::max(40, std::min(120, static_cast<int>(kEpisodeBudget * 0.16)));
  adaptive_params_.state_diag_warn_state_steps =
      std::max(30, std::min(100, static_cast<int>(kEpisodeBudget * 0.12 * budget_scale)));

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
  ROS_INFO("[Adaptive] anti_spin=%d, legacy_to_exec=%d, search_force=%d, search_late=%d, approach_verify=%d, late_stop=%d, semantic_weight=%.1f",
      adaptive_params_.anti_spin_threshold, adaptive_params_.legacy_to_executive_steps,
      adaptive_params_.search_force_suspect_step, adaptive_params_.search_late_candidate_step,
      adaptive_params_.approach_force_verify_step, adaptive_params_.late_stop_min_step,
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
      "SEARCH=%d/%d SUSPECT=%d/%d APPROACH=%d/%d VERIFY=%d/%d FINAL_APPROACH=%d/%d FAILOVER=%d/%d SUCCESS=%d/%d",
      tag.c_str(), episode_history_.step_count, episode_history_.total_distance,
      episode_history_.escape_attempts, executive_failover_count_,
      state_diag_.state_steps[0], state_diag_.state_entries[0],
      state_diag_.state_steps[1], state_diag_.state_entries[1],
      state_diag_.state_steps[2], state_diag_.state_entries[2],
      state_diag_.state_steps[3], state_diag_.state_entries[3],
      state_diag_.state_steps[4], state_diag_.state_entries[4],
      state_diag_.state_steps[5], state_diag_.state_entries[5],
      state_diag_.state_steps[6], state_diag_.state_entries[6]);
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
      valid_transition = (new_state == ExecutiveState::VERIFY || new_state == ExecutiveState::FAILOVER ||
                          new_state == ExecutiveState::SUCCESS);
      break;
    case ExecutiveState::VERIFY:
      valid_transition = (new_state == ExecutiveState::APPROACH ||
                          new_state == ExecutiveState::FINAL_APPROACH ||
                          new_state == ExecutiveState::SUCCESS ||
                          new_state == ExecutiveState::FAILOVER);
      break;
    case ExecutiveState::FINAL_APPROACH:
      valid_transition = (new_state == ExecutiveState::SUCCESS ||
                          new_state == ExecutiveState::VERIFY ||
                          new_state == ExecutiveState::APPROACH ||
                          new_state == ExecutiveState::FAILOVER);
      break;
    case ExecutiveState::FAILOVER:
      valid_transition =
          (new_state == ExecutiveState::APPROACH ||
           new_state == ExecutiveState::VERIFY ||
           new_state == ExecutiveState::SEARCH ||
           new_state == ExecutiveState::SUCCESS);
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
  if (new_idx >= 0 && new_idx < 7)
    state_diag_.state_entries[new_idx]++;
  spin_accumulator_ = 0.0;
  translation_accumulator_ = 0.0;
  subgoal_stall_count_ = 0;
  current_subgoal_start_time_ = -1.0;
  current_subgoal_start_pose_ = Vector2d::Zero();
  candidate_progress_best_distance_ = std::numeric_limits<double>::infinity();
  candidate_progress_nonimprove_count_ = 0;
  search_scan_active_ = false;
  search_scan_step_ = 0;
  search_scan_frontier_adr_ = -1;
  failover_bad_stop_count_ = 0;
  verify_window_start_time_ = -1.0;
  verify_target_hits_ = 0;
  verify_itm_sum_ = 0.0;
  verify_itm_count_ = 0;
  verify_max_confidence_ = 0.0;
  verify_best_distance_ = std::numeric_limits<double>::infinity();
  verify_start_target_obs_ = 0;
  failover_bad_stop_count_ = 0;
  if (new_state == ExecutiveState::FAILOVER) {
    executive_failover_count_++;
  }
  if (new_state == ExecutiveState::SUCCESS) {
    executive_failover_count_ = 0;
    legacy_fallback_mode_ = false;
    std_msgs::Int32 verified_stop_msg;
    verified_stop_msg.data = 1;
    verified_stop_pub_.publish(verified_stop_msg);
  }

  if (new_state == ExecutiveState::SEARCH || new_state == ExecutiveState::SUSPECT) {
    active_candidate_id_ = -1;
  }
  if (new_state != ExecutiveState::APPROACH && new_state != ExecutiveState::FINAL_APPROACH) {
    current_subgoal_ = SubgoalDecision();
  }
  if (new_state == ExecutiveState::SUSPECT)
    current_subgoal_ = SubgoalDecision();
  if (new_state == ExecutiveState::VERIFY) {
    verify_turn_count_ = 0;
    verify_detection_confirmed_ = false;
    final_approach_close_count_ = 0;
  }
  else if (new_state == ExecutiveState::FINAL_APPROACH) {
    current_subgoal_ = SubgoalDecision();
    final_stop_point_locked_ = false;
    final_approach_close_count_ = 0;
  }
  else if (new_state != ExecutiveState::FINAL_APPROACH &&
           new_state != ExecutiveState::FAILOVER) {
    verify_detection_confirmed_ = false;
    final_approach_close_count_ = 0;
  }
  if (new_state != ExecutiveState::APPROACH && new_state != ExecutiveState::FINAL_APPROACH) {
    approach_recovery_active_ = false;
    approach_recovery_step_ = 0;
  }
}

void ExplorationFSM::updateCandidateConsistency(
    ObjectCandidate& candidate, bool is_target_detection)
{
  const int total_obs =
      std::max(1, candidate.target_observation_count + candidate.non_target_observation_count);
  const double target_ratio =
      static_cast<double>(candidate.target_observation_count) / static_cast<double>(total_obs);
  const double obs_strength =
      std::min(1.0, static_cast<double>(candidate.target_observation_count) / 6.0);
  const double itm_bonus = clamp01(candidate.itm_score_ema);
  const double recent_confirm_bonus =
      std::min(1.0, static_cast<double>(candidate.recent_confirmation_count) / 3.0);
  const double spread_penalty =
      std::min(1.0, candidate.spatial_spread / std::max(0.10, adaptive_params_.candidate_merge_radius));
  const double shift_penalty =
      std::min(1.0, candidate.last_position_shift / std::max(0.08, adaptive_params_.candidate_merge_radius));
  const double failure_penalty = std::min(1.0, 0.20 * candidate.failure_count) +
                                 std::min(0.5, 0.12 * candidate.consecutive_failures);

  double score =
      0.28 * clamp01(candidate.confidence) + 0.22 * target_ratio + 0.18 * obs_strength +
      0.18 * itm_bonus + 0.12 * recent_confirm_bonus - 0.14 * spread_penalty -
      0.10 * shift_penalty - failure_penalty;
  if (!is_target_detection) {
    score -= 0.08;
  }
  candidate.consistency_score = clamp01(score);
}

void ExplorationFSM::markCandidateFailure(ObjectCandidate& candidate, double now, bool hard_fail)
{
  candidate.visited = true;
  candidate.failure_count += 1;
  candidate.cooldown_until = std::max(
      candidate.cooldown_until, now + adaptive_params_.candidate_reselect_cooldown_sec);
  candidate.negative_evidence += hard_fail ? ExecutiveConstants::BETA * 1.5 : ExecutiveConstants::BETA;
  candidate.confidence *= hard_fail ? 0.65 : ExecutiveConstants::DECAY_FACTOR;
  candidate.consistency_score *= hard_fail ? 0.5 : 0.7;
  candidate.recent_confirmation_count = 0;
  candidate.ranking_persistence = 0;
  candidate.consecutive_failures += 1;
  candidate.itm_score_ema *= 0.6;
  if (hard_fail || candidate.failure_count >= 4 ||
      candidate.consecutive_failures >= adaptive_params_.verify_failure_hard_threshold) {
    candidate.failed = true;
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

  for (int i = 0; i < num; ++i) {
    const Vector2d& det_pos = averages[i];
    const bool is_target_detection = (labels[i] == 0);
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
      const double merge_dist = (candidate.position - det_pos).norm();
      candidate.spatial_spread = 0.8 * candidate.spatial_spread + 0.2 * merge_dist;
      if (is_target_detection) {
        const Vector2d prev_position = candidate.position;
        candidate.position = 0.7 * candidate.position + 0.3 * det_pos;
        candidate.last_position_shift = (candidate.position - prev_position).norm();
        candidate.target_observation_count++;
        candidate.confidence = std::min(1.0, candidate.confidence + confidence_gain);
        candidate.last_seen_time = now;
        candidate.consecutive_failures = 0;
        candidate.recent_confirmation_count = std::min(6, candidate.recent_confirmation_count + 1);
        candidate.itm_score_ema = 0.75 * candidate.itm_score_ema + 0.25 * clamp01(latest_itm_score_);
        candidate.best_verify_distance = std::min(candidate.best_verify_distance, merge_dist);
        if (adaptive_params_.benchmark_mode) {
          ROS_INFO_THROTTLE(2.0,
              "[ObjMem] target id=%d conf=%.2f obs=%d consistency=%.2f", candidate.id,
              candidate.confidence, candidate.target_observation_count, candidate.consistency_score);
        }
        else {
          ROS_WARN_THROTTLE(1.0,
              "[ObjMem] Updated target candidate id=%d conf=%.2f obs=%d consistency=%.2f",
              candidate.id, candidate.confidence, candidate.target_observation_count,
              candidate.consistency_score);
        }
      }
      else {
        candidate.non_target_observation_count++;
        candidate.recent_confirmation_count = std::max(0, candidate.recent_confirmation_count - 1);
        candidate.itm_score_ema *= 0.92;
        candidate.last_position_shift = 0.0;
        if (candidate.target_observation_count > 0) {
          candidate.negative_evidence += ExecutiveConstants::ALPHA * 0.18;
          candidate.confidence = std::max(0.0, candidate.confidence - ExecutiveConstants::ALPHA * 0.12);
        }
        else {
          candidate.confidence = std::min(0.18, candidate.confidence + confidence_gain);
        }
      }
      updateCandidateConsistency(candidate, is_target_detection);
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
        candidate.recent_confirmation_count = 1;
        candidate.itm_score_ema = clamp01(latest_itm_score_);
        ROS_WARN("[ObjMem] New target candidate id=%d at (%.2f, %.2f)", candidate.id, det_pos.x(),
            det_pos.y());
      }
      else
        candidate.non_target_observation_count = 1;
      candidate.spatial_spread = 0.0;
      updateCandidateConsistency(candidate, is_target_detection);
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

double ExplorationFSM::computeCandidatePriority(const ObjectCandidate& candidate, double now) const
{
  if (now < candidate.cooldown_until)
    return -std::numeric_limits<double>::infinity();
  const double obs_bonus = 0.05 * std::min(5, candidate.target_observation_count);
  const double non_target_penalty = 0.04 * std::min(6, candidate.non_target_observation_count);
  const double age = std::max(0.0, now - candidate.last_seen_time);
  const double age_penalty = 0.10 * std::min(6.0, age / std::max(0.5, adaptive_params_.candidate_freshness));
  const double consistency_bonus = 0.45 * candidate.consistency_score;
  const double itm_bonus = 0.12 * clamp01(candidate.itm_score_ema);
  const double failure_penalty =
      adaptive_params_.candidate_failure_penalty * static_cast<double>(candidate.failure_count);
  return candidate.confidence - candidate.negative_evidence + obs_bonus + consistency_bonus + itm_bonus -
         non_target_penalty - age_penalty - failure_penalty -
         computeRevisitPenalty(candidate.position, now) - computeFailurePenalty(candidate.position);
}

bool ExplorationFSM::isCandidateViable(const ObjectCandidate& candidate, double now, bool require_recent) const
{
  if (candidate.failed)
    return false;
  if (now < candidate.cooldown_until)
    return false;
  if (candidate.target_observation_count <= 0)
    return false;
  if (candidate.confidence < adaptive_params_.confidence_threshold)
    return false;
  const bool strong_target_evidence =
      candidate.target_observation_count >= std::max(8, adaptive_params_.verify_confirm_obs + 6) &&
      candidate.confidence >= std::max(0.70, adaptive_params_.verify_confirm_confidence + 0.20) &&
      candidate.target_observation_count > candidate.non_target_observation_count * 2;
  const bool abundant_target_evidence =
      candidate.target_observation_count >= std::max(12, adaptive_params_.verify_confirm_obs + 8) &&
      candidate.confidence >= std::max(0.55, adaptive_params_.verify_confirm_confidence + 0.12) &&
      candidate.target_observation_count >= candidate.non_target_observation_count + 6;
  const bool dominant_target_evidence =
      candidate.target_observation_count >= std::max(24, adaptive_params_.verify_confirm_obs + 18) &&
      candidate.confidence >= std::max(0.50, adaptive_params_.verify_confirm_confidence + 0.08) &&
      candidate.target_observation_count >= candidate.non_target_observation_count + 2;
  if (candidate.consistency_score < adaptive_params_.candidate_consistency_min &&
      !strong_target_evidence && !abundant_target_evidence && !dominant_target_evidence)
    return false;
  if (candidate.target_observation_count < 2 && candidate.consistency_score < 0.70)
    return false;
  if (candidate.target_observation_count <= candidate.non_target_observation_count &&
      !abundant_target_evidence && !dominant_target_evidence)
    return false;

  if (require_recent) {
    const double age = std::max(0.0, now - candidate.last_seen_time);
    if (age > adaptive_params_.candidate_freshness && !dominant_target_evidence)
      return false;
  }
  return true;
}

bool ExplorationFSM::shouldUseRoomPrior() const
{
  if (current_target_room_.empty() || current_target_room_ == "everywhere")
    return false;
  if (active_candidate_id_ >= 0 || suspect_candidate_id_ >= 0)
    return false;
  for (const auto& candidate : object_memory_) {
    if (!candidate.failed &&
        candidate.target_observation_count >= std::max(2, adaptive_params_.verify_confirm_obs) &&
        candidate.confidence >= adaptive_params_.verify_confirm_confidence &&
        candidate.consistency_score >= adaptive_params_.candidate_consistency_min)
      return false;
  }
  return true;
}

double ExplorationFSM::computeFrontierRoomBonus(const Vector2d& frontier_pos) const
{
  if (!shouldUseRoomPrior())
    return 0.0;
  const double local_prior =
      expl_manager_->sdf_map_->value_map_->getLocalPriorScore(frontier_pos, 2);
  return adaptive_params_.room_prior_frontier_bonus * clamp01(local_prior / 0.35);
}

int ExplorationFSM::selectBestCandidate(double now, bool allow_visited) const
{
  int best_id = -1;
  double best_priority = -std::numeric_limits<double>::max();
  for (const auto& candidate : object_memory_) {
    if (!isCandidateViable(candidate, now, false))
      continue;
    if (!allow_visited && candidate.visited)
      continue;

    double priority = computeCandidatePriority(candidate, now);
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
  if (!isCandidateViable(*candidate, now, true))
    return false;

  double conf_threshold = std::max(
      adaptive_params_.confidence_threshold, adaptive_params_.candidate_consistency_min * 0.5);
  if (!current_target_label_.empty()) {
    auto it = detection_stats_.find(current_target_label_);
    if (it != detection_stats_.end()) {
      conf_threshold = it->second.adaptive_threshold;
    }
  }

  double dynamic_window = adaptive_params_.recent_detection_window + 
                          episode_history_.total_distance / 100.0;
  return (now - candidate->last_seen_time) <= dynamic_window &&
         (candidate->confidence >= conf_threshold || candidate->recent_confirmation_count >= 1);
}

bool ExplorationFSM::getCandidateTargetPoint(
    int candidate_id, const Vector2d& reference_pos, Vector2d& target_point) const
{
  const ObjectCandidate* candidate = getCandidate(candidate_id);
  if (candidate == nullptr)
    return false;

  target_point = candidate->position;
  const ObjectCluster* cluster = expl_manager_->getNearestObjectCluster(candidate->position, 0);
  if (cluster == nullptr)
    return true;

  const auto& anchor_cells =
      !cluster->good_cells_.empty() ? cluster->good_cells_ : cluster->cells_;
  if (anchor_cells.empty())
    return true;

  double best_score = std::numeric_limits<double>::infinity();
  for (const auto& cell : anchor_cells) {
    // Prefer the exposed side of the cluster that is closest to the robot,
    // while still staying close to the candidate's semantic center.
    const double score =
        0.80 * (cell - reference_pos).norm() + 0.20 * (cell - candidate->position).norm();
    if (score < best_score) {
      best_score = score;
      target_point = cell;
    }
  }
  return true;
}

bool ExplorationFSM::findApproachSubgoal(
    int candidate_id, const Vector2d& current_pos, SubgoalDecision& decision) const
{
  const ObjectCandidate* candidate = getCandidate(candidate_id);
  if (candidate == nullptr)
    return false;

  vector<Vector2d> best_path;
  Vector2d target_center = candidate->position;
  getCandidateTargetPoint(candidate_id, current_pos, target_center);
  Vector2d best_pos = target_center;
  double best_len = std::numeric_limits<double>::max();
  const double astar_step = adaptive_params_.astar_step;
  const double astar_tol = adaptive_params_.astar_tolerance;
  if (expl_manager_->sdf_map_->isInMap(target_center) &&
      expl_manager_->sdf_map_->getInflateOccupancy(target_center) != 1 &&
      expl_manager_->sdf_map_->getOccupancy(target_center) != SDFMap2D::UNKNOWN &&
      expl_manager_->searchPathCached(current_pos, target_center,
          ExplorationManager::PATH_MODE_APPROACH, astar_step, astar_tol,
          Astar2D::SAFETY_MODE::NORMAL, best_pos, best_path)) {
    best_len = Astar2D::pathLength(best_path);
  }

  vector<double> radii = { 0.20, 0.35, 0.50, 0.70 };
  if (isRecoveryPriorityTarget(current_target_label_)) {
    radii.push_back(0.85);
    radii.push_back(1.00);
  }
  const vector<double> angles = { 0.0, M_PI / 6.0, -M_PI / 6.0, M_PI / 3.0, -M_PI / 3.0,
    M_PI / 2.0, -M_PI / 2.0, 2.0 * M_PI / 3.0, -2.0 * M_PI / 3.0, M_PI };
  for (double radius : radii) {
    for (double angle : angles) {
      Vector2d view_pos = target_center + Vector2d(std::cos(angle), std::sin(angle)) * radius;
      if (!expl_manager_->sdf_map_->isInMap(view_pos))
        continue;
      if (expl_manager_->sdf_map_->getInflateOccupancy(view_pos) == 1)
        continue;
      Vector2d refined_pos;
      vector<Vector2d> path;
      if (!expl_manager_->searchPathCached(current_pos, view_pos,
              ExplorationManager::PATH_MODE_APPROACH, astar_step, astar_tol,
              Astar2D::SAFETY_MODE::NORMAL, refined_pos, path))
        continue;
      double path_len = Astar2D::pathLength(path);
      if (path_len < best_len) {
        best_len = path_len;
        best_pos = refined_pos;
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

bool ExplorationFSM::findFinalStopPointSubgoal(double now, const Vector2d& current_pos,
    double current_yaw, ObjectCandidate& candidate, SubgoalDecision& decision)
{
  (void)now;
  struct StopPointEval {
    Vector2d pos = Vector2d::Zero();
    double cheap_score = -std::numeric_limits<double>::infinity();
    double clearance = 0.0;
  };

  vector<StopPointEval> raw_candidates;
  std::unordered_map<int, double> best_by_address;
  const bool close_verified =
      candidate.recent_confirmation_count >= 2 ||
      candidate.best_verify_distance <= adaptive_params_.confirmed_near_stop_radius + 0.03;
  const double min_radius = adaptive_params_.final_stop_point_min_radius;
  double max_radius = adaptive_params_.final_stop_point_max_radius;
  double desired_radius = 0.5 * (min_radius + max_radius);
  if (close_verified) {
    max_radius = std::min(max_radius,
        std::max(adaptive_params_.confirmed_stop_radius + 0.04,
            adaptive_params_.confirmed_near_stop_radius));
    desired_radius = std::max(min_radius + 0.04,
        std::min(max_radius, adaptive_params_.confirmed_stop_radius + 0.03));
  }
  const Vector2d heading(std::cos(current_yaw), std::sin(current_yaw));

  auto add_stop_point = [&](const Vector2d& pos, double source_bonus) {
    if (!expl_manager_->sdf_map_->isInMap(pos))
      return;
    if (expl_manager_->sdf_map_->getInflateOccupancy(pos) == 1 ||
        expl_manager_->sdf_map_->getOccupancy(pos) == SDFMap2D::UNKNOWN)
      return;

    const double target_dist = (pos - candidate.position).norm();
    if (target_dist < min_radius - 0.02 || target_dist > max_radius + 0.10)
      return;

    Eigen::Vector2d grad;
    const double clearance = expl_manager_->sdf_map_->getDistWithGrad(pos, grad);
    if (clearance < 0.06)
      return;

    Eigen::Vector2i idx;
    expl_manager_->sdf_map_->posToIndex(pos, idx);
    const int adr = expl_manager_->sdf_map_->toAddress(idx);
    const Vector2d to_goal = pos - current_pos;
    const double heading_bonus =
        to_goal.norm() > 1e-3 ? 0.5 * (1.0 + heading.dot(to_goal.normalized())) : 0.0;
    const double success_bonus =
        target_dist <= adaptive_params_.confirmed_stop_radius + 0.05 ? (close_verified ? 0.8 : 0.5) : 0.0;
    const double cheap_score = source_bonus + 1.35 * clearance -
                               1.10 * std::fabs(target_dist - desired_radius) + 0.25 * heading_bonus +
                               success_bonus;

    auto it = best_by_address.find(adr);
    if (it != best_by_address.end() && it->second >= cheap_score)
      return;
    best_by_address[adr] = cheap_score;
    raw_candidates.push_back({pos, cheap_score, clearance});
  };

  if (const auto* cluster = expl_manager_->getNearestObjectCluster(candidate.position, 0)) {
    const size_t stride =
        std::max<size_t>(1, cluster->good_cells_.size() / std::max(1, adaptive_params_.stop_point_shortlist_k));
    for (size_t i = 0; i < cluster->good_cells_.size(); i += stride) {
      Vector2d outward = cluster->good_cells_[i] - candidate.position;
      if (outward.norm() < 1e-3)
        continue;
      outward.normalize();
      add_stop_point(candidate.position + outward * min_radius, 1.0);
      add_stop_point(candidate.position + outward * desired_radius, 1.1);
      add_stop_point(candidate.position + outward * max_radius, 1.0);
    }
  }

  const vector<double> radii = { min_radius, desired_radius, max_radius };
  const vector<double> angles = { 0.0, M_PI / 8.0, -M_PI / 8.0, M_PI / 4.0, -M_PI / 4.0,
    M_PI / 2.0, -M_PI / 2.0, 3.0 * M_PI / 4.0, -3.0 * M_PI / 4.0, M_PI };
  for (double radius : radii) {
    for (double angle : angles) {
      add_stop_point(candidate.position + Vector2d(std::cos(angle), std::sin(angle)) * radius, 0.7);
    }
  }

  double best_clearance = -std::numeric_limits<double>::infinity();
  Vector2d best_clearance_pos = Vector2d::Zero();
  const int dense_angle_samples = 24;
  for (int sample = 0; sample < dense_angle_samples; ++sample) {
    const double angle = -M_PI + (2.0 * M_PI * static_cast<double>(sample) /
                                     static_cast<double>(dense_angle_samples));
    for (double radius : radii) {
      const Vector2d sample_pos =
          candidate.position + Vector2d(std::cos(angle), std::sin(angle)) * radius;
      if (!expl_manager_->sdf_map_->isInMap(sample_pos))
        continue;
      if (expl_manager_->sdf_map_->getInflateOccupancy(sample_pos) == 1 ||
          expl_manager_->sdf_map_->getOccupancy(sample_pos) == SDFMap2D::UNKNOWN) {
        continue;
      }
      Eigen::Vector2d grad;
      const double clearance = expl_manager_->sdf_map_->getDistWithGrad(sample_pos, grad);
      if (clearance > best_clearance) {
        best_clearance = clearance;
        best_clearance_pos = sample_pos;
      }
    }
  }
  if (best_clearance > 0.06) {
    add_stop_point(best_clearance_pos, 1.35);
  }

  if (raw_candidates.empty())
    return false;

  std::sort(raw_candidates.begin(), raw_candidates.end(),
      [](const StopPointEval& a, const StopPointEval& b) { return a.cheap_score > b.cheap_score; });
  if (static_cast<int>(raw_candidates.size()) > adaptive_params_.stop_point_shortlist_k) {
    raw_candidates.resize(adaptive_params_.stop_point_shortlist_k);
  }

  double best_score = -std::numeric_limits<double>::infinity();
  for (const auto& raw : raw_candidates) {
    Vector2d refined_pos;
    vector<Vector2d> path;
    if (!expl_manager_->searchPathCached(current_pos, raw.pos, ExplorationManager::PATH_MODE_FINAL_STOP,
            0.05, 0.03, Astar2D::SAFETY_MODE::NORMAL, refined_pos, path))
      continue;
    const double path_len = Astar2D::pathLength(path);
    const double score = raw.cheap_score + 1.20 / (1.0 + path_len) +
                         0.35 * candidate.consistency_score - 0.05 * computeFailurePenalty(raw.pos);
    if (score > best_score) {
      best_score = score;
      decision.type = SubgoalType::CANDIDATE;
      decision.candidate_id = candidate.id;
      decision.position = refined_pos;
      decision.path = path;
      decision.valid = true;
      final_locked_stop_score_ = score;
      final_locked_stop_clearance_ = raw.clearance;
    }
  }

  if (decision.valid) {
    candidate.best_final_distance =
        std::min(candidate.best_final_distance, (decision.position - candidate.position).norm());
  }
  return decision.valid;
}

bool ExplorationFSM::findFrontierSubgoal(
    const Vector2d& current_pos, double now, SubgoalDecision& decision, double min_distance)
{
  called_frontier_planner_ = true;
  auto& frontier_averages = expl_manager_->ed_->frontier_averages_;
  auto& frontiers = expl_manager_->ed_->frontiers_;
  if (frontier_averages.empty())
    return false;

  struct FrontierScore {
    int idx = -1;
    double cheap_score = -std::numeric_limits<double>::infinity();
    double room_bonus = 0.0;
  };
  vector<FrontierScore> shortlist;
  double best_score = -std::numeric_limits<double>::max();
  double best_len = std::numeric_limits<double>::max();
  Vector2d best_pos = Vector2d::Zero();
  vector<Vector2d> best_path;
  const double astar_step = adaptive_params_.astar_step;
  const double astar_tol = adaptive_params_.astar_tolerance;

  int num = std::min((int)frontier_averages.size(), (int)frontiers.size());
  for (int i = 0; i < num; ++i) {
    const Vector2d& frontier_pos = frontier_averages[i];
    const double euclid = (frontier_pos - current_pos).norm();
    if (euclid + 1e-6 < min_distance)
      continue;
    double info_gain = static_cast<double>(frontiers[i].size());
    double efficiency = info_gain / (euclid + 1.0);
    double semantic_value = expl_manager_->sdf_map_->value_map_->getLocalPriorScore(frontier_pos, 2);
    double semantic_bonus = semantic_value * adaptive_params_.semantic_weight;
    double room_bonus = computeFrontierRoomBonus(frontier_pos);
    double revisit_pen = computeRevisitPenalty(frontier_pos, now);
    double failure_pen = computeFailurePenalty(frontier_pos);
    shortlist.push_back({ i, efficiency + semantic_bonus + room_bonus - revisit_pen - failure_pen, room_bonus });
  }

  std::sort(shortlist.begin(), shortlist.end(),
      [](const FrontierScore& a, const FrontierScore& b) { return a.cheap_score > b.cheap_score; });
  if (static_cast<int>(shortlist.size()) > adaptive_params_.frontier_shortlist_k) {
    shortlist.resize(adaptive_params_.frontier_shortlist_k);
  }

  for (const auto& frontier : shortlist) {
    const Vector2d& frontier_pos = frontier_averages[frontier.idx];
    Vector2d refined_pos;
    vector<Vector2d> path;
    if (!expl_manager_->searchPathCached(current_pos, frontier_pos, ExplorationManager::PATH_MODE_FRONTIER,
            astar_step, astar_tol, Astar2D::SAFETY_MODE::NORMAL, refined_pos, path))
      continue;
    const double path_len = Astar2D::pathLength(path);
    if (path_len + 1e-6 < min_distance)
      continue;
    const double info_gain = static_cast<double>(frontiers[frontier.idx].size());
    const double efficiency = info_gain / (path_len + 1.0);
    const double semantic_value =
        expl_manager_->sdf_map_->value_map_->getLocalPriorScore(frontier_pos, 2);
    const double semantic_bonus = semantic_value * adaptive_params_.semantic_weight;
    const double revisit_pen = computeRevisitPenalty(frontier_pos, now);
    const double failure_pen = computeFailurePenalty(frontier_pos);
    const double score = efficiency + semantic_bonus + frontier.room_bonus - revisit_pen - failure_pen;
    ROS_INFO_THROTTLE(2.0,
        "[ExecFrontier] i=%d pos=(%.2f,%.2f) path=%.2f gain=%.0f eff=%.3f sem=%.3f room=%.3f score=%.3f",
        frontier.idx, frontier_pos(0), frontier_pos(1), path_len, info_gain, efficiency,
        semantic_bonus, frontier.room_bonus, score);
    if (score > best_score || (std::fabs(score - best_score) < 1e-6 && path_len < best_len)) {
      best_score = score;
      best_len = path_len;
      best_pos = refined_pos;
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

int ExplorationFSM::planCloseDockingAction(
    const Vector2d& current_pos, double current_yaw, const Vector2d& target_point,
    double dist_to_target)
{
  if (!current_subgoal_.valid || current_subgoal_.path.empty()) {
    ROS_WARN_THROTTLE(1.0, "[FAILOVER] close docking lost short path, forcing turn recovery");
    return ACTION::TURN_LEFT;
  }

  const double close_lock_radius =
      std::max(0.34, adaptive_params_.confirmed_near_stop_radius + 0.06);
  if (dist_to_target > close_lock_radius) {
    return planActionFromSubgoal(current_subgoal_, current_pos, current_yaw);
  }

  const double subgoal_dist = distanceToSubgoal(current_subgoal_, current_pos);
  const double docking_lookahead = std::min(0.22, std::max(0.10, subgoal_dist));
  Vector2d docking_target =
      selectLocalTarget(current_pos, current_subgoal_.path, docking_lookahead);
  const double stop_to_target = (current_subgoal_.position - target_point).norm();
  if (subgoal_dist <= 0.08 &&
      stop_to_target <= adaptive_params_.confirmed_stop_radius + 0.02) {
    docking_target = target_point;
  }

  const double docking_dist = (current_pos - docking_target).norm();
  double target_yaw =
      std::atan2(docking_target(1) - current_pos(1), docking_target(0) - current_pos(0));
  double yaw_diff = target_yaw - current_yaw;
  wrapAngle(yaw_diff);

  const double close_turn_gate = std::max(0.16, FSMConstants::ACTION_ANGLE / 2.4);
  if (std::fabs(yaw_diff) > close_turn_gate) {
    ROS_INFO_THROTTLE(1.0,
        "[FAILOVER] close docking lock cand=%.2f stop=%.2f local=%.2f yaw_diff=%.2f action=%s",
        dist_to_target, subgoal_dist, docking_dist, yaw_diff,
        yaw_diff > 0.0 ? "TURN_LEFT" : "TURN_RIGHT");
    return yaw_diff > 0.0 ? ACTION::TURN_LEFT : ACTION::TURN_RIGHT;
  }

  ROS_INFO_THROTTLE(1.0,
      "[FAILOVER] close docking lock cand=%.2f stop=%.2f local=%.2f yaw_diff=%.2f action=MOVE_FORWARD",
      dist_to_target, subgoal_dist, docking_dist, yaw_diff);
  return ACTION::MOVE_FORWARD;
}

int ExplorationFSM::callLegacyPlannerStep(
    double now, const Vector2d& current_pos, double current_yaw, int& final_res)
{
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

  static const int kRescueScanBurst[] = {
    ACTION::TURN_LEFT, ACTION::TURN_LEFT, ACTION::TURN_RIGHT, ACTION::TURN_RIGHT
  };
  static constexpr int kRescueScanBurstSize =
      sizeof(kRescueScanBurst) / sizeof(kRescueScanBurst[0]);
  if (search_scan_active_ && search_scan_frontier_adr_ == -1) {
    const int burst_step = std::min(search_scan_step_, kRescueScanBurstSize - 1);
    const int action = kRescueScanBurst[burst_step];
    search_scan_step_++;
    if (search_scan_step_ >= kRescueScanBurstSize) {
      search_scan_active_ = false;
      frontier_scan_budget_[search_scan_frontier_adr_]++;
    }
    return action;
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
    if (executive_state_ == ExecutiveState::SEARCH) {
      const int rescue_candidate_id = selectBestCandidate(now, true);
      const ObjectCandidate* rescue_candidate =
          rescue_candidate_id >= 0 ? getCandidate(rescue_candidate_id) : nullptr;
      if (rescue_candidate != nullptr &&
          (hasDominantCandidateEvidence(
               *rescue_candidate, adaptive_params_, isRecoveryPriorityTarget(current_target_label_)) ||
           hasRescueCandidateEvidence(
               *rescue_candidate, adaptive_params_, isRecoveryPriorityTarget(current_target_label_)))) {
        legacy_fallback_mode_ = false;
        executive_failover_count_ = 0;
        suspect_candidate_id_ = rescue_candidate_id;
        transitionExecutiveState(ExecutiveState::SUSPECT, "LEGACY no-frontier rescue candidate");
        return executeSuspectState(now, current_pos, current_yaw, final_res);
      }
      const bool allow_global_rescue_scan =
          frontier_scan_budget_[-1] < std::max(1, adaptive_params_.frontier_scan_budget_per_cluster) &&
          (shouldUseRoomPrior() || isRecoveryPriorityTarget(current_target_label_) ||
              rescue_candidate_id >= 0);
      if (allow_global_rescue_scan) {
        search_scan_active_ = true;
        search_scan_step_ = 0;
        search_scan_frontier_adr_ = -1;
        return kRescueScanBurst[search_scan_step_++];
      }
    }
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
    
    const int max_escape_attempts = 8;
    if (episode_history_.escape_attempts < max_escape_attempts) {
      fd_->stucking_action_count_ = 0;
      fd_->stucking_next_pos_count_ = 0;
      static const int kEscapeActions[] = { ACTION::TURN_LEFT, ACTION::TURN_RIGHT,
        ACTION::MOVE_FORWARD, ACTION::TURN_LEFT, ACTION::MOVE_FORWARD, ACTION::TURN_RIGHT,
        ACTION::MOVE_FORWARD, ACTION::MOVE_FORWARD };
      const int escape_idx = std::min(
          episode_history_.escape_attempts - 1,
          static_cast<int>(sizeof(kEscapeActions) / sizeof(kEscapeActions[0])) - 1);
      const int escape_action = kEscapeActions[escape_idx];
      ROS_WARN("[Adaptive] Attempting escape action %d (attempt %d/%d)", escape_action,
          episode_history_.escape_attempts, max_escape_attempts);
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
  const bool recovery_priority_target = isRecoveryPriorityTarget(current_target_label_);
  
  int target_count = 0;
  double best_age = 999.0;
  bool strong_candidate_present = false;
  for (const auto& c : object_memory_) {
    if (isCandidateViable(c, now, false)) {
      target_count++;
      double age = now - c.last_seen_time;
      if (age < best_age) best_age = age;
      const bool strong_recent_candidate =
          age <= std::max(1.0, adaptive_params_.candidate_freshness * (recovery_priority_target ? 0.75 : 0.5)) &&
          hasDominantCandidateEvidence(c, adaptive_params_, recovery_priority_target);
      strong_candidate_present = strong_candidate_present || strong_recent_candidate;
    }
  }
  if (adaptive_params_.benchmark_mode) {
    ROS_INFO_THROTTLE(1.0,
        "[Executive SEARCH] legacy=%d failover=%d targets=%d best_age=%.2f mem=%d room=%s",
        legacy_fallback_mode_, executive_failover_count_, target_count, best_age,
        (int)object_memory_.size(), current_target_room_.c_str());
  }
  else {
    ROS_WARN_THROTTLE(0.5,
        "[Executive SEARCH] legacy=%d failover=%d targets=%d best_age=%.2f mem=%d room=%s",
        legacy_fallback_mode_, executive_failover_count_, target_count, best_age,
        (int)object_memory_.size(), current_target_room_.c_str());
  }

  const bool early_object_handover =
      target_count > 0 && (strong_candidate_present ||
                           (target_count >= 2 &&
                            best_age <= std::max(0.8, adaptive_params_.candidate_freshness * 0.4)));

  if (legacy_fallback_mode_ &&
      ((episode_history_.step_count > adaptive_params_.legacy_to_executive_steps && target_count > 0) ||
       early_object_handover)) {
    legacy_fallback_mode_ = false;
    ROS_WARN("[Executive] Auto-transition from legacy to executive after %d steps (threshold=%d) with %d targets%s",
        episode_history_.step_count, adaptive_params_.legacy_to_executive_steps, target_count,
        early_object_handover ? " [early object handover]" : "");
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
    if (!isCandidateViable(candidate, now, true))
      continue;
    double priority = computeCandidatePriority(candidate, now);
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
  double suspect_threshold = std::max(0.02, base_thresh);
  if (recovery_priority_target)
    suspect_threshold = std::max(0.015, suspect_threshold - 0.01);
  ROS_WARN_THROTTLE(1.0, "[Executive SEARCH detail] recent=%d priority=%.3f threshold=%.3f",
      recent_candidate, best_recent_priority, suspect_threshold);
  for (auto& candidate : object_memory_) {
    if (candidate.id == recent_candidate)
      candidate.ranking_persistence++;
    else
      candidate.ranking_persistence = 0;
  }
  const bool force_suspect_by_step =
      (recent_candidate >= 0 && episode_history_.step_count >= adaptive_params_.search_force_suspect_step);
  const ObjectCandidate* recent_candidate_ptr =
      recent_candidate >= 0 ? getCandidate(recent_candidate) : nullptr;
  const bool recent_candidate_dominant =
      recent_candidate_ptr != nullptr &&
      hasDominantCandidateEvidence(*recent_candidate_ptr, adaptive_params_, recovery_priority_target);
  const bool persistent_top_candidate =
      recent_candidate_ptr != nullptr &&
      recent_candidate_ptr->ranking_persistence >=
          std::max(1, adaptive_params_.suspect_persistence_ticks - (recovery_priority_target ? 1 : 0));
  if (recent_candidate >= 0 &&
      (((best_recent_priority >= suspect_threshold || recent_candidate_dominant) &&
           persistent_top_candidate) ||
          force_suspect_by_step)) {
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
      int fallback_candidate = selectBestCandidate(now, true);
      const ObjectCandidate* candidate_ptr =
          fallback_candidate >= 0 ? getCandidate(fallback_candidate) : nullptr;
      if (candidate_ptr != nullptr &&
          (hasDominantCandidateEvidence(*candidate_ptr, adaptive_params_, recovery_priority_target) ||
           hasRescueCandidateEvidence(*candidate_ptr, adaptive_params_, recovery_priority_target))) {
        legacy_fallback_mode_ = false;
        executive_failover_count_ = 0;
        suspect_candidate_id_ = fallback_candidate;
        transitionExecutiveState(ExecutiveState::SUSPECT, "SEARCH frontier fallback candidate");
        return executeSuspectState(now, current_pos, current_yaw, final_res);
      }
      const bool allow_global_rescue_scan =
          frontier_scan_budget_[-1] < std::max(1, adaptive_params_.frontier_scan_budget_per_cluster) &&
          (shouldUseRoomPrior() || recovery_priority_target || fallback_candidate >= 0);
      if (allow_global_rescue_scan) {
        search_scan_active_ = true;
        search_scan_step_ = 1;
        search_scan_frontier_adr_ = -1;
        return ACTION::TURN_LEFT;
      }
      legacy_fallback_mode_ = true;
      return callLegacyPlannerStep(now, current_pos, current_yaw, final_res);
    }
    startCommitment(now, current_pos, decision);
  }

  ROS_ASSERT_MSG(current_subgoal_.valid, "SEARCH state requires a valid subgoal.");
  ROS_ASSERT_MSG(!spin_budget_exceeded || distanceToSubgoal(current_subgoal_, current_pos) >= min_translation,
      "SEARCH state violated spin budget translational constraint.");

  static const int kScanBurst[] = {
    ACTION::TURN_LEFT, ACTION::TURN_LEFT, ACTION::TURN_RIGHT, ACTION::TURN_RIGHT
  };
  static constexpr int kScanBurstSize = sizeof(kScanBurst) / sizeof(kScanBurst[0]);
  if (search_scan_active_) {
    const int burst_step = std::min(search_scan_step_, kScanBurstSize - 1);
    const int action = kScanBurst[burst_step];
    search_scan_step_++;
    if (search_scan_step_ >= kScanBurstSize) {
      search_scan_active_ = false;
      frontier_scan_budget_[search_scan_frontier_adr_]++;
    }
    return action;
  }

  if (current_subgoal_.type == SubgoalType::FRONTIER && shouldUseRoomPrior()) {
    Eigen::Vector2i frontier_idx;
    expl_manager_->sdf_map_->posToIndex(current_subgoal_.position, frontier_idx);
    const int frontier_adr = expl_manager_->sdf_map_->toAddress(frontier_idx);
    const int used_budget = frontier_scan_budget_[frontier_adr];
    const double room_bonus = computeFrontierRoomBonus(current_subgoal_.position);
    if (room_bonus >= adaptive_params_.room_prior_frontier_bonus * 0.35 &&
        used_budget < adaptive_params_.frontier_scan_budget_per_cluster) {
      search_scan_active_ = true;
      search_scan_step_ = 0;
      search_scan_frontier_adr_ = frontier_adr;
      return kScanBurst[search_scan_step_++];
    }
  }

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
  const int top_candidate_id = selectBestCandidate(now, true);
  const bool still_top_candidate = (top_candidate_id == candidate->id);
  const bool has_fresh_confirmation =
      (candidate->last_seen_time > executive_state_enter_time_ - 1e-3) ||
      hasRecentDetection(suspect_candidate_id_, now) || candidate->recent_confirmation_count >= 2;
  const bool persistent_top_candidate =
      still_top_candidate &&
      candidate->ranking_persistence >= adaptive_params_.suspect_persistence_ticks;
  if ((has_fresh_confirmation || persistent_top_candidate) &&
      candidate->consistency_score >= adaptive_params_.candidate_consistency_min) {
    candidate->confidence = std::min(1.0, candidate->confidence + ExecutiveConstants::ALPHA);
    legacy_fallback_mode_ = false;
    executive_failover_count_ = 0;
    active_candidate_id_ = candidate->id;
    transitionExecutiveState(ExecutiveState::APPROACH,
        has_fresh_confirmation ? "SUSPECT fresh confirmation" : "SUSPECT persistent top-1");
    return executeApproachState(now, current_pos, current_yaw, final_res);
  }

  if (suspect_state_steps >= adaptive_params_.suspect_persistence_ticks && !has_fresh_confirmation &&
      top_candidate_id >= 0 && top_candidate_id != candidate->id) {
    suspect_candidate_id_ = top_candidate_id;
    transitionExecutiveState(ExecutiveState::SEARCH, "SUSPECT lost top candidate");
    return executeSearchState(now, current_pos, current_yaw, final_res);
  }

  if ((now - executive_state_enter_time_) > adaptive_params_.t_suspect) {
    candidate->confidence *= ExecutiveConstants::DECAY_FACTOR;
    transitionExecutiveState(ExecutiveState::SEARCH, "SUSPECT timeout");
    return executeSearchState(now, current_pos, current_yaw, final_res);
  }

  SubgoalDecision decision;
  if (!findApproachSubgoal(suspect_candidate_id_, current_pos, decision)) {
    executive_failover_count_++;
    markCandidateFailure(*candidate, now, true);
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
      markCandidateFailure(*candidate, now, true);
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
    markCandidateFailure(*candidate, now, true);
    addFailedSubgoalPenalty(candidate->position);
    transitionExecutiveState(ExecutiveState::FAILOVER, "APPROACH stalled");
    return executeFailoverState(now, current_pos, current_yaw, final_res);
  }

  Vector2d target_point = candidate->position;
  getCandidateTargetPoint(active_candidate_id_, current_pos, target_point);
  double dist_to_cand = (current_pos - target_point).norm();
  const bool recovery_priority_target = isRecoveryPriorityTarget(current_target_label_);
  const bool sticky_candidate =
      recovery_priority_target && hasDominantCandidateEvidence(*candidate, adaptive_params_, true);
  candidate->best_verify_distance = std::min(candidate->best_verify_distance, dist_to_cand);
  const int approach_state_steps = std::max(0, episode_history_.step_count - executive_state_enter_step_);
  const bool force_verify_by_step = approach_state_steps >= adaptive_params_.approach_force_verify_step;
  const double verify_trigger_radius = adaptive_params_.verify_radius +
                                       (force_verify_by_step ? adaptive_params_.approach_verify_extra_radius : 0.0);
  const double progress_margin = adaptive_params_.approach_progress_epsilon;
  if (!std::isfinite(candidate_progress_best_distance_) ||
      dist_to_cand + progress_margin < candidate_progress_best_distance_) {
    candidate_progress_best_distance_ = dist_to_cand;
    candidate_progress_nonimprove_count_ = 0;
  }
  else if (approach_state_steps >= 6 && dist_to_cand > verify_trigger_radius + 0.20) {
    candidate_progress_nonimprove_count_++;
  }
  const int max_nonprogress_steps = adaptive_params_.approach_progress_window +
                                    (sticky_candidate ? 4 : 0) +
                                    ((sticky_candidate &&
                                      dist_to_cand <= verify_trigger_radius + 0.25)
                                            ? 2
                                            : 0);
  if (adaptive_params_.benchmark_mode) {
    ROS_INFO_THROTTLE(1.0,
        "[APPROACH] dist=%.2f best=%.2f trigger_r=%.2f stall=%d nonprogress=%d steps=%d",
        dist_to_cand, candidate_progress_best_distance_, verify_trigger_radius, subgoal_stall_count_,
        candidate_progress_nonimprove_count_, approach_state_steps);
  }
  else {
    ROS_WARN_THROTTLE(1.0,
        "[APPROACH] dist=%.2f best=%.2f verify_r=%.2f trigger_r=%.2f stall=%d nonprogress=%d steps=%d",
        dist_to_cand, candidate_progress_best_distance_, adaptive_params_.verify_radius,
        verify_trigger_radius, subgoal_stall_count_, candidate_progress_nonimprove_count_,
        approach_state_steps);
  }
  if (candidate_progress_nonimprove_count_ >= max_nonprogress_steps) {
    if (sticky_candidate && dist_to_cand <= verify_trigger_radius + 0.25) {
      transitionExecutiveState(ExecutiveState::VERIFY, "APPROACH sticky nonprogress -> verify");
      return executeVerifyState(now, current_pos, current_yaw, final_res);
    }
    markCandidateFailure(*candidate, now, false);
    addFailedSubgoalPenalty(candidate->position);
    transitionExecutiveState(ExecutiveState::FAILOVER, "APPROACH nonprogress");
    return executeFailoverState(now, current_pos, current_yaw, final_res);
  }

  // 【新增】直接转换到SUCCESS的条件（针对低机位相机）
  if (dist_to_cand <= 1.00 && candidate->target_observation_count >= 10) {
    verify_detection_confirmed_ = true;
    candidate->consecutive_failures = 0;
    candidate->recent_confirmation_count = std::max(candidate->recent_confirmation_count, 2);
    recordDetectionResult(true);
    final_res = FINAL_RESULT::REACH_OBJECT;
    transitionExecutiveState(ExecutiveState::SUCCESS, "APPROACH direct success for low-camera");
    return ACTION::STOP;
  }

  if (dist_to_cand < verify_trigger_radius) {
    transitionExecutiveState(ExecutiveState::VERIFY, "APPROACH close to candidate");
    return executeVerifyState(now, current_pos, current_yaw, final_res);
  }

  const bool stalled_on_subgoal =
      subgoal_stall_count_ >= 2 && commitmentSatisfied(now, current_pos);
  bool need_new_subgoal = !current_subgoal_.valid || current_subgoal_.candidate_id != active_candidate_id_ ||
                          distanceToSubgoal(current_subgoal_, current_pos) < adaptive_params_.subgoal_stall_distance * 0.6 ||
                          stalled_on_subgoal;
  if (need_new_subgoal) {
    SubgoalDecision decision;
    if (!findApproachSubgoal(active_candidate_id_, current_pos, decision)) {
      if (sticky_candidate && dist_to_cand <= verify_trigger_radius + 0.20) {
        transitionExecutiveState(ExecutiveState::VERIFY, "APPROACH sticky unreachable -> verify");
        return executeVerifyState(now, current_pos, current_yaw, final_res);
      }
      markCandidateFailure(*candidate, now, true);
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
  else if (current_subgoal_.valid) {
    Vector2d refined_pos;
    vector<Vector2d> refreshed_path;
    if (expl_manager_->searchPathCached(current_pos, current_subgoal_.position,
            ExplorationManager::PATH_MODE_APPROACH, adaptive_params_.astar_step,
            adaptive_params_.astar_tolerance, Astar2D::SAFETY_MODE::NORMAL, refined_pos,
            refreshed_path)) {
      current_subgoal_.position = refined_pos;
      current_subgoal_.path = refreshed_path;
    }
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

  Vector2d target_point = candidate->position;
  getCandidateTargetPoint(active_candidate_id_, current_pos, target_point);
  const double dist_to_candidate = (current_pos - target_point).norm();
  const double verify_recover_radius = adaptive_params_.verify_radius + adaptive_params_.approach_verify_extra_radius + 0.05;
  if (dist_to_candidate > verify_recover_radius) {
    transitionExecutiveState(ExecutiveState::APPROACH, "VERIFY too far -> approach");
    return executeApproachState(now, current_pos, current_yaw, final_res);
  }

  if (verify_window_start_time_ < 0.0) {
    verify_window_start_time_ = now;
    verify_start_target_obs_ = candidate->target_observation_count;
    verify_target_hits_ = 0;
    verify_itm_sum_ = 0.0;
    verify_itm_count_ = 0;
    verify_max_confidence_ = candidate->confidence;
    verify_best_distance_ = dist_to_candidate;
  }

  verify_best_distance_ = std::min(verify_best_distance_, dist_to_candidate);
  verify_max_confidence_ = std::max(verify_max_confidence_, candidate->confidence);
  verify_itm_sum_ += latest_itm_score_;
  verify_itm_count_++;
  verify_target_hits_ =
      std::max(verify_target_hits_, candidate->target_observation_count - verify_start_target_obs_);

  double itm_gate = itm_confirm_threshold_;
  if (candidate->target_observation_count >= 3 || candidate->confidence >= 0.45) {
    itm_gate -= 0.05;
  }
  itm_gate = std::max(adaptive_params_.verify_itm_gate_floor, itm_gate);
  const double verify_itm_avg =
      verify_itm_count_ > 0 ? (verify_itm_sum_ / static_cast<double>(verify_itm_count_)) : 0.0;
  const bool detected_during_verify =
      verify_target_hits_ >= 1 || candidate->recent_confirmation_count >= 1 ||
      candidate->last_seen_time >= verify_window_start_time_ - 1e-3;
  if (adaptive_params_.benchmark_mode) {
    ROS_INFO_THROTTLE(1.0,
        "[VERIFY] dist=%.2f hits=%d itm_avg=%.3f gate=%.3f conf=%.2f consistency=%.2f turn=%d",
        dist_to_candidate, verify_target_hits_, verify_itm_avg, itm_gate, candidate->confidence,
        candidate->consistency_score, verify_turn_count_);
  }
  else {
    ROS_WARN_THROTTLE(1.0,
        "[VERIFY] dist=%.2f hits=%d itm_avg=%.3f gate=%.3f conf=%.2f consistency=%.2f turn=%d",
        dist_to_candidate, verify_target_hits_, verify_itm_avg, itm_gate, candidate->confidence,
        candidate->consistency_score, verify_turn_count_);
  }

  // 【修改】移除 MOVE_FORWARD，只执行转向动作
  // 原因：MOVE_FORWARD 导致机器人远离目标，距离从 0.96m 增加到 1.14m
  // 新策略：只依赖历史证据和距离条件，当 dist <= 0.80m 时直接停止
  static const int kVerifySequence[] = { ACTION::TURN_LEFT, ACTION::TURN_LEFT, ACTION::TURN_RIGHT,
    ACTION::TURN_RIGHT, ACTION::TURN_DOWN, ACTION::TURN_UP, ACTION::TURN_LEFT,
    ACTION::TURN_RIGHT };
  static constexpr int kVerifySequenceSize = sizeof(kVerifySequence) / sizeof(kVerifySequence[0]);
  if (verify_turn_count_ < adaptive_params_.verify_turn_limit) {
    const int seq_idx = std::min(verify_turn_count_, kVerifySequenceSize - 1);
    verify_turn_count_++;
    return kVerifySequence[seq_idx];
  }

  // ========================================================================
  // 新增路径 0：强历史证据 + 轻量近距离确认（针对低机位相机优化）
  //
  // 设计思路：
  // 1. 远距离（1.0-0.8m）累积高质量证据时，相机视野好，检测稳定
  // 2. 近距离（<0.5m）低机位相机视野退化，检测不稳定
  // 3. 因此：信任远距离证据 + 近距离轻量确认，而不是过度依赖近距离
  //
  // 这条路径优先于原有的 3 条严格路径执行，如果不满足则回退到原路径
  // ========================================================================

  // 1. 判断是否有强历史证据（远距离累积的高质量观测）
  // 【极度放宽】针对低机位相机近距离感知严重退化
  bool strong_historical_evidence =
      candidate->target_observation_count >= 3 &&           // 历史观测次数 >= 3（放宽：4→3）
      candidate->confidence >= 0.35 &&                      // 历史置信度 >= 0.35（放宽：0.50→0.35）
      candidate->consistency_score >= 0.20 &&               // 观测一致性 >= 0.20（放宽：0.30→0.20）
      candidate->itm_score_ema >= 0.05;                     // ITM 历史均值 >= 0.05（放宽：0.10→0.05）

  // 2. 判断近距离是否达到（只看距离，不看其他条件）
  // 【极度简化】只要历史证据强 + 距离达到，就直接停止
  bool light_verify_confirm =
      verify_best_distance_ <= 1.00;                        // 只要靠近到 1.0m 以内即可

  // 3. 如果两个条件都满足，直接成功
  if (strong_historical_evidence && light_verify_confirm) {
    verify_detection_confirmed_ = true;
    candidate->consecutive_failures = 0;
    candidate->recent_confirmation_count = std::max(candidate->recent_confirmation_count, 2);
    recordDetectionResult(true);
    final_res = FINAL_RESULT::REACH_OBJECT;
    transitionExecutiveState(ExecutiveState::SUCCESS,
        "VERIFY adaptive low-camera: strong historical + light confirm");

    ROS_WARN("[VERIFY] Adaptive low-camera SUCCESS: "
             "hist_obs=%d conf=%.2f consistency=%.2f itm_ema=%.3f | "
             "verify_hits=%d verify_itm_avg=%.3f dist=%.2f",
        candidate->target_observation_count, candidate->confidence,
        candidate->consistency_score, candidate->itm_score_ema,
        verify_target_hits_, verify_itm_avg, verify_best_distance_);

    return ACTION::STOP;
  }

  // ========================================================================
  // 如果新路径不满足，继续执行原有的 3 条严格路径（保持向后兼容）
  // ========================================================================

  const bool conservative_target = isConservativeTarget(current_target_label_);
  const bool recovery_priority_target = isRecoveryPriorityTarget(current_target_label_);
  const int confirm_hits_gate = 2;
  const double confirm_conf_gate =
      std::max(adaptive_params_.verify_confirm_confidence, conservative_target ? 0.50 : 0.34);
  const int confirm_obs_gate = std::max(adaptive_params_.verify_confirm_obs, conservative_target ? 3 : 2);
  const double confirm_itm_gate =
      std::max(adaptive_params_.verify_itm_gate_floor, conservative_target ? 0.22 : itm_gate - 0.02);
  const bool close_consistent_override =
      !conservative_target &&
      verify_best_distance_ <= adaptive_params_.verify_radius * 0.80 &&
      candidate->target_observation_count >= confirm_obs_gate + 2 &&
      verify_max_confidence_ >= std::max(adaptive_params_.verify_confirm_confidence, confirm_conf_gate - 0.04) &&
      candidate->consistency_score >= adaptive_params_.candidate_consistency_min + 0.05;
  const bool conservative_close_confirm =
      conservative_target &&
      verify_best_distance_ <= adaptive_params_.confirmed_near_stop_radius + 0.03 &&
      candidate->target_observation_count >= confirm_obs_gate + 6 &&
      verify_max_confidence_ >= confirm_conf_gate &&
      candidate->consistency_score >= adaptive_params_.candidate_consistency_min + 0.05;
  const bool recovery_close_confirm =
      recovery_priority_target &&
      verify_best_distance_ <= adaptive_params_.confirmed_near_stop_radius + 0.04 &&
      candidate->target_observation_count >= confirm_obs_gate + 3 &&
      candidate->target_observation_count >= candidate->non_target_observation_count + 3 &&
      verify_max_confidence_ >=
          std::max(adaptive_params_.verify_confirm_confidence, confirm_conf_gate - 0.05) &&
      candidate->consistency_score >=
          std::max(0.48, adaptive_params_.candidate_consistency_min - 0.03) &&
      verify_itm_avg >= std::max(adaptive_params_.verify_itm_gate_floor + 0.02, confirm_itm_gate - 0.06);
  const bool verify_confirmed = detected_during_verify && verify_target_hits_ >= confirm_hits_gate &&
                                verify_best_distance_ <=
                                    (conservative_target ? adaptive_params_.confirmed_near_stop_radius
                                                         : adaptive_params_.verify_radius) &&
                                candidate->consistency_score >= adaptive_params_.candidate_consistency_min &&
                                verify_max_confidence_ >= confirm_conf_gate &&
                                candidate->target_observation_count >= confirm_obs_gate &&
                                candidate->target_observation_count > candidate->non_target_observation_count &&
                                (verify_itm_avg >= confirm_itm_gate ||
                                 close_consistent_override ||
                                 conservative_close_confirm ||
                                 recovery_close_confirm);
  if (verify_confirmed) {
    verify_detection_confirmed_ = true;
    candidate->consecutive_failures = 0;
    candidate->recent_confirmation_count = std::max(candidate->recent_confirmation_count, 2);
    recordDetectionResult(true);
    ROS_WARN("[VERIFY] Window confirmed (dist=%.2f hits=%d itm_avg=%.3f best=%.2f)",
        dist_to_candidate, verify_target_hits_, verify_itm_avg, verify_best_distance_);
    const bool direct_close_verified_stop =
        verify_best_distance_ <= adaptive_params_.confirmed_near_stop_radius + 0.03 &&
        candidate->target_observation_count >=
            confirm_obs_gate + (conservative_target ? 4 : (recovery_priority_target ? 3 : 2)) &&
        candidate->target_observation_count >= candidate->non_target_observation_count + 2 &&
        (conservative_target || recovery_priority_target ||
         verify_itm_avg >= adaptive_params_.verify_itm_gate_floor + 0.02 ||
         candidate->consistency_score >= adaptive_params_.candidate_consistency_min + 0.10);
    if (direct_close_verified_stop) {
      final_res = FINAL_RESULT::REACH_OBJECT;
      transitionExecutiveState(ExecutiveState::SUCCESS, "VERIFY direct close verified stop");
      ROS_WARN("[VERIFY] Direct close verified stop triggered (dist=%.2f hits=%d obs=%d conf=%.2f itm_avg=%.3f)",
          dist_to_candidate, verify_target_hits_, candidate->target_observation_count,
          candidate->confidence, verify_itm_avg);
      return ACTION::STOP;
    }
    // Keep the short-window VERIFY confirmation, but delegate the last meters
    // to the simpler legacy control path. The experimental FINAL_APPROACH
    // branch added in the working tree regressed stability and caused fatal
    // state-machine assertions during long evaluations.
    legacy_fallback_mode_ = true;
    transitionExecutiveState(ExecutiveState::FAILOVER, "VERIFY confirmed -> legacy");
    return callLegacyPlannerStep(now, current_pos, current_yaw, final_res);
  }

  const double late_stop_itm_gate = std::max(
      std::max(0.28, itm_gate + std::max(0.02, adaptive_params_.late_stop_itm_margin)),
      adaptive_params_.verify_itm_gate_floor + 0.10);
  const double late_stop_radius = std::min(
      adaptive_params_.verify_radius, adaptive_params_.verify_radius + adaptive_params_.late_stop_extra_radius);
  if (!conservative_target && episode_history_.step_count > adaptive_params_.late_stop_min_step &&
      verify_target_hits_ >= 2 && verify_best_distance_ < late_stop_radius &&
      candidate->confidence >= std::max(adaptive_params_.late_stop_confidence, 0.62) &&
      candidate->target_observation_count >= std::max(adaptive_params_.late_stop_obs, 5) &&
      candidate->target_observation_count > candidate->non_target_observation_count + 1 &&
      verify_itm_avg >= late_stop_itm_gate) {
    verify_detection_confirmed_ = true;
    recordDetectionResult(true);
    final_res = FINAL_RESULT::REACH_OBJECT;
    transitionExecutiveState(ExecutiveState::SUCCESS, "VERIFY late relaxed stop");
    ROS_WARN("[VERIFY] Late relaxed stop triggered (step=%d dist=%.2f conf=%.2f obs=%d itm_avg=%.3f)",
        episode_history_.step_count, dist_to_candidate, candidate->confidence,
        candidate->target_observation_count, verify_itm_avg);
    return ACTION::STOP;
  }
  if (recovery_priority_target &&
      episode_history_.step_count > std::max(180, adaptive_params_.late_stop_min_step - 80) &&
      verify_target_hits_ >= 2 &&
      verify_best_distance_ <= adaptive_params_.confirmed_near_stop_radius + 0.02 &&
      candidate->target_observation_count >= std::max(5, adaptive_params_.late_stop_obs + 2) &&
      candidate->target_observation_count >= candidate->non_target_observation_count + 3 &&
      candidate->confidence >= std::max(0.50, adaptive_params_.late_stop_confidence + 0.02) &&
      verify_itm_avg >= std::max(adaptive_params_.verify_itm_gate_floor + 0.04, itm_gate)) {
    verify_detection_confirmed_ = true;
    recordDetectionResult(true);
    final_res = FINAL_RESULT::REACH_OBJECT;
    transitionExecutiveState(ExecutiveState::SUCCESS, "VERIFY recovery-target late stop");
    ROS_WARN("[VERIFY] Recovery-target late stop triggered (step=%d dist=%.2f conf=%.2f obs=%d itm_avg=%.3f)",
        episode_history_.step_count, dist_to_candidate, candidate->confidence,
        candidate->target_observation_count, verify_itm_avg);
    return ACTION::STOP;
  }

  markCandidateFailure(*candidate, now, false);
  addFailedSubgoalPenalty(candidate->position);
  recordDetectionResult(false);
  transitionExecutiveState(ExecutiveState::FAILOVER, "VERIFY failed");
  return executeFailoverState(now, current_pos, current_yaw, final_res);
}


int ExplorationFSM::executeFinalApproachState(
    double now, const Vector2d& current_pos, double current_yaw, int& final_res)
{
  final_res = FINAL_RESULT::SEARCH_OBJECT;

  ObjectCandidate* candidate = getCandidate(active_candidate_id_);
  if (candidate == nullptr || candidate->failed) {
    transitionExecutiveState(ExecutiveState::FAILOVER, "FINAL_APPROACH candidate missing");
    return executeFailoverState(now, current_pos, current_yaw, final_res);
  }

  const double dist_to_cand = (current_pos - candidate->position).norm();
  candidate->best_final_distance = std::min(candidate->best_final_distance, dist_to_cand);
  const int final_approach_state_steps = std::max(0, episode_history_.step_count - executive_state_enter_step_);
  const int final_approach_step_budget =
      std::max(48, adaptive_params_.approach_force_verify_step + 22);
  const bool confirmation_fresh =
      (now - candidate->last_seen_time) <= std::max(adaptive_params_.candidate_freshness, 2.5);
  if (dist_to_cand <= adaptive_params_.confirmed_near_stop_radius && confirmation_fresh)
    final_approach_close_count_++;
  else
    final_approach_close_count_ = 0;

  const double final_progress_margin = adaptive_params_.final_progress_epsilon;
  if (!std::isfinite(candidate_progress_best_distance_) ||
      dist_to_cand + final_progress_margin < candidate_progress_best_distance_) {
    candidate_progress_best_distance_ = dist_to_cand;
    candidate_progress_nonimprove_count_ = 0;
  }
  else if (final_approach_state_steps >= 2 && dist_to_cand > adaptive_params_.confirmed_stop_radius + 0.05) {
    candidate_progress_nonimprove_count_++;
  }

  const bool close_progress_protected =
      dist_to_cand <= 0.45 && dist_to_cand <= candidate_progress_best_distance_ + final_progress_margin;
  const bool close_hold_locked =
      dist_to_cand <= 0.30 && final_approach_close_count_ >= adaptive_params_.final_close_hold_ticks;
  if (adaptive_params_.benchmark_mode) {
    ROS_INFO_THROTTLE(1.0,
        "[FINAL_APPROACH] dist=%.2f best=%.2f lock=%d close=%d nonprogress=%d hold=%d age=%.2f",
        dist_to_cand, candidate_progress_best_distance_, final_stop_point_locked_,
        final_approach_close_count_, candidate_progress_nonimprove_count_, close_hold_locked,
        now - candidate->last_seen_time);
  }
  else {
    ROS_WARN_THROTTLE(1.0,
        "[FINAL_APPROACH] dist=%.2f best=%.2f stop_r=%.2f near_r=%.2f near_count=%d stall=%d nonprogress=%d age=%.2f",
        dist_to_cand, candidate_progress_best_distance_, adaptive_params_.confirmed_stop_radius,
        adaptive_params_.confirmed_near_stop_radius, final_approach_close_count_, subgoal_stall_count_,
        candidate_progress_nonimprove_count_, now - candidate->last_seen_time);
  }

  const bool conservative_target = isConservativeTarget(current_target_label_);
  const bool generous_target = isGenerousTarget(current_target_label_);
  const double close_stop_itm_gate = std::max(conservative_target ? 0.34 : 0.30, adaptive_params_.verify_itm_gate_floor + 0.10);
  const double close_stop_conf_gate = std::max(conservative_target ? 0.78 : 0.68, adaptive_params_.verify_confirm_confidence + (conservative_target ? 0.18 : 0.12));
  const int close_stop_obs_gate = std::max(conservative_target ? 8 : 6, adaptive_params_.verify_confirm_obs + (conservative_target ? 4 : 2));
  const bool close_stop_confirmed = confirmation_fresh &&
      latest_itm_score_ >= close_stop_itm_gate &&
      candidate->confidence >= close_stop_conf_gate &&
      candidate->target_observation_count >= close_stop_obs_gate &&
      candidate->target_observation_count > candidate->non_target_observation_count &&
      candidate->consistency_score >= adaptive_params_.candidate_consistency_min;
  if (dist_to_cand < adaptive_params_.confirmed_stop_radius) {
    if (close_stop_confirmed &&
        (!conservative_target || final_approach_close_count_ >= adaptive_params_.final_close_hold_ticks)) {
      final_res = FINAL_RESULT::REACH_OBJECT;
      transitionExecutiveState(ExecutiveState::SUCCESS, "FINAL_APPROACH reached candidate");
      ROS_WARN("[FINAL_APPROACH] Candidate reached (dist=%.2f), issuing STOP", dist_to_cand);
      return ACTION::STOP;
    }
    if (!close_hold_locked) {
      transitionExecutiveState(ExecutiveState::VERIFY, "FINAL_APPROACH close but weak confirmation");
      return executeVerifyState(now, current_pos, current_yaw, final_res);
    }
  }

  const int max_final_nonprogress = adaptive_params_.final_progress_window;
  if (candidate_progress_nonimprove_count_ >= max_final_nonprogress && !close_progress_protected &&
      !close_hold_locked) {
    markCandidateFailure(*candidate, now, false);
    addFailedSubgoalPenalty(candidate->position);
    transitionExecutiveState(ExecutiveState::FAILOVER, "FINAL_APPROACH nonprogress");
    return executeFailoverState(now, current_pos, current_yaw, final_res);
  }

  const double sustained_stop_itm_gate = std::max(0.35, adaptive_params_.verify_itm_gate_floor + 0.12);
  const double sustained_stop_radius = generous_target ? adaptive_params_.confirmed_near_stop_radius : std::min(adaptive_params_.confirmed_near_stop_radius, 0.25);
  if (dist_to_cand <= sustained_stop_radius &&
      final_approach_close_count_ >= std::max(8, adaptive_params_.confirmed_near_stop_steps) &&
      latest_itm_score_ >= sustained_stop_itm_gate &&
      candidate->confidence >= std::max(0.70, adaptive_params_.verify_confirm_confidence + 0.10) &&
      candidate->target_observation_count >= std::max(8, adaptive_params_.verify_confirm_obs + 3) &&
      candidate->target_observation_count > candidate->non_target_observation_count * 2) {
    final_res = FINAL_RESULT::REACH_OBJECT;
    transitionExecutiveState(ExecutiveState::SUCCESS, "FINAL_APPROACH sustained near stop");
    ROS_WARN("[FINAL_APPROACH] Sustained near stop triggered (dist=%.2f count=%d itm=%.3f)",
        dist_to_cand, final_approach_close_count_, latest_itm_score_);
    return ACTION::STOP;
  }

  const bool verification_is_stale =
      (now - candidate->last_seen_time) > std::max(adaptive_params_.candidate_freshness, 2.5);
  if (verification_is_stale && dist_to_cand < adaptive_params_.verify_radius + adaptive_params_.approach_verify_extra_radius) {
    transitionExecutiveState(ExecutiveState::VERIFY, "FINAL_APPROACH stale confirmation");
    return executeVerifyState(now, current_pos, current_yaw, final_res);
  }

  if (final_approach_state_steps >= final_approach_step_budget &&
      dist_to_cand > adaptive_params_.confirmed_near_stop_radius && !close_progress_protected) {
    markCandidateFailure(*candidate, now, false);
    addFailedSubgoalPenalty(candidate->position);
    transitionExecutiveState(ExecutiveState::FAILOVER, "FINAL_APPROACH budget exceeded");
    ROS_WARN("[FINAL_APPROACH] Budget exceeded after %d steps (dist=%.2f conf=%.2f obs=%d), switching away",
        final_approach_state_steps, dist_to_cand, candidate->confidence, candidate->target_observation_count);
    return executeFailoverState(now, current_pos, current_yaw, final_res);
  }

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
      markCandidateFailure(*candidate, now, false);
      addFailedSubgoalPenalty(candidate->position);
      transitionExecutiveState(ExecutiveState::FAILOVER, "FINAL_APPROACH stalled after recovery");
      return executeFailoverState(now, current_pos, current_yaw, final_res);
    }
  }

  if (subgoal_stall_count_ >= adaptive_params_.approach_stall_trigger_count + 2) {
    approach_recovery_active_ = true;
    approach_recovery_step_ = 0;
    int recovery_action = runApproachRecovery();
    if (recovery_action != ACTION::STOP) {
      return recovery_action;
    }
    approach_recovery_active_ = false;
    approach_recovery_step_ = 0;
    markCandidateFailure(*candidate, now, false);
    addFailedSubgoalPenalty(candidate->position);
    transitionExecutiveState(ExecutiveState::FAILOVER, "FINAL_APPROACH stalled");
    return executeFailoverState(now, current_pos, current_yaw, final_res);
  }

  bool need_new_subgoal = !final_stop_point_locked_ || !current_subgoal_.valid ||
                          current_subgoal_.candidate_id != active_candidate_id_;
  bool stop_point_invalid = false;
  if (!need_new_subgoal && !close_hold_locked) {
    if (!expl_manager_->sdf_map_->isInMap(current_subgoal_.position) ||
        expl_manager_->sdf_map_->getInflateOccupancy(current_subgoal_.position) == 1 ||
        expl_manager_->sdf_map_->getOccupancy(current_subgoal_.position) == SDFMap2D::UNKNOWN) {
      stop_point_invalid = true;
    }
    else {
      Vector2d refined_pos;
      vector<Vector2d> refreshed_path;
      const bool path_valid = expl_manager_->searchPathCached(current_pos, current_subgoal_.position,
          ExplorationManager::PATH_MODE_FINAL_STOP, 0.05, 0.03, Astar2D::SAFETY_MODE::NORMAL,
          refined_pos, refreshed_path);
      if (path_valid) {
        current_subgoal_.position = refined_pos;
        current_subgoal_.path = refreshed_path;
      }
      else {
        stop_point_invalid = true;
      }
    }

    const bool target_distance_worsening =
        candidate_progress_nonimprove_count_ >= max_final_nonprogress && dist_to_cand > 0.45;
    if (target_distance_worsening && !close_progress_protected) {
      stop_point_invalid = true;
    }
    if (stop_point_invalid && (close_progress_protected || close_hold_locked)) {
      stop_point_invalid = false;
      ROS_WARN_THROTTLE(1.0,
          "[FINAL_APPROACH] keep locked stop point under close-range progress protection");
    }
    need_new_subgoal = need_new_subgoal || stop_point_invalid;
  }

  if (need_new_subgoal) {
    SubgoalDecision decision;
    if (!findFinalStopPointSubgoal(now, current_pos, current_yaw, *candidate, decision)) {
      if (current_subgoal_.valid && (close_progress_protected || close_hold_locked)) {
        decision = current_subgoal_;
      }
      else {
        current_subgoal_ = SubgoalDecision();
        final_stop_point_locked_ = false;
        transitionExecutiveState(ExecutiveState::APPROACH,
            stop_point_invalid ? "FINAL stop invalid -> approach" : "FINAL stop unavailable -> approach");
        return executeApproachState(now, current_pos, current_yaw, final_res);
      }
    }
    startCommitment(now, current_pos, decision);
    final_stop_point_locked_ = true;
  }

  expl_manager_->ed_->next_pos_ = current_subgoal_.position;
  expl_manager_->ed_->next_best_path_ = current_subgoal_.path;
  return planActionFromSubgoal(current_subgoal_, current_pos, current_yaw);
}

int ExplorationFSM::executeFailoverState(
    double now, const Vector2d& current_pos, double current_yaw, int& final_res)
{
  if (legacy_fallback_mode_ && verify_detection_confirmed_ && active_candidate_id_ >= 0) {
    ObjectCandidate* candidate = getCandidate(active_candidate_id_);
    if (candidate != nullptr && !candidate->failed) {
      Vector2d target_point = candidate->position;
      getCandidateTargetPoint(active_candidate_id_, current_pos, target_point);
      const double dist_to_candidate = (current_pos - target_point).norm();
      const bool conservative_target = isConservativeTarget(current_target_label_);
      const bool recovery_priority_target = isRecoveryPriorityTarget(current_target_label_);
      const bool confirmed_recent =
          (now - candidate->last_seen_time) <= std::max(adaptive_params_.candidate_freshness, 2.5);
      if (confirmed_recent &&
          dist_to_candidate <= adaptive_params_.verify_radius +
                                   adaptive_params_.approach_verify_extra_radius + 0.30) {
        const double verified_stop_radius =
            conservative_target ? FSMConstants::REACH_DISTANCE : std::max(FSMConstants::REACH_DISTANCE, adaptive_params_.confirmed_stop_radius + 0.04);
        if (dist_to_candidate <= verified_stop_radius &&
            candidate->target_observation_count >=
                adaptive_params_.verify_confirm_obs +
                    (conservative_target ? 4 : (recovery_priority_target ? 2 : 1)) &&
            candidate->confidence >=
                adaptive_params_.verify_confirm_confidence + (recovery_priority_target ? 0.02 : 0.05) &&
            candidate->consistency_score >=
                adaptive_params_.candidate_consistency_min + (recovery_priority_target ? 0.02 : 0.08) &&
            latest_itm_score_ >= std::max(adaptive_params_.verify_itm_gate_floor,
                conservative_target ? 0.24 : (recovery_priority_target ? 0.20 : 0.18))) {
          final_res = FINAL_RESULT::REACH_OBJECT;
          transitionExecutiveState(ExecutiveState::SUCCESS, "FAILOVER verified close stop");
          ROS_WARN("[FAILOVER] verified close stop dist=%.2f obs=%d conf=%.2f",
              dist_to_candidate, candidate->target_observation_count, candidate->confidence);
          return ACTION::STOP;
        }

        SubgoalDecision docking_decision;
        bool have_docking_subgoal =
            findFinalStopPointSubgoal(now, current_pos, current_yaw, *candidate, docking_decision);
        if (!have_docking_subgoal) {
          Vector2d refined_pos;
          vector<Vector2d> refined_path;
          if (expl_manager_->searchPathCached(current_pos, target_point,
                  ExplorationManager::PATH_MODE_OBJECT, adaptive_params_.confirmed_stop_radius, 0.05,
                  Astar2D::SAFETY_MODE::NORMAL, refined_pos, refined_path) &&
              !refined_path.empty()) {
            docking_decision.type = SubgoalType::CANDIDATE;
            docking_decision.candidate_id = active_candidate_id_;
            docking_decision.position = refined_pos;
            docking_decision.path = refined_path;
            docking_decision.valid = true;
            have_docking_subgoal = true;
          }
        }
        if (have_docking_subgoal && docking_decision.valid && !docking_decision.path.empty()) {
          current_subgoal_ = docking_decision;
          final_stop_point_locked_ = true;
          expl_manager_->ed_->next_pos_ = current_subgoal_.position;
          expl_manager_->ed_->next_best_path_ = current_subgoal_.path;
          const double stop_dist = distanceToSubgoal(current_subgoal_, current_pos);
          const double stop_offset = (current_subgoal_.position - candidate->position).norm();
          const int failover_state_steps =
              std::max(0, episode_history_.step_count - executive_state_enter_step_);
          const double failover_progress_margin =
              std::max(0.06, adaptive_params_.final_progress_epsilon * 0.6);

          const double max_reasonable_stop_dist =
              std::max(0.80,
                  dist_to_candidate +
                      std::max(recovery_priority_target ? 0.45 : 0.35,
                          adaptive_params_.confirmed_near_stop_radius));
          if (stop_dist > max_reasonable_stop_dist) {
            failover_bad_stop_count_++;
            ROS_WARN("[FAILOVER] rejecting far stop point dist=%.2f stop=%.2f offset=%.2f",
                dist_to_candidate, stop_dist, stop_offset);
            const int bad_stop_limit =
                std::max(6, adaptive_params_.final_progress_window + 1 + (recovery_priority_target ? 2 : 0));
            if (failover_bad_stop_count_ >= bad_stop_limit) {
              ROS_WARN("[FAILOVER] too many bad stop points for candidate id=%d (count=%d), forcing reselection",
                  candidate->id, failover_bad_stop_count_);
              markCandidateFailure(*candidate, now, true);
              addFailedSubgoalPenalty(current_subgoal_.position);
              current_subgoal_ = SubgoalDecision();
              final_stop_point_locked_ = false;
              verify_detection_confirmed_ = false;
              failover_bad_stop_count_ = 0;
              transitionExecutiveState(ExecutiveState::SEARCH, "FAILOVER bad stop points");
              return executeSearchState(now, current_pos, current_yaw, final_res);
            }
            addFailedSubgoalPenalty(current_subgoal_.position);
            current_subgoal_ = SubgoalDecision();
            final_stop_point_locked_ = false;
            candidate_progress_nonimprove_count_ = 0;
            candidate_progress_best_distance_ = dist_to_candidate;
            return callLegacyPlannerStep(now, current_pos, current_yaw, final_res);
          }
          failover_bad_stop_count_ = 0;

          if (!std::isfinite(candidate_progress_best_distance_) ||
              dist_to_candidate + failover_progress_margin < candidate_progress_best_distance_) {
            candidate_progress_best_distance_ = dist_to_candidate;
            candidate_progress_nonimprove_count_ = 0;
          }
          else if (failover_state_steps >= 3 &&
                   stop_dist > std::max(0.10, adaptive_params_.confirmed_stop_radius * 0.5)) {
            candidate_progress_nonimprove_count_++;
          }

          const int failover_reselect_window =
              std::max(4, adaptive_params_.final_progress_window + (recovery_priority_target ? 2 : 0));
          const int failover_close_step_budget =
              std::max(28, adaptive_params_.final_progress_window * 8 + (recovery_priority_target ? 12 : 0));
          if (failover_state_steps >= failover_close_step_budget &&
              dist_to_candidate > verified_stop_radius + 0.02) {
            if (recovery_priority_target && hasCloseRecoveryEvidence(*candidate, adaptive_params_) &&
                dist_to_candidate <= adaptive_params_.confirmed_near_stop_radius + 0.08) {
              transitionExecutiveState(ExecutiveState::VERIFY, "FAILOVER close docking budget -> verify");
              return executeVerifyState(now, current_pos, current_yaw, final_res);
            }
            ROS_WARN("[FAILOVER] close docking budget exceeded dist=%.2f best=%.2f stop=%.2f offset=%.2f",
                dist_to_candidate, candidate_progress_best_distance_, stop_dist, stop_offset);
            markCandidateFailure(*candidate, now, true);
            addFailedSubgoalPenalty(current_subgoal_.position);
            current_subgoal_ = SubgoalDecision();
            final_stop_point_locked_ = false;
            verify_detection_confirmed_ = false;
            transitionExecutiveState(ExecutiveState::SEARCH, "FAILOVER close docking budget");
            return executeSearchState(now, current_pos, current_yaw, final_res);
          }

          if (candidate_progress_nonimprove_count_ >= failover_reselect_window) {
            const Vector2d prev_stop = current_subgoal_.position;
            const double prev_stop_dist = distanceToSubgoal(current_subgoal_, current_pos);
            const double prev_stop_offset = (prev_stop - candidate->position).norm();
            addFailedSubgoalPenalty(prev_stop);
            SubgoalDecision refreshed_decision;
            if (findFinalStopPointSubgoal(now, current_pos, current_yaw, *candidate, refreshed_decision) &&
                refreshed_decision.valid && !refreshed_decision.path.empty() &&
                (refreshed_decision.position - prev_stop).norm() > 0.08) {
              const double refreshed_stop_dist =
                  distanceToSubgoal(refreshed_decision, current_pos);
              const double refreshed_stop_offset =
                  (refreshed_decision.position - candidate->position).norm();
              const bool materially_better =
                  refreshed_stop_dist + 0.05 < prev_stop_dist ||
                  refreshed_stop_offset + 0.03 < prev_stop_offset;
              if (!materially_better) {
                candidate_progress_nonimprove_count_ = 0;
                candidate_progress_best_distance_ = dist_to_candidate;
              } else {
              startCommitment(now, current_pos, refreshed_decision);
              final_stop_point_locked_ = true;
              candidate_progress_nonimprove_count_ = 0;
              candidate_progress_best_distance_ = dist_to_candidate;
              expl_manager_->ed_->next_pos_ = current_subgoal_.position;
              expl_manager_->ed_->next_best_path_ = current_subgoal_.path;
              ROS_WARN("[FAILOVER] close docking reselect stop point dist=%.2f old=(%.2f,%.2f) new=(%.2f,%.2f)",
                  dist_to_candidate, prev_stop(0), prev_stop(1),
                  current_subgoal_.position(0), current_subgoal_.position(1));
              }
            } else {
              candidate_progress_nonimprove_count_ = 0;
              candidate_progress_best_distance_ = dist_to_candidate;
            }
          }

          ROS_INFO_THROTTLE(1.0,
              "[FAILOVER] verified close docking dist=%.2f obs=%d conf=%.2f consistency=%.2f stop_offset=%.2f",
              dist_to_candidate, candidate->target_observation_count, candidate->confidence,
              candidate->consistency_score,
              (current_subgoal_.position - candidate->position).norm());
          return planCloseDockingAction(current_pos, current_yaw, target_point, dist_to_candidate);
        }

        ROS_INFO_THROTTLE(1.0,
            "[FAILOVER] verified legacy fallback dist=%.2f obs=%d conf=%.2f consistency=%.2f",
            dist_to_candidate, candidate->target_observation_count, candidate->confidence,
            candidate->consistency_score);
        return callLegacyPlannerStep(now, current_pos, current_yaw, final_res);
      }
    }
    verify_detection_confirmed_ = false;
  }

  int max_failover = std::max(3, 5 - static_cast<int>(episode_history_.escape_attempts));
  if (executive_failover_count_ >= max_failover) {
    legacy_fallback_mode_ = true;
    transitionExecutiveState(ExecutiveState::SEARCH, "FAILOVER->SEARCH legacy fallback");
    return executeSearchState(now, current_pos, current_yaw, final_res);
  }

  int next_candidate_id = selectBestCandidate(now, false);
  if (next_candidate_id >= 0) {
    verify_detection_confirmed_ = false;
    const auto* candidate = getCandidate(next_candidate_id);
    ROS_ASSERT_MSG(candidate != nullptr && !candidate->failed,
        "FAILOVER selected failed candidate.");
    active_candidate_id_ = next_candidate_id;
    transitionExecutiveState(ExecutiveState::APPROACH, "FAILOVER->APPROACH");
    return executeApproachState(now, current_pos, current_yaw, final_res);
  }

  verify_detection_confirmed_ = false;
  transitionExecutiveState(ExecutiveState::SEARCH, "FAILOVER->SEARCH");
  return executeSearchState(now, current_pos, current_yaw, final_res);
}

int ExplorationFSM::callActionPlanner()
{
  frontier_change_flag_ = updateFrontierAndObject();
  if (frontier_change_flag_) {
    expl_manager_->invalidatePathCache();
  }
  called_frontier_planner_ = false;

  Vector2d current_pos(fd_->start_pt_(0), fd_->start_pt_(1));
  Vector2d last_pos(fd_->last_start_pos_(0), fd_->last_start_pos_(1));
  double current_yaw = fd_->start_yaw_(0);
  double now = ros::Time::now().toSec();
  int prev_action = fd_->newest_action_;

  updateExplorationMemory(now, current_pos, current_yaw);
  updateObjectMemory(now);
  const int current_exec_idx = executiveStateToIdx(executive_state_);
  if (current_exec_idx >= 0 && current_exec_idx < 7)
    state_diag_.state_steps[current_exec_idx]++;

  if (adaptive_params_.benchmark_mode) {
    ROS_INFO_THROTTLE(2.0, "[ActionPlanner] exec_state=%d legacy=%d failover=%d obj_mem=%d",
        (int)executive_state_, legacy_fallback_mode_, executive_failover_count_,
        (int)object_memory_.size());
  }
  else {
    ROS_WARN_THROTTLE(1.0, "[ActionPlanner] exec_state=%d legacy=%d failover=%d obj_mem=%d",
        (int)executive_state_, legacy_fallback_mode_, executive_failover_count_,
        (int)object_memory_.size());
  }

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
    case ExecutiveState::FINAL_APPROACH:
      next_action = executeFinalApproachState(now, current_pos, current_yaw, final_res);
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

  if (next_action == ACTION::STOP && final_res == FINAL_RESULT::SEARCH_OBJECT &&
      executive_state_ != ExecutiveState::SUCCESS) {
    ROS_WARN("[Executive] Unexpected STOP while searching object; forcing recovery.");
    if (executive_state_ == ExecutiveState::APPROACH || executive_state_ == ExecutiveState::VERIFY ||
        executive_state_ == ExecutiveState::FINAL_APPROACH) {
      transitionExecutiveState(ExecutiveState::FAILOVER, "Unexpected STOP recovery");
      next_action = executeFailoverState(now, current_pos, current_yaw, final_res);
    }
    else if (executive_state_ == ExecutiveState::FAILOVER) {
      next_action = executeFailoverState(now, current_pos, current_yaw, final_res);
    }
    if (next_action == ACTION::STOP) {
      ROS_WARN("[Executive] STOP persisted in search-object flow; forcing turn recovery.");
      next_action = ACTION::TURN_LEFT;
    }
  }

  if (next_action == ACTION::STOP && final_res == FINAL_RESULT::EXPLORE) {
    ROS_WARN_THROTTLE(1.0, "[Executive] Unexpected STOP during exploration; forcing heading reset.");
    next_action = ACTION::TURN_LEFT;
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
           executive_state_ == ExecutiveState::FINAL_APPROACH || executive_state_ == ExecutiveState::SUCCESS)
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

void ExplorationFSM::labelCallback(const std_msgs::StringConstPtr& msg)
{
  if (current_target_label_ != msg->data) {
    current_target_room_.clear();
  }
  current_target_label_ = msg->data;
  ROS_INFO_THROTTLE(5.0, "[Executive] current target label: %s", current_target_label_.c_str());
}

void ExplorationFSM::roomHintCallback(const std_msgs::StringConstPtr& msg)
{
  current_target_room_ = msg->data;
  ROS_INFO_THROTTLE(5.0, "[Executive] current target room: %s", current_target_room_.c_str());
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
