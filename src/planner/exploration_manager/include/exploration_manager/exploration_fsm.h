#ifndef _FAST_EXPLORATION_FSM_H_
#define _FAST_EXPLORATION_FSM_H_

// Third-party libraries
#include <Eigen/Eigen>

// Standard C++ libraries
#include <memory>
#include <string>
#include <array>
#include <limits>
#include <unordered_map>
#include <vector>

// ROS core
#include <ros/ros.h>

// ROS message types
#include <geometry_msgs/PoseStamped.h>
#include <nav_msgs/Odometry.h>
#include <std_msgs/Float64.h>
#include <std_msgs/Int32.h>
#include <std_msgs/String.h>
#include <visualization_msgs/Marker.h>

using Eigen::Vector2d;
using Eigen::Vector3d;
using Eigen::Vector4d;
using std::shared_ptr;
using std::string;
using std::unique_ptr;
using std::vector;

namespace apexnav_planner {
// Centralized constants for ExplorationFSM (mirrors the style of FSMConstants in fsm2.h)
namespace FSMConstants {
// Timers (s)
constexpr double EXEC_TIMER_DURATION = 0.01;
constexpr double FRONTIER_TIMER_DURATION = 0.25;

// Robot Action
constexpr double ACTION_DISTANCE = 0.25;
constexpr double ACTION_ANGLE = M_PI / 6.0;

// Distances (m)
constexpr double STUCKING_DISTANCE = 0.05;       // consider stuck if movement < this
constexpr double REACH_DISTANCE = 0.20;          // reach object distance
constexpr double SOFT_REACH_DISTANCE = 0.45;     // soft reach distance for object
constexpr double LOCAL_DISTANCE = 0.80;          // local target lookahead
constexpr double FORWARD_DISTANCE = 0.15;        // min clearance for marking obstacles
constexpr double FORCE_DORMANT_DISTANCE = 0.35;  // force dormant frontier if very close
constexpr double MIN_SAFE_DISTANCE = 0.15;       // min safe distance to obstacles

// Counters / thresholds
constexpr int MAX_STUCKING_COUNT = 25;           // max consecutive stuck actions -> stop
constexpr int MAX_STUCKING_NEXT_POS_COUNT = 14;  // times next_pos unchanged while stuck

// Cost weights
constexpr double TARGET_WEIGHT = 150.0;
constexpr double TARGET_CLOSE_WEIGHT_1 = 2000.0;  // penalize moving away
constexpr double TARGET_CLOSE_WEIGHT_2 = 200.0;   // encourage moving closer
constexpr double SAFETY_WEIGHT = 1.0;
constexpr double SAMPLE_NUM = 10.0;  // samples along a step for safety cost

// Visualization / robot marker
constexpr double VIS_SCALE_FACTOR = 1.8;  // multiply by map resolution
constexpr double ROBOT_HEIGHT = 0.15;
constexpr double ROBOT_RADIUS = 0.18;
}  // namespace FSMConstants

namespace ExecutiveConstants {
constexpr double SPIN_BUDGET = 8.0;
constexpr double T_COMMIT = 2.0;
constexpr double D_COMMIT = 0.5;
constexpr double T_SUSPECT = 6.0;
constexpr double VERIFY_RADIUS = 0.8;
constexpr double MIN_TRANSLATION = 0.3;

constexpr double ALPHA = 0.20;
constexpr double BETA = 0.2;
constexpr double GAMMA = 0.3;
constexpr double DECAY_FACTOR = 0.8;

constexpr double CANDIDATE_MERGE_RADIUS = 0.6;
constexpr double REVISIT_PENALTY_K = 0.5;
constexpr double REVISIT_PENALTY_TAU = 30.0;
constexpr double FAILURE_PENALTY_INC = 0.5;
}  // namespace ExecutiveConstants

class FastPlannerManager;
class ExplorationManager;
class PlanningVisualization;
struct FSMParam;
struct FSMData;

enum ROS_STATE { INIT, WAIT_TRIGGER, PLAN_ACTION, WAIT_ACTION_FINISH, PUB_ACTION, FINISH };
enum ACTION { STOP, MOVE_FORWARD, TURN_LEFT, TURN_RIGHT, TURN_DOWN, TURN_UP };
enum HABITAT_STATE { READY, ACTION_EXEC, ACTION_FINISH, EPISODE_FINISH };
enum class ExecutiveState { SEARCH, SUSPECT, APPROACH, VERIFY, FINAL_APPROACH, FAILOVER, SUCCESS };
enum class SubgoalType { NONE, FRONTIER, CANDIDATE };

struct ObjectCandidate {
  int id = -1;
  Vector2d position = Vector2d::Zero();
  double confidence = 0.0;
  double first_seen_time = 0.0;
  double last_seen_time = 0.0;
  bool visited = false;
  bool failed = false;
  double negative_evidence = 0.0;
  int target_observation_count = 0;
  int non_target_observation_count = 0;
  int failure_count = 0;
  double cooldown_until = 0.0;
  double consistency_score = 0.0;
  double spatial_spread = 0.0;
  int recent_confirmation_count = 0;
  int ranking_persistence = 0;
  int consecutive_failures = 0;
  double itm_score_ema = 0.0;
  double last_position_shift = 0.0;
  double best_verify_distance = std::numeric_limits<double>::infinity();
  double best_final_distance = std::numeric_limits<double>::infinity();
};

struct SubgoalDecision {
  SubgoalType type = SubgoalType::NONE;
  Vector2d position = Vector2d::Zero();
  int candidate_id = -1;
  vector<Vector2d> path;
  bool valid = false;
};

struct AdaptiveParams {
  // Stucking detection
  double stucking_distance = FSMConstants::STUCKING_DISTANCE;
  int max_stucking_count = FSMConstants::MAX_STUCKING_COUNT;
  int max_stucking_next_pos_count = FSMConstants::MAX_STUCKING_NEXT_POS_COUNT;

  // Navigation distances
  double local_distance = FSMConstants::LOCAL_DISTANCE;
  double force_dormant_distance = FSMConstants::FORCE_DORMANT_DISTANCE;
  double verify_radius = ExecutiveConstants::VERIFY_RADIUS;
  double subgoal_stall_distance = 0.35;

  // Time windows
  double t_suspect = ExecutiveConstants::T_SUSPECT;
  double recent_detection_window = 3.0;
  double candidate_freshness = 2.0;

  // Executive transition pacing (step-based)
  int search_force_suspect_step = 60;
  int search_late_candidate_step = 120;
  int approach_force_verify_step = 18;
  double approach_verify_extra_radius = 0.32;
  double confirmed_stop_radius = 0.28;
  double confirmed_near_stop_radius = 0.45;
  int confirmed_near_stop_steps = 10;

  // Stall thresholds
  int search_stall_reselect_count = 4;
  int search_stall_legacy_count = 12;
  int approach_stall_trigger_count = 14;
  int approach_recovery_clear_count = 8;

  // VERIFY thresholds
  int verify_turn_limit = 14;
  double verify_detect_delay = 0.5;
  double verify_confirm_confidence = 0.30;
  int verify_confirm_obs = 2;
  double verify_itm_gate_floor = 0.12;
  int verify_failure_hard_threshold = 3;

  // Late stop thresholds
  int late_stop_min_step = 220;
  double late_stop_extra_radius = 0.20;
  double late_stop_confidence = 0.42;
  int late_stop_obs = 2;
  double late_stop_itm_margin = 0.0;

  // Diagnostics
  int state_diag_log_interval_steps = 80;
  int state_diag_warn_state_steps = 60;

  // Search parameters
  double astar_step = 0.25;
  double astar_tolerance = 0.01;
  double candidate_merge_radius = ExecutiveConstants::CANDIDATE_MERGE_RADIUS;

  // Confidence and thresholds
  double confidence_threshold = 0.15;
  double confidence_boost = 0.08;
  double candidate_consistency_min = 0.42;
  double candidate_reselect_cooldown_sec = 20.0;
  double candidate_failure_penalty = 0.35;
  int suspect_persistence_ticks = 1;

  // Adaptive runtime parameters
  int anti_spin_threshold = 6;
  int legacy_to_executive_steps = 80;
  double semantic_weight = 50.0;

  // Search / shortlist parameters
  int frontier_shortlist_k = 12;
  int stop_point_shortlist_k = 6;
  double room_prior_frontier_bonus = 22.0;
  int frontier_scan_budget_per_cluster = 3;
  double final_stop_point_min_radius = 0.10;
  double final_stop_point_max_radius = 0.35;
  double approach_progress_epsilon = 0.25;
  double final_progress_epsilon = 0.12;
  int approach_progress_window = 8;
  int final_progress_window = 8;
  int final_close_hold_ticks = 3;
  bool benchmark_mode = false;

  // Scene features
  double map_diagonal = 20.0;
  double resolution = 0.05;
  bool params_computed = false;
};

struct EpisodeStateDiagnostics {
  std::array<int, 7> state_steps = {0, 0, 0, 0, 0, 0, 0};
  std::array<int, 7> state_entries = {0, 0, 0, 0, 0, 0, 0};
  void reset() {
    state_steps.fill(0);
    state_entries.fill(0);
  }
};

struct EpisodeHistory {
  int escape_attempts = 0;
  int frontier_switches = 0;
  double total_distance = 0.0;
  Vector2d last_position = Vector2d::Zero();
  int step_count = 0;
  int consecutive_turn_count = 0;
  void reset() {
    escape_attempts = 0;
    frontier_switches = 0;
    total_distance = 0.0;
    last_position = Vector2d::Zero();
    step_count = 0;
    consecutive_turn_count = 0;
  }
};

struct DetectionStats {
  int total_approaches = 0;
  int successful_verifies = 0;
  double adaptive_threshold = 0.15;
  void update(bool success) {
    total_approaches++;
    if (success) successful_verifies++;
    if (total_approaches > 0) {
      double success_rate = static_cast<double>(successful_verifies) / total_approaches;
      adaptive_threshold = 0.10 + 0.15 * (1.0 - success_rate);
    }
  }
};

class ExplorationFSM {
private:
  /* Planning Utils */
  ros::NodeHandle nh_;
  shared_ptr<FastPlannerManager> planner_manager_;
  shared_ptr<ExplorationManager> expl_manager_;
  shared_ptr<PlanningVisualization> visualization_;

  shared_ptr<FSMParam> fp_;
  shared_ptr<FSMData> fd_;
  ROS_STATE state_;

  /* ROS Utils */
  ros::NodeHandle node_;
  ros::Timer exec_timer_, vis_timer_, frontier_timer_;
  ros::Subscriber trigger_sub_, odom_sub_, habitat_state_sub_, confidence_threshold_sub_;
  ros::Subscriber itm_score_sub_, label_sub_, room_hint_sub_;
  ros::Publisher action_pub_, ros_state_pub_, expl_state_pub_, expl_result_pub_, verified_stop_pub_;
  ros::Publisher robot_marker_pub_;

  /* Navigation Executive Layer */
  ExecutiveState executive_state_;
  double executive_state_enter_time_;
  int next_candidate_id_;
  int suspect_candidate_id_;
  int active_candidate_id_;
  int verify_turn_count_;
  bool verify_detection_confirmed_;
  int final_approach_close_count_;
  bool final_stop_point_locked_;
  double final_locked_stop_score_;
  double final_locked_stop_clearance_;
  double verify_window_start_time_;
  int verify_target_hits_;
  double verify_itm_sum_;
  int verify_itm_count_;
  double verify_max_confidence_;
  double verify_best_distance_;
  int verify_start_target_obs_;
  SubgoalDecision current_subgoal_;
  vector<ObjectCandidate> object_memory_;

  std::unordered_map<int, double> recently_visited_cells_;
  std::unordered_map<int, double> failed_subgoals_;
  std::unordered_map<int, int> frontier_scan_budget_;
  double spin_accumulator_;
  double translation_accumulator_;
  int subgoal_stall_count_;
  bool legacy_fallback_mode_;
  int approach_recovery_step_;
  bool approach_recovery_active_;
  int executive_failover_count_;
  bool frontier_change_flag_;
  double last_exec_time_;
  double last_exec_yaw_;
  Vector2d last_exec_pos_;
  double current_subgoal_start_time_;
  Vector2d current_subgoal_start_pose_;
  bool called_frontier_planner_;
  double candidate_progress_best_distance_;
  int candidate_progress_nonimprove_count_;
  bool search_scan_active_;
  int search_scan_step_;
  int search_scan_frontier_adr_;
  int failover_bad_stop_count_;

  /* Adaptive Parameters */
  AdaptiveParams adaptive_params_;
  EpisodeHistory episode_history_;
  std::unordered_map<std::string, DetectionStats> detection_stats_;
  std::string current_target_label_;
  std::string current_target_room_;
  double latest_itm_score_ = 0.0;
  double itm_confirm_threshold_ = 0.18;
  EpisodeStateDiagnostics state_diag_;
  int executive_state_enter_step_ = 0;

  /* Action Planner */
  int callActionPlanner();
  int planNextBestAction(Vector2d current_pos, double current_yaw, const vector<Vector2d>& path,
      bool need_safety = true);
  Vector2d selectLocalTarget(
      const Vector2d& current_pos, const vector<Vector2d>& path, const double& local_distance);
  int decideNextAction(double current_yaw, double target_yaw);
  Vector2d computeBestStep(
      const Vector2d& current_pos, double current_yaw, const Vector2d& target_pos);
  double computeActionSafetyCost(const Vector2d& current_pos, const Vector2d& step);
  double computeActionTotalCost(const Vector2d& current_pos, double current_yaw,
      const Vector2d& target_pos, const Vector2d& step);

  /* Helper functions */
  bool updateFrontierAndObject();
  void resetExecutiveMemory();
  void loadExecutiveRosParams();
  void computeAdaptiveParams();
  void logStateDurationDiagnostics(const string& tag) const;
  void updateEpisodeHistory(const Vector2d& current_pos);
  void recordDetectionResult(bool success);
  void transitionExecutiveState(ExecutiveState new_state, const string& reason);
  void updateExplorationMemory(double now, const Vector2d& current_pos, double current_yaw);
  void updateObjectMemory(double now);
  void updateCandidateConsistency(ObjectCandidate& candidate, bool is_target_detection);
  void markCandidateFailure(ObjectCandidate& candidate, double now, bool hard_fail = false);
  bool findFrontierSubgoal(
      const Vector2d& current_pos, double now, SubgoalDecision& decision, double min_distance = 0.0);
  bool findApproachSubgoal(
      int candidate_id, const Vector2d& current_pos, SubgoalDecision& decision) const;
  bool findFinalStopPointSubgoal(
      double now, const Vector2d& current_pos, double current_yaw, ObjectCandidate& candidate,
      SubgoalDecision& decision);
  bool findTranslationSubgoal(
      const Vector2d& current_pos, double current_yaw, SubgoalDecision& decision) const;
  int selectBestCandidate(double now, bool allow_visited) const;
  ObjectCandidate* getCandidate(int id);
  const ObjectCandidate* getCandidate(int id) const;
  double computeRevisitPenalty(const Vector2d& pos, double now) const;
  double computeFailurePenalty(const Vector2d& pos) const;
  void addFailedSubgoalPenalty(const Vector2d& pos);
  double computeCandidatePriority(const ObjectCandidate& candidate, double now) const;
  bool isCandidateViable(const ObjectCandidate& candidate, double now, bool require_recent) const;
  bool shouldUseRoomPrior() const;
  double computeFrontierRoomBonus(const Vector2d& frontier_pos) const;
  bool hasRecentDetection(int candidate_id, double now) const;
  bool getCandidateTargetPoint(
      int candidate_id, const Vector2d& reference_pos, Vector2d& target_point) const;
  bool commitmentSatisfied(double now, const Vector2d& current_pos) const;
  void startCommitment(double now, const Vector2d& current_pos, const SubgoalDecision& subgoal);
  int planActionFromSubgoal(
      const SubgoalDecision& subgoal, const Vector2d& current_pos, double current_yaw);
  int planCloseDockingAction(
      const Vector2d& current_pos, double current_yaw, const Vector2d& target_point,
      double dist_to_target);
  int callLegacyPlannerStep(
      double now, const Vector2d& current_pos, double current_yaw, int& final_res);
  int runApproachRecovery();
  double distanceToSubgoal(const SubgoalDecision& subgoal, const Vector2d& current_pos) const;
  int executeSearchState(double now, const Vector2d& current_pos, double current_yaw, int& final_res);
  int executeSuspectState(
      double now, const Vector2d& current_pos, double current_yaw, int& final_res);
  int executeApproachState(
      double now, const Vector2d& current_pos, double current_yaw, int& final_res);
  int executeVerifyState(double now, const Vector2d& current_pos, double current_yaw, int& final_res);
  int executeFinalApproachState(
      double now, const Vector2d& current_pos, double current_yaw, int& final_res);
  int executeFailoverState(
      double now, const Vector2d& current_pos, double current_yaw, int& final_res);
  void transitState(ROS_STATE new_state, string pos_call);
  void wrapAngle(double& angle);
  void publishRobotMarker();
  void visualize();
  void clearVisMarker();

  /* ROS callbacks */
  void FSMCallback(const ros::TimerEvent& e);
  void frontierCallback(const ros::TimerEvent& e);
  void triggerCallback(const geometry_msgs::PoseStampedConstPtr& msg);
  void odometryCallback(const nav_msgs::OdometryConstPtr& msg);
  void habitatStateCallback(const std_msgs::Int32ConstPtr& msg);
  void confidenceThresholdCallback(const std_msgs::Float64ConstPtr& msg);
  void itmScoreCallback(const std_msgs::Float64ConstPtr& msg);
  void labelCallback(const std_msgs::StringConstPtr& msg);
  void roomHintCallback(const std_msgs::StringConstPtr& msg);

public:
  ExplorationFSM() = default;
  ~ExplorationFSM() = default;

  void init(ros::NodeHandle& nh);

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

inline void ExplorationFSM::wrapAngle(double& angle)
{
  while (angle < -M_PI) angle += 2 * M_PI;
  while (angle > M_PI) angle -= 2 * M_PI;
}
}  // namespace apexnav_planner

#endif
