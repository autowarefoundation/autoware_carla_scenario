//! Which of the framework's primitives the preview simulates, and which it
//! knowingly does not. Every action and condition type of the framework's
//! registry is in exactly one list (`tests/keeping_in_step.rs` checks), so a
//! primitive added to the framework fails the build until it is classified.

pub use super::conditions::SUPPORTED as SUPPORTED_CONDITIONS;
pub use super::sim::SUPPORTED_ACTIONS;

/// Actions the preview skips (listed in the Frame's `unsupported`).
pub const UNSUPPORTED_ACTIONS: &[&str] = &[
    "adversarial_cut_in",
    "adversarial_merge",
    "adversarial_traffic",
    "arrive_together",
    "communication_loss",
    "construction_zone",
    "emergency",
    "environment",
    "head_on",
    "ignore_leader",
    "jaywalk",
    "lane_change_abort",
    "pedestrian_run_red_light",
    "perception_fault_injection",
    "play_motion",
    "replay_traffic",
    "routing",
    "run_traffic_rule",
    "smart_pedestrian",
    "stalled_object",
    "stop_crossing",
    "traffic_parameters",
    "traffic_signal_controller",
    "traffic_sink",
    "traffic_source",
    "turn",
    "turn_indicator",
    "urban_construction_zone",
    "vehicle_lights",
    "vehicle_parameters",
];

/// Conditions the preview treats as never holding.
pub const UNSUPPORTED_CONDITIONS: &[&str] = &[
    "adversity_active",
    "area_distance",
    "entity_count",
    "entity_road_position",
    "lane_change_settled",
    "lane_ends",
    "metric",
    "off_road_fraction",
    "place_clear",
    "temporary_stop",
    "temporary_stop_at_stop_lines",
    "traffic_signal",
    "traffic_signal_controller",
    "trajectory_time",
    "ttc_to_position",
    "turn_indicator",
];
