//! Typed Debug Adapter Protocol (DAP) and custom `mpidbg/*` payload definitions (`WI-095`).

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

/// Incoming DAP request message.
#[derive(Debug, Clone, Deserialize)]
pub struct DapRequest {
    pub seq: i64,
    #[serde(rename = "type")]
    #[allow(dead_code)]
    pub msg_type: String,
    pub command: String,
    #[serde(default)]
    pub arguments: Value,
}

/// Outgoing DAP response message.
#[derive(Debug, Clone, Serialize)]
pub struct DapResponse {
    pub seq: i64,
    #[serde(rename = "type")]
    pub msg_type: &'static str,
    pub request_seq: i64,
    pub success: bool,
    pub command: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub body: Option<Value>,
}

/// Outgoing DAP event message.
#[derive(Debug, Clone, Serialize)]
pub struct DapEvent {
    pub seq: i64,
    #[serde(rename = "type")]
    pub msg_type: &'static str,
    pub event: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub body: Option<Value>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Source {
    #[serde(default)]
    #[allow(dead_code)]
    pub name: Option<String>,
    #[serde(default)]
    pub path: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceBreakpoint {
    pub line: u32,
    #[serde(default)]
    pub condition: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FunctionBreakpoint {
    pub name: String,
    #[serde(default)]
    pub condition: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetBreakpointsArgs {
    #[serde(default)]
    pub source: Source,
    #[serde(default)]
    pub breakpoints: Vec<SourceBreakpoint>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetFunctionBreakpointsArgs {
    #[serde(default)]
    pub breakpoints: Vec<FunctionBreakpoint>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LaunchArgs {
    /// Full launcher argv (`["mpirun", "-np", "4", "./app"]` or `["srun", "-n", "8", "./app"]`).
    #[serde(default)]
    pub command: Vec<String>,
    /// Convenience launcher executable when `command` is omitted (defaults to `"mpirun"`).
    #[serde(default)]
    pub launcher: Option<String>,
    /// Extra flags passed to `launcher` before the rank count.
    #[serde(default)]
    pub launcher_args: Vec<String>,
    /// Number of MPI ranks (`ranks` or `np`).
    #[serde(default)]
    pub ranks: Option<u32>,
    #[serde(default)]
    pub np: Option<u32>,
    /// Executable path when `command` is omitted.
    #[serde(default)]
    pub program: Option<String>,
    /// Target program arguments when `command` is omitted.
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub env: HashMap<String, String>,
    #[serde(default)]
    pub msgq: bool,
    #[serde(default)]
    pub heap: bool,
    #[serde(default)]
    pub heap_check: Option<String>,
    #[serde(default)]
    pub sanitizers: bool,
    #[serde(default)]
    pub mem_threshold: Option<String>,
    #[serde(default = "default_true")]
    pub stop_on_entry: bool,
    #[serde(default)]
    pub start_at: Option<String>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CoreAttachArgs {
    pub program: String,
    pub cores: Vec<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AttachArgs {
    #[serde(default)]
    pub slurm_job: Option<u64>,
    #[serde(default)]
    pub pbs_job: Option<String>,
    #[serde(default)]
    pub core: Option<CoreAttachArgs>,
    #[serde(default)]
    pub heap: bool,
    #[serde(default)]
    pub heap_check: Option<String>,
    #[serde(default)]
    pub cwd: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StackTraceArgs {
    pub thread_id: i64,
    #[serde(default)]
    pub start_frame: Option<usize>,
    #[serde(default)]
    pub levels: Option<usize>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScopesArgs {
    pub frame_id: i64,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VariablesArgs {
    pub variables_reference: i64,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvaluateArgs {
    pub expression: String,
    #[serde(default)]
    pub frame_id: Option<i64>,
    #[serde(default)]
    pub context: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContinueArgs {
    #[serde(default)]
    pub thread_id: Option<i64>,
    #[serde(default)]
    pub single_thread: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StepArgs {
    #[serde(default)]
    pub thread_id: Option<i64>,
    #[serde(default)]
    pub single_thread: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PauseArgs {
    #[serde(default)]
    pub thread_id: Option<i64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DisassembleArgs {
    #[serde(default)]
    pub memory_reference: Option<String>,
    #[serde(default)]
    pub instruction_count: Option<u32>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DisconnectArgs {
    #[serde(default)]
    pub terminate_debuggee: Option<bool>,
}

// ---------------------------------------------------------------------------
// Custom `mpidbg/*` request arguments & response bodies
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StackTreeArgs {
    #[serde(default)]
    pub max_depth: Option<u32>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SparklinesArgs {
    #[serde(default)]
    pub expressions: Vec<String>,
    #[serde(default)]
    pub bins: Option<u32>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FocusArgs {
    pub expr: String,
    #[serde(default)]
    pub define_as: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StateChangedEvent {
    pub world_size: u32,
    pub focused_name: String,
    pub focused_ranks: String,
    pub stopped_ranks: String,
    pub running_ranks: String,
    pub faulting_ranks: String,
    pub exited_ranks: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PsetGroupDto {
    pub name: String,
    pub ranks: String,
    pub count: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StackTreeNodeDto {
    pub id: usize,
    pub depth: usize,
    pub func: String,
    pub file: Option<String>,
    pub fullname: Option<String>,
    pub lines: Vec<u32>,
    pub caller_line: Option<u32>,
    pub ranks: String,
    pub rank_list: Vec<u32>,
    pub rank_count: u64,
    pub stopped_here: String,
    pub stopped_count: u64,
    pub is_user_frame: bool,
    pub children: Vec<usize>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DivergenceBranchDto {
    pub node_id: usize,
    pub ranks: String,
    pub func: String,
    pub file: Option<String>,
    pub caller_line: Option<u32>,
    pub leaf_summary: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DivergencePointDto {
    pub node_id: usize,
    pub func: String,
    pub file: Option<String>,
    pub ranks: String,
    pub is_user_frame: bool,
    pub branches: Vec<DivergenceBranchDto>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StackTreeResponse {
    pub active: bool,
    pub world_size: u32,
    pub focused_name: String,
    pub focused_ranks: String,
    pub stopped_ranks: String,
    pub running_ranks: String,
    pub faulting_ranks: String,
    pub exited_ranks: String,
    pub groups: Vec<PsetGroupDto>,
    pub roots: Vec<usize>,
    pub nodes: Vec<StackTreeNodeDto>,
    pub divergence_points: Vec<DivergencePointDto>,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SparklineBinDto {
    pub bin: u32,
    pub count: u32,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub non_finite: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ValueBucketDto {
    pub ranks: String,
    pub value: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SparklineEntryDto {
    pub expr: String,
    pub count: u64,
    pub mean: Option<f64>,
    pub stddev: Option<f64>,
    pub min: Option<f64>,
    pub min_rank: Option<u32>,
    pub max: Option<f64>,
    pub max_rank: Option<u32>,
    pub sparkline: String,
    pub bins: Vec<SparklineBinDto>,
    pub nan_ranks: String,
    pub inf_ranks: String,
    pub outlier_ranks: String,
    pub outlier_count: u64,
    pub is_divergent: bool,
    pub buckets: Vec<ValueBucketDto>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SparklinesResponse {
    pub active: bool,
    pub world_size: u32,
    pub focused_name: String,
    pub focused_ranks: String,
    pub total_outliers: String,
    pub entries: Vec<SparklineEntryDto>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WaitEdgeDto {
    pub from: u32,
    pub to: u32,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DependentDto {
    pub rank: u32,
    pub waits_on: Vec<u32>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MismatchedCollectiveDto {
    pub call: String,
    pub ranks: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SiteMismatchDto {
    pub short: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MsgOpDto {
    pub class: String,
    pub status: String,
    pub comm: String,
    pub peer: i64,
    pub tag: i64,
    pub bytes: i64,
    pub count: u64,
    pub wait: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RankQueueDto {
    pub rank: u32,
    pub blocked_in: Option<String>,
    pub ops: Vec<MsgOpDto>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MessageQueuesResponse {
    pub active: bool,
    pub enabled: bool,
    pub world_size: u32,
    pub has_deadlock: bool,
    pub summary: String,
    pub deadlocked_ranks: String,
    pub blocked_ranks: String,
    pub cycles: Vec<Vec<WaitEdgeDto>>,
    pub dependents: Vec<DependentDto>,
    pub waits_on_exited: Vec<DependentDto>,
    pub mismatched_collectives: Vec<MismatchedCollectiveDto>,
    pub collective_param_mismatches: Vec<String>,
    pub incomplete_collectives: Vec<String>,
    pub collective_site_mismatches: Vec<SiteMismatchDto>,
    pub ranks: Vec<RankQueueDto>,
    pub errors: Vec<String>,
    pub formatted_text: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FocusResponse {
    pub focused_name: String,
    pub focused_ranks: String,
    pub count: u64,
}
