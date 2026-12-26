//! Batch-scheduler helpers for `mpidbg attach`: which nodes does a job occupy?
//!
//! Launching (`mpidbg run -- mpirun|mpiexec|srun ...`) needs nothing from the scheduler: the launcher starts the ranks,
//! and the per-node daemons find each other over TCP. Only *attaching* to a job that is already running needs to ask
//! the scheduler for its nodes. Slurm lives in `session.rs` (`squeue` + `scontrol`); PBS (OpenPBS, PBS Professional,
//! Torque) is here: `qstat -f <job>` or, inside the job, `$PBS_NODEFILE`.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::env;
use tokio::process::Command;

/// Batch-scheduler job metadata recorded in session banners, logbooks, and offline reports (`WI-030`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerJobInfo {
    /// `"PBS"` or `"Slurm"`.
    pub scheduler: String,
    pub job_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nodefile: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_name: Option<String>,
}

fn non_empty(v: Option<String>) -> Option<String> {
    v.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

impl SchedulerJobInfo {
    /// Reads PBS or Slurm job metadata from the current process environment.
    pub fn from_env() -> Option<Self> {
        Self::from_lookup(|k| env::var(k).ok())
    }

    /// Reads PBS (`PBS_JOBID`, `PBS_QUEUE`, `PBS_NODEFILE`, `PBS_JOBNAME`) or Slurm
    /// (`SLURM_JOB_ID`, `SLURM_JOB_PARTITION`, `SLURM_JOB_NAME`) metadata using `get`.
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Option<Self> {
        if let Some(job_id) = non_empty(get("PBS_JOBID")) {
            return Some(Self {
                scheduler: "PBS".into(),
                job_id,
                queue: non_empty(get("PBS_QUEUE")),
                nodefile: non_empty(get("PBS_NODEFILE")),
                job_name: non_empty(get("PBS_JOBNAME")),
            });
        }
        if let Some(job_id) = non_empty(get("SLURM_JOB_ID")) {
            return Some(Self {
                scheduler: "Slurm".into(),
                job_id,
                queue: non_empty(get("SLURM_JOB_PARTITION")),
                nodefile: None,
                job_name: non_empty(get("SLURM_JOB_NAME")),
            });
        }
        None
    }

    /// Constructs PBS job metadata for `job_id`, enriching from matching env vars when inside it.
    pub fn for_pbs_job(job_id: &str) -> Self {
        Self::for_pbs_job_with_lookup(job_id, |k| env::var(k).ok())
    }

    pub fn for_pbs_job_with_lookup(job_id: &str, get: impl Fn(&str) -> Option<String>) -> Self {
        let same =
            non_empty(get("PBS_JOBID")).is_some_and(|v| pbs_job_key(&v) == pbs_job_key(job_id));
        Self {
            scheduler: "PBS".into(),
            job_id: job_id.trim().to_string(),
            queue: if same {
                non_empty(get("PBS_QUEUE"))
            } else {
                None
            },
            nodefile: if same {
                non_empty(get("PBS_NODEFILE"))
            } else {
                None
            },
            job_name: if same {
                non_empty(get("PBS_JOBNAME"))
            } else {
                None
            },
        }
    }

    /// Constructs Slurm job metadata for `job_id`, enriching from matching env vars when inside it.
    pub fn for_slurm_job(job_id: u64) -> Self {
        Self::for_slurm_job_with_lookup(job_id, |k| env::var(k).ok())
    }

    pub fn for_slurm_job_with_lookup(job_id: u64, get: impl Fn(&str) -> Option<String>) -> Self {
        let id_str = job_id.to_string();
        let same = non_empty(get("SLURM_JOB_ID")).is_some_and(|v| v == id_str);
        Self {
            scheduler: "Slurm".into(),
            job_id: id_str,
            queue: if same {
                non_empty(get("SLURM_JOB_PARTITION"))
            } else {
                None
            },
            nodefile: None,
            job_name: if same {
                non_empty(get("SLURM_JOB_NAME"))
            } else {
                None
            },
        }
    }

    /// Short human-readable summary for session banners and reports.
    pub fn summary(&self) -> String {
        let mut s = format!("{} job {}", self.scheduler, self.job_id);
        let mut extra = Vec::new();
        if let Some(q) = &self.queue {
            let label = if self.scheduler == "Slurm" {
                "partition"
            } else {
                "queue"
            };
            extra.push(format!("{label} {q}"));
        }
        if let Some(name) = &self.job_name {
            extra.push(format!("name {name}"));
        }
        if !extra.is_empty() {
            s.push_str(&format!(" ({})", extra.join(", ")));
        }
        s
    }
}

/// The part of a PBS job id that identifies the job: `1234.server` and `1234` are the same job, `1234[5].server` is
/// element 5 of array job 1234. `$PBS_JOBID` in a rank's environment carries the full `1234.server` form.
pub fn pbs_job_key(id: &str) -> &str {
    id.trim().split('.').next().unwrap_or(id)
}

/// Unique host names of a PBS `exec_host` value, in order of first appearance: `n1/0*4+n2/0*2` -> `[n1, n2]`
/// (PBS Pro / OpenPBS use `host/index*ncpus`, Torque uses `host/index` once per slot).
pub fn parse_pbs_exec_host(exec_host: &str) -> Vec<String> {
    unique_hosts(exec_host.split('+').map(|chunk| {
        let chunk = chunk.trim().trim_matches(|c| c == '(' || c == ')');
        chunk.split('/').next().unwrap_or(chunk)
    }))
}

/// Unique host names of a `$PBS_NODEFILE` body (one line per slot), in order of first appearance.
pub fn parse_pbs_nodefile(body: &str) -> Vec<String> {
    unique_hosts(body.lines().map(str::trim))
}

/// The `exec_host` attribute of one job in `qstat -f` output. Long values are wrapped onto continuation lines that
/// begin with a tab (PBS Pro / OpenPBS) or deeper indentation.
pub fn parse_qstat_exec_host(qstat_f: &str) -> Option<String> {
    let mut lines = qstat_f.lines().peekable();
    while let Some(line) = lines.next() {
        let t = line.trim_start();
        let Some(rest) = t.strip_prefix("exec_host") else {
            continue;
        };
        let Some(value) = rest.trim_start().strip_prefix('=') else {
            continue; // e.g. `exec_host2 = ...`
        };
        let mut v = value.trim().to_string();
        while let Some(next) = lines.peek() {
            if next.starts_with('\t') || next.starts_with("     ") {
                v.push_str(next.trim());
                lines.next();
            } else {
                break;
            }
        }
        return Some(v);
    }
    None
}

fn unique_hosts<'a>(items: impl Iterator<Item = &'a str>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for h in items {
        let h = h.trim();
        if !h.is_empty() && !out.iter().any(|x| x == h) {
            out.push(h.to_string());
        }
    }
    out
}

/// Nodes of PBS job `job_id`. Inside that job (`$PBS_JOBID` matches) `$PBS_NODEFILE` is used; otherwise `qstat -f`.
pub async fn query_pbs_job_nodes(job_id: &str) -> Result<Vec<String>> {
    let inside = env::var("PBS_JOBID").is_ok_and(|v| pbs_job_key(&v) == pbs_job_key(job_id));
    if inside {
        if let Ok(path) = env::var("PBS_NODEFILE") {
            if let Ok(body) = std::fs::read_to_string(&path) {
                let hosts = parse_pbs_nodefile(&body);
                if !hosts.is_empty() {
                    return Ok(hosts);
                }
            }
        }
    }
    let out = Command::new("qstat")
        .args(["-f", job_id])
        .output()
        .await
        .context("Failed executing `qstat -f` (is a PBS client on PATH?)")?;
    if !out.status.success() {
        bail!(
            "`qstat -f {job_id}` failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let Some(exec_host) = parse_qstat_exec_host(&text) else {
        bail!("PBS job {job_id} has no exec_host (not running yet, or already finished)");
    };
    let hosts = parse_pbs_exec_host(&exec_host);
    if hosts.is_empty() {
        bail!("PBS job {job_id}: could not parse exec_host `{exec_host}`");
    }
    Ok(hosts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn job_key_ignores_the_server_suffix() {
        assert_eq!(pbs_job_key("1234.pbs-server.example.org"), "1234");
        assert_eq!(pbs_job_key("1234"), "1234");
        assert_eq!(pbs_job_key("1234[5].server"), "1234[5]");
        assert_eq!(pbs_job_key(" 77.srv "), "77");
    }

    #[test]
    fn exec_host_pbs_pro_and_torque_forms() {
        assert_eq!(parse_pbs_exec_host("n1/0*4+n2/0*2"), ["n1", "n2"]);
        assert_eq!(
            parse_pbs_exec_host("n1/0+n1/1+n2/0+n2/1+n3/0"),
            ["n1", "n2", "n3"]
        );
        assert_eq!(parse_pbs_exec_host("(n1/0*2)+(n2/0*2)"), ["n1", "n2"]);
        assert!(parse_pbs_exec_host("").is_empty());
    }

    #[test]
    fn nodefile_is_deduplicated_in_order() {
        assert_eq!(parse_pbs_nodefile("b\nb\na\nb\n\na\n"), ["b", "a"]);
    }

    #[test]
    fn qstat_f_exec_host_with_continuation_lines() {
        let out = "Job Id: 1234.server\n    Job_Name = x\n    exec_host = node001/0*4+node002/0*4+\n\tnode003/0*4\n    exec_vnode = (node001:ncpus=4)\n    Resource_List.nodect = 3\n";
        let eh = parse_qstat_exec_host(out).expect("exec_host");
        assert_eq!(eh, "node001/0*4+node002/0*4+node003/0*4");
        assert_eq!(parse_pbs_exec_host(&eh), ["node001", "node002", "node003"]);
        assert_eq!(
            parse_qstat_exec_host("Job Id: 1.s\n    exec_host2 = zzz\n"),
            None
        );
        assert_eq!(
            parse_qstat_exec_host("Job Id: 1.s\n    job_state = Q\n"),
            None
        );
    }

    #[test]
    fn scheduler_job_info_reads_pbs_and_slurm_env() {
        let pbs = SchedulerJobInfo::from_lookup(|k| match k {
            "PBS_JOBID" => Some("1234.pbs-srv".into()),
            "PBS_QUEUE" => Some("workq".into()),
            "PBS_NODEFILE" => Some("/var/spool/pbs/aux/1234".into()),
            "PBS_JOBNAME" => Some("solver".into()),
            _ => None,
        })
        .expect("PBS job info");
        assert_eq!(pbs.scheduler, "PBS");
        assert_eq!(pbs.job_id, "1234.pbs-srv");
        assert_eq!(pbs.queue.as_deref(), Some("workq"));
        assert_eq!(pbs.nodefile.as_deref(), Some("/var/spool/pbs/aux/1234"));
        assert_eq!(
            pbs.summary(),
            "PBS job 1234.pbs-srv (queue workq, name solver)"
        );

        let slurm = SchedulerJobInfo::from_lookup(|k| match k {
            "SLURM_JOB_ID" => Some("98765".into()),
            "SLURM_JOB_PARTITION" => Some("compute".into()),
            _ => None,
        })
        .expect("Slurm job info");
        assert_eq!(slurm.scheduler, "Slurm");
        assert_eq!(slurm.summary(), "Slurm job 98765 (partition compute)");
        assert_eq!(SchedulerJobInfo::from_lookup(|_| None), None);

        let other = SchedulerJobInfo::for_pbs_job_with_lookup("555", |k| match k {
            "PBS_JOBID" => Some("1234.pbs-srv".into()),
            "PBS_QUEUE" => Some("workq".into()),
            _ => None,
        });
        assert_eq!(other.job_id, "555");
        assert_eq!(other.queue, None);
    }
}
