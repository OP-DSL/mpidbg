use super::*;

impl CommandEngine {
    /// Shuts down every named job other than the active session.
    pub(super) async fn shutdown_other_jobs(&mut self) {
        let active = self.session.clone();
        for (_, j) in std::mem::take(&mut self.jobs) {
            if active.as_ref().is_some_and(|a| Arc::ptr_eq(a, &j)) {
                continue;
            }
            j.shutdown(j.default_shutdown_mode()).await;
        }
    }

    /// Terminates the active session and every named job (end of a batch / error exit).
    pub async fn shutdown_all(&mut self) {
        self.shutdown_other_jobs().await;
        if let Some(s) = self.session.take() {
            s.shutdown(s.default_shutdown_mode()).await;
        }
    }

    pub(super) async fn job_command(
        &mut self,
        name: Option<String>,
        argv: Vec<String>,
    ) -> Result<CommandOutcome> {
        let Some(name) = name else {
            if self.jobs.is_empty() {
                return Ok(CommandOutcome::Output(
                    "no named jobs (`job $a run mpirun -np 4 ./app`)".into(),
                ));
            }
            let lines: Vec<String> = self
                .jobs
                .iter()
                .map(|(n, s)| {
                    let active = self.session.as_ref().is_some_and(|a| Arc::ptr_eq(a, s));
                    let nranks = s.with_psets(|ps| ps.all().len());
                    format!("{} {n}: {nranks} rank(s)", if active { "*" } else { " " })
                })
                .collect();
            return Ok(CommandOutcome::Output(lines.join("\n")));
        };
        if argv.is_empty() {
            let s = self
                .jobs
                .get(&name)
                .with_context(|| format!("no job named {name}"))?
                .clone();
            self.session = Some(s);
            self.last_stack_tree = None;
            return Ok(CommandOutcome::Output(format!("active job: {name}")));
        }
        let (opts, argv) = split_launch_flags(&argv)?;
        if let Some(old) = self.jobs.remove(&name) {
            old.shutdown(old.default_shutdown_mode()).await;
        }
        let sess = Arc::new(
            SessionController::launch_wrapped_with(
                &argv,
                &self.daemon_bin,
                &[],
                self.tree_cfg.clone(),
                opts,
            )
            .await?,
        );
        let summary =
            format_session_banner(&sess, &format!("Job {name} launched & held at startup"));
        self.jobs.insert(name, sess.clone());
        self.session = Some(sess);
        self.last_stack_tree = None;
        Ok(CommandOutcome::Output(summary))
    }

    /// Runs one command line against a named job, then restores the active session.
    async fn on_job(&mut self, name: &str, line: &str) -> Result<CommandOutcome> {
        let sess = self
            .jobs
            .get(name)
            .with_context(|| format!("no job named {name}"))?
            .clone();
        let prev = self.session.replace(sess);
        let r = Box::pin(self.execute_line(line)).await;
        self.session = prev;
        r
    }

    pub(super) async fn compare_command(&mut self, args: &str) -> Result<CommandOutcome> {
        use mpidbg_core::array::ArraySpec;
        let words = split_command_words(args);
        if words.len() < 3 {
            bail!("Usage: compare $a $b <expr> local=.. grid=.. [b:key=val ...] [eps=1e-6] [steps=N] [at=<expr>]");
        }
        let (ja, jb) = (words[0].clone(), words[1].clone());
        for j in [&ja, &jb] {
            if !self.jobs.contains_key(j) {
                bail!("no job named {j} (`job {j} run ...` first)");
            }
        }
        let (mut eps, mut steps, mut at) = (1e-6f64, 0usize, None::<String>);
        let (mut common, mut over_b): (Vec<String>, Vec<(String, String)>) =
            (Vec::new(), Vec::new());
        for t in &words[2..] {
            if let Some(v) = t.strip_prefix("eps=") {
                eps = v.parse().map_err(|_| anyhow::anyhow!("bad eps `{v}`"))?;
            } else if let Some(v) = t.strip_prefix("steps=") {
                steps = v.parse().map_err(|_| anyhow::anyhow!("bad steps `{v}`"))?;
            } else if let Some(v) = t.strip_prefix("at=") {
                at = Some(v.to_string());
            } else if let Some(kv) = t.strip_prefix("b:") {
                let (k, v) = kv
                    .split_once('=')
                    .ok_or_else(|| anyhow::anyhow!("expected b:key=value, got `{t}`"))?;
                over_b.push((k.to_string(), v.to_string()));
            } else {
                common.push(t.clone());
            }
        }
        let quote = |t: &str| {
            if t.contains(char::is_whitespace) || t.contains('\'') {
                format!("'{}'", t.replace('\'', "'\\''"))
            } else {
                t.to_string()
            }
        };
        let spec_a = ArraySpec::parse(
            &common
                .iter()
                .map(|t| quote(t))
                .collect::<Vec<_>>()
                .join(" "),
        )
        .map_err(|e| anyhow::anyhow!("{ja}: {e}"))?;
        // `$b` = the common tokens with `b:key=value` replacing the same key (or the expression).
        let mut toks_b = common.clone();
        for (k, v) in &over_b {
            if k == "expr" {
                toks_b[0] = v.clone();
                continue;
            }
            let pre = format!("{k}=");
            toks_b.retain(|t| !t.starts_with(&pre));
            toks_b.push(format!("{k}={v}"));
        }
        let spec_b = ArraySpec::parse(
            &toks_b
                .iter()
                .map(|t| quote(t))
                .collect::<Vec<_>>()
                .join(" "),
        )
        .map_err(|e| anyhow::anyhow!("{jb}: {e}"))?;

        let mut out = Vec::new();
        let mut step = 0usize;
        loop {
            let sa = self.jobs[&ja].clone();
            let sb = self.jobs[&jb].clone();
            let ga = match fetch_global(&sa, &spec_a).await? {
                Ok(g) => g,
                Err(t) => bail!("{ja}: {t}"),
            };
            let gb = match fetch_global(&sb, &spec_b).await? {
                Ok(g) => g,
                Err(t) => bail!("{jb}: {t}"),
            };
            if ga.shape != gb.shape {
                bail!(
                    "global shapes differ: {ja} {:?} vs {jb} {:?}",
                    ga.shape,
                    gb.shape
                );
            }
            let mut ndiff = 0usize;
            let mut maxd = 0f64;
            let mut first: Vec<(Vec<usize>, f64, f64)> = Vec::new();
            for (lin, (x, y)) in ga.data.iter().zip(&gb.data).enumerate() {
                let differs = if x.is_nan() || y.is_nan() {
                    x.is_nan() != y.is_nan()
                } else {
                    (x - y).abs() > eps
                };
                if !differs {
                    continue;
                }
                ndiff += 1;
                let d = (x - y).abs();
                if d.is_finite() && d > maxd {
                    maxd = d;
                }
                if first.len() < 10 {
                    let mut idx = vec![0; ga.shape.len()];
                    let mut rem = lin;
                    for k in (0..idx.len()).rev() {
                        idx[k] = rem % ga.shape[k];
                        rem /= ga.shape[k];
                    }
                    first.push((idx, *x, *y));
                }
            }
            let shape = ga
                .shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join("x");
            let mut scalars = String::new();
            if let Some(e) = &at {
                for j in [&ja, &jb] {
                    if let Ok(CommandOutcome::Output(t)) =
                        self.on_job(j, &format!("print {e}")).await
                    {
                        scalars.push_str(&format!("\n  {j}: {}", t.trim().replace('\n', " | ")));
                    }
                }
            }
            if ndiff == 0 {
                out.push(format!(
                    "step {step}: {ja} == {jb} on {} {shape} within eps={eps:e}{scalars}",
                    spec_a.expr
                ));
            } else {
                out.push(format!(
                    "DIVERGED at step {step}: {ndiff} cell(s) of {} {shape} differ by more than eps={eps:e} (max |{ja}-{jb}| = {maxd:e}){scalars}",
                    spec_a.expr
                ));
                for (idx, x, y) in &first {
                    out.push(format!(
                        "  ({}): {ja}={x} {jb}={y} |diff|={:e}",
                        idx.iter()
                            .map(|v| v.to_string())
                            .collect::<Vec<_>>()
                            .join(", "),
                        (x - y).abs()
                    ));
                }
                break;
            }
            if step >= steps {
                break;
            }
            step += 1;
            for j in [&ja, &jb] {
                if let Err(e) = self.on_job(j, "continue").await {
                    out.push(format!("{j} ended before step {step}: {e:#} -- no divergence in {step} comparison(s)"));
                    return Ok(CommandOutcome::Output(out.join("\n")));
                }
            }
        }
        Ok(CommandOutcome::Output(out.join("\n")))
    }
}
