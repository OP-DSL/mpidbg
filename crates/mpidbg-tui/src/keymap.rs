//! Configurable key bindings.
//!
//! Defaults follow GDB's one-letter commands (`c` continue, `n` next, `s` step, `f` finish) and
//! keep the DDT-style function keys. Override them in `$MPIDBG_KEYS`, else
//! `$XDG_CONFIG_HOME/mpidbg/keys.conf`, else `~/.config/mpidbg/keys.conf`:
//!
//! ```text
//! # action = key[, key...]     replaces that action's bindings
//! next = n, F10
//! step = s
//! interrupt = ctrl-p
//! unbind = F6                  frees a key
//! ```
//!
//! Keys: a character (`n`, `S`, `:`), `F1`..`F24`, `tab`, `backtab`, `enter`, `esc`, `space`,
//! `up`/`down`/`left`/`right`, `pageup`/`pagedown`/`home`/`end`, with optional `ctrl-`, `shift-`,
//! `alt-` prefixes.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Action {
    Continue,
    Interrupt,
    Next,
    Step,
    Finish,
    MsgQueues,
    PaneNext,
    PanePrev,
    Command,
    Quit,
    /// Locals pane: define `$outliers` for the selected variable.
    Outliers,
    /// Locals pane: cross-process comparison modal.
    Compare,
    /// Locals pane: cross-rank statistics report in the console.
    Stats,
    /// Source pane: run to the cursor line (`until <file>:<line>`).
    RunToCursor,
    /// Locals pane: classify the selected pointer (`ptrinfo <var>`).
    PtrInfo,
    /// Locals pane: add a write watchpoint on the selected variable (`watch <var>`).
    Watch,
    /// Open the Memory / Heap overlay (`heap`, `heap sites`, `heap gpu`).
    HeapView,
    /// Open the interactive Breakpoints & Watchpoints overlay (`B` / `F7`).
    BreakpointsView,
    /// Open the Disassembly overlay (`D`).
    DisassemblyView,
    /// Open the cross-rank Registers overlay (`R`).
    RegistersView,
}

pub const ALL_ACTIONS: [Action; 20] = [
    Action::Continue,
    Action::Interrupt,
    Action::Next,
    Action::Step,
    Action::Finish,
    Action::RunToCursor,
    Action::MsgQueues,
    Action::HeapView,
    Action::BreakpointsView,
    Action::DisassemblyView,
    Action::RegistersView,
    Action::PaneNext,
    Action::PanePrev,
    Action::Command,
    Action::Quit,
    Action::Outliers,
    Action::Compare,
    Action::Stats,
    Action::PtrInfo,
    Action::Watch,
];

impl Action {
    pub fn name(self) -> &'static str {
        match self {
            Action::Continue => "continue",
            Action::Interrupt => "interrupt",
            Action::Next => "next",
            Action::Step => "step",
            Action::Finish => "finish",
            Action::MsgQueues => "msgq",
            Action::PaneNext => "pane-next",
            Action::PanePrev => "pane-prev",
            Action::Command => "command",
            Action::Quit => "quit",
            Action::Outliers => "outliers",
            Action::Compare => "compare",
            Action::Stats => "stats",
            Action::RunToCursor => "run-to-cursor",
            Action::PtrInfo => "ptrinfo",
            Action::Watch => "watch",
            Action::HeapView => "heap",
            Action::BreakpointsView => "breakpoints",
            Action::DisassemblyView => "disas",
            Action::RegistersView => "regs",
        }
    }

    pub fn from_name(s: &str) -> Option<Action> {
        ALL_ACTIONS
            .iter()
            .copied()
            .find(|a| a.name() == s.trim().to_ascii_lowercase().replace('_', "-"))
    }

    /// Short label shown on the bottom hint bar.
    pub fn label(self) -> &'static str {
        match self {
            Action::Continue => "Cont",
            Action::Interrupt => "Pause",
            Action::Next => "Next",
            Action::Step => "Step",
            Action::Finish => "Finish",
            Action::MsgQueues => "MsgQ/Deadlock",
            Action::PaneNext => "Pane",
            Action::PanePrev => "Pane-",
            Action::Command => "Cmd",
            Action::Quit => "Quit",
            Action::Outliers => "Outliers",
            Action::Compare => "Compare",
            Action::Stats => "Stats",
            Action::RunToCursor => "Until",
            Action::PtrInfo => "PtrInfo",
            Action::Watch => "Watch",
            Action::HeapView => "Heap",
            Action::BreakpointsView => "Breaks",
            Action::DisassemblyView => "Disas",
            Action::RegistersView => "Regs",
        }
    }
}

type Chord = (KeyCode, KeyModifiers);

#[derive(Debug, Clone)]
pub struct KeyMap {
    binds: HashMap<Chord, (Action, u32)>,
    seq: u32,
    /// Warnings from parsing the config file (shown in the console at startup).
    pub warnings: Vec<String>,
}

fn norm(code: KeyCode, mods: KeyModifiers) -> Chord {
    // Shift is already folded into the character for `S`, `:` etc.
    match code {
        KeyCode::Char(_) => (code, mods & !KeyModifiers::SHIFT),
        // Terminals report BackTab with or without the SHIFT flag.
        KeyCode::BackTab => (code, KeyModifiers::NONE),
        _ => (code, mods),
    }
}

pub fn parse_key(spec: &str) -> Result<Chord, String> {
    let mut mods = KeyModifiers::NONE;
    let mut rest = spec.trim();
    loop {
        let lower = rest.to_ascii_lowercase();
        let (m, n) = if lower.starts_with("ctrl-") {
            (KeyModifiers::CONTROL, 5)
        } else if lower.starts_with("c-") && rest.len() > 2 {
            (KeyModifiers::CONTROL, 2)
        } else if lower.starts_with("shift-") {
            (KeyModifiers::SHIFT, 6)
        } else if lower.starts_with("alt-") {
            (KeyModifiers::ALT, 4)
        } else {
            break;
        };
        mods |= m;
        rest = &rest[n..];
    }
    let lower = rest.to_ascii_lowercase();
    let code = match lower.as_str() {
        "tab" => KeyCode::Tab,
        "backtab" => KeyCode::BackTab,
        "enter" | "return" => KeyCode::Enter,
        "esc" | "escape" => KeyCode::Esc,
        "space" => KeyCode::Char(' '),
        "up" => KeyCode::Up,
        "down" => KeyCode::Down,
        "left" => KeyCode::Left,
        "right" => KeyCode::Right,
        "pageup" => KeyCode::PageUp,
        "pagedown" => KeyCode::PageDown,
        "home" => KeyCode::Home,
        "end" => KeyCode::End,
        l if l.starts_with('f') && l[1..].parse::<u8>().is_ok_and(|n| (1..=24).contains(&n)) => {
            KeyCode::F(l[1..].parse().unwrap())
        }
        _ => {
            let mut it = rest.chars();
            match (it.next(), it.next()) {
                (Some(c), None) => {
                    // `ctrl-x` is reported as lowercase; `shift-s` as the uppercase char.
                    if mods.contains(KeyModifiers::SHIFT) && c.is_ascii_alphabetic() {
                        mods &= !KeyModifiers::SHIFT;
                        KeyCode::Char(c.to_ascii_uppercase())
                    } else if mods.contains(KeyModifiers::CONTROL) {
                        KeyCode::Char(c.to_ascii_lowercase())
                    } else {
                        KeyCode::Char(c)
                    }
                }
                _ => return Err(format!("unknown key `{spec}`")),
            }
        }
    };
    Ok(norm(code, mods))
}

pub fn display_key((code, mods): Chord) -> String {
    let base = match code {
        KeyCode::F(n) => format!("F{n}"),
        KeyCode::Char(' ') => "Space".into(),
        KeyCode::Char(c) => c.to_string(),
        KeyCode::Tab => "Tab".into(),
        KeyCode::BackTab => "⇧Tab".into(),
        KeyCode::Enter => "Enter".into(),
        KeyCode::Esc => "Esc".into(),
        other => format!("{other:?}"),
    };
    let mut s = String::new();
    if mods.contains(KeyModifiers::CONTROL) {
        s.push('^');
    }
    if mods.contains(KeyModifiers::ALT) {
        s.push_str("M-");
    }
    if mods.contains(KeyModifiers::SHIFT) && !matches!(code, KeyCode::BackTab) {
        s.push('⇧');
    }
    s + &base
}

impl Default for KeyMap {
    fn default() -> Self {
        let mut km = KeyMap {
            binds: HashMap::new(),
            seq: 0,
            warnings: Vec::new(),
        };
        for (action, keys) in [
            (Action::Continue, &["c", "F5"][..]),
            (Action::Interrupt, &["p", "F6"]),
            (Action::Next, &["n", "F10"]),
            (Action::Step, &["s", "F11"]),
            (Action::Finish, &["f", "shift-F11"]),
            (Action::RunToCursor, &["r", "F4"]),
            (Action::MsgQueues, &["m", "F8"]),
            (Action::HeapView, &["H", "F9"]),
            (Action::BreakpointsView, &["B", "F7"]),
            (Action::DisassemblyView, &["D"]),
            (Action::RegistersView, &["R"]),
            (Action::PaneNext, &["tab"]),
            (Action::PanePrev, &["backtab"]),
            (Action::Command, &[":"]),
            (Action::Quit, &["q"]),
            (Action::Outliers, &["o"]),
            (Action::Compare, &["v"]),
            (Action::Stats, &["S"]),
            (Action::PtrInfo, &["P"]),
            (Action::Watch, &["w"]),
        ] {
            for k in keys {
                km.bind(parse_key(k).expect("default key"), action);
            }
        }
        km
    }
}

impl KeyMap {
    pub fn lookup(&self, key: &KeyEvent) -> Option<Action> {
        self.binds
            .get(&norm(key.code, key.modifiers))
            .map(|(a, _)| *a)
    }

    fn bind(&mut self, chord: Chord, action: Action) {
        self.seq += 1;
        self.binds.insert(chord, (action, self.seq));
    }

    /// Keys bound to `action` in the order they were configured (primary first).
    pub fn keys_for(&self, action: Action) -> Vec<Chord> {
        let mut v: Vec<(u32, Chord)> = self
            .binds
            .iter()
            .filter(|(_, (a, _))| *a == action)
            .map(|(k, (_, n))| (*n, *k))
            .collect();
        v.sort_by_key(|(n, _)| *n);
        v.into_iter().map(|(_, k)| k).collect()
    }

    pub fn primary_label(&self, action: Action) -> String {
        self.keys_for(action)
            .first()
            .map(|k| display_key(*k))
            .unwrap_or_else(|| "–".into())
    }

    /// Applies `action = key, key` / `unbind = key` lines on top of the current bindings.
    pub fn apply_config(&mut self, text: &str) {
        for (i, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let Some((lhs, rhs)) = line.split_once('=') else {
                self.warnings.push(format!(
                    "keys line {}: expected `action = key[, key]`",
                    i + 1
                ));
                continue;
            };
            let (lhs, keys): (&str, Vec<&str>) = (
                lhs.trim(),
                rhs.split(',')
                    .map(str::trim)
                    .filter(|k| !k.is_empty())
                    .collect(),
            );
            let mut parsed = Vec::new();
            for k in &keys {
                match parse_key(k) {
                    Ok(c) => parsed.push(c),
                    Err(e) => self.warnings.push(format!("keys line {}: {e}", i + 1)),
                }
            }
            if lhs.eq_ignore_ascii_case("unbind") {
                for c in parsed {
                    self.binds.remove(&c);
                }
                continue;
            }
            let Some(action) = Action::from_name(lhs) else {
                self.warnings.push(format!(
                    "keys line {}: unknown action `{lhs}` (known: {})",
                    i + 1,
                    ALL_ACTIONS.map(|a| a.name()).join(", ")
                ));
                continue;
            };
            self.binds.retain(|_, (a, _)| *a != action);
            for c in parsed {
                self.bind(c, action);
            }
        }
    }

    /// Defaults plus the user's config file, if any.
    pub fn load() -> Self {
        let mut km = KeyMap::default();
        let path = std::env::var_os("MPIDBG_KEYS")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("XDG_CONFIG_HOME")
                    .map(|d| std::path::PathBuf::from(d).join("mpidbg/keys.conf"))
                    .or_else(|| {
                        std::env::var_os("HOME")
                            .map(|h| std::path::PathBuf::from(h).join(".config/mpidbg/keys.conf"))
                    })
            });
        if let Some(p) = path {
            match std::fs::read_to_string(&p) {
                Ok(t) => km.apply_config(&t),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => km
                    .warnings
                    .push(format!("cannot read {}: {e}", p.display())),
            }
        }
        km
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(c: KeyCode, m: KeyModifiers) -> KeyEvent {
        KeyEvent::new(c, m)
    }

    #[test]
    fn defaults_are_gdb_letters_plus_function_keys() {
        let k = KeyMap::default();
        let none = KeyModifiers::NONE;
        assert_eq!(
            k.lookup(&ev(KeyCode::Char('c'), none)),
            Some(Action::Continue)
        );
        assert_eq!(k.lookup(&ev(KeyCode::Char('n'), none)), Some(Action::Next));
        assert_eq!(k.lookup(&ev(KeyCode::Char('s'), none)), Some(Action::Step));
        assert_eq!(
            k.lookup(&ev(KeyCode::Char('f'), none)),
            Some(Action::Finish)
        );
        assert_eq!(k.lookup(&ev(KeyCode::F(5), none)), Some(Action::Continue));
        assert_eq!(
            k.lookup(&ev(KeyCode::F(11), KeyModifiers::SHIFT)),
            Some(Action::Finish)
        );
        assert_eq!(k.lookup(&ev(KeyCode::F(11), none)), Some(Action::Step));
        // `S` arrives as Char('S') + SHIFT from the terminal.
        assert_eq!(
            k.lookup(&ev(KeyCode::Char('S'), KeyModifiers::SHIFT)),
            Some(Action::Stats)
        );
        assert_eq!(k.primary_label(Action::Next), "n");
    }

    #[test]
    fn config_replaces_bindings_and_reports_errors() {
        let mut k = KeyMap::default();
        k.apply_config(
            "next = j\nstep = ctrl-s, F2\nunbind = F5\nbogus = x\nfinish = nokey\nnoequals\n",
        );
        let none = KeyModifiers::NONE;
        assert_eq!(k.lookup(&ev(KeyCode::Char('j'), none)), Some(Action::Next));
        assert_eq!(
            k.lookup(&ev(KeyCode::Char('n'), none)),
            None,
            "old binding replaced"
        );
        assert_eq!(k.lookup(&ev(KeyCode::F(10), none)), None);
        assert_eq!(
            k.lookup(&ev(KeyCode::Char('s'), KeyModifiers::CONTROL)),
            Some(Action::Step)
        );
        assert_eq!(k.lookup(&ev(KeyCode::F(2), none)), Some(Action::Step));
        assert_eq!(k.lookup(&ev(KeyCode::F(5), none)), None, "unbound");
        assert_eq!(
            k.lookup(&ev(KeyCode::Char('c'), none)),
            Some(Action::Continue),
            "untouched"
        );
        assert_eq!(k.warnings.len(), 3, "{:?}", k.warnings);
        assert_eq!(k.primary_label(Action::Step), "^s");
    }

    #[test]
    fn key_specs_parse() {
        assert_eq!(
            parse_key("F10").unwrap(),
            (KeyCode::F(10), KeyModifiers::NONE)
        );
        assert_eq!(
            parse_key("shift-f11").unwrap(),
            (KeyCode::F(11), KeyModifiers::SHIFT)
        );
        assert_eq!(
            parse_key("S").unwrap(),
            (KeyCode::Char('S'), KeyModifiers::NONE)
        );
        assert_eq!(
            parse_key("shift-s").unwrap(),
            (KeyCode::Char('S'), KeyModifiers::NONE)
        );
        assert_eq!(
            parse_key("Tab").unwrap(),
            (KeyCode::Tab, KeyModifiers::NONE)
        );
        assert!(parse_key("hyper-x").is_err());
    }
}
