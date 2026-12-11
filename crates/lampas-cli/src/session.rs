use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use clap::Parser;
use lampas_frame::{Capture, Frame};

#[derive(Default)]
pub struct Session {
    captures: HashMap<PathBuf, Rc<RefCell<Capture>>>,
    frames: HashMap<(PathBuf, u32), Rc<Frame>>,
}

impl Session {
    pub(crate) fn key(path: &Path) -> PathBuf {
        std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
    }

    pub fn load(&mut self, path: &Path) -> Result<Rc<RefCell<Capture>>, crate::Error> {
        let key = Self::key(path);
        if !self.captures.contains_key(&key) {
            let capture = Capture::load_metadata(path)?;
            self.captures
                .insert(key.clone(), Rc::new(RefCell::new(capture)));
        }
        let entry = self
            .captures
            .get(&key)
            .expect("lampas session cache holds the capture it just loaded");
        Ok(Rc::clone(entry))
    }

    pub fn frame(&mut self, path: &Path, index: u32) -> Result<Rc<Frame>, crate::Error> {
        let key = Self::key(path);
        if !self.frames.contains_key(&(key.clone(), index)) {
            let entry = self.load(path)?;
            let frame = Frame::build(&entry.borrow(), index)?;
            self.frames.insert((key.clone(), index), Rc::new(frame));
        }
        let frame = self
            .frames
            .get(&(key, index))
            .expect("lampas session cache holds the frame it just built");
        Ok(Rc::clone(frame))
    }

    pub fn unload(&mut self, path: &Path) -> bool {
        let key = Self::key(path);
        self.frames.retain(|(frame_key, _), _| frame_key != &key);
        self.captures.remove(&key).is_some()
    }

    pub fn loaded(&self) -> Vec<PathBuf> {
        let mut keys: Vec<PathBuf> = self.captures.keys().cloned().collect();
        keys.sort();
        keys
    }
}

fn tokenize(line: &str) -> Result<Vec<String>, String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut quoted = false;
    let mut active = false;
    for character in line.chars() {
        match character {
            '"' => {
                quoted = !quoted;
                active = true;
            }
            ' ' | '\t' if !quoted => {
                if active {
                    tokens.push(std::mem::take(&mut current));
                    active = false;
                }
            }
            _ => {
                current.push(character);
                active = true;
            }
        }
    }
    if quoted {
        return Err("unterminated quote".to_owned());
    }
    if active {
        tokens.push(current);
    }
    Ok(tokens)
}

pub const END_SENTINEL: &str = "@@lampas end";

fn report(out: &mut impl Write, text: &str, code: i32) -> std::io::Result<()> {
    if !text.is_empty() {
        out.write_all(text.as_bytes())?;
        if !text.ends_with('\n') {
            out.write_all(b"\n")?;
        }
    }
    out.write_all(format!("{END_SENTINEL} {code}\n").as_bytes())?;
    out.flush()
}

pub fn run_session<R: BufRead, W: Write>(
    reader: R,
    mut writer: W,
    interactive: bool,
) -> std::io::Result<()> {
    let mut session = Session::default();
    let mut lines = reader.lines();
    loop {
        if interactive {
            eprint!("lampas> ");
        }
        let Some(line) = lines.next() else {
            break;
        };
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if matches!(trimmed, "exit" | "quit") {
            break;
        }
        if let Some(rest) = trimmed.strip_prefix("unload ") {
            let removed = session.unload(Path::new(rest.trim()));
            report(
                &mut writer,
                &format!(
                    "unload {} {}\n",
                    rest.trim(),
                    if removed { "dropped" } else { "absent" }
                ),
                0,
            )?;
            continue;
        }
        if trimmed == "loaded" {
            let mut text = String::new();
            for path in session.loaded() {
                text.push_str(&format!("{}\n", path.display()));
            }
            report(&mut writer, &text, 0)?;
            continue;
        }
        let tokens = match tokenize(trimmed) {
            Ok(tokens) => tokens,
            Err(message) => {
                report(&mut writer, &format!("session: {message}\n"), 2)?;
                continue;
            }
        };
        if tokens.is_empty() {
            continue;
        }
        let mut argv = vec!["lampas".to_owned()];
        argv.extend(tokens);
        let parsed = crate::Arguments::try_parse_from(argv);
        match parsed {
            Ok(arguments) => {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    crate::execute(arguments.command, &mut session)
                }));
                match result {
                    Ok(Ok(output)) => report(&mut writer, &output, 0)?,
                    Ok(Err(error)) => {
                        report(&mut writer, &format!("error: {error}\n"), error.exit_code())?
                    }
                    Err(_) => report(&mut writer, "error: command panicked\n", 1)?,
                }
            }
            Err(error) => {
                report(&mut writer, &format!("error: {error}\n"), 2)?;
            }
        }
    }
    Ok(())
}

pub fn run() -> ! {
    let stdin = std::io::stdin();
    let interactive = stdin.is_terminal();
    if interactive {
        eprintln!(
            "lampas session; one command per line, empty arguments like \"a b\" quote, exit quits"
        );
    }
    match run_session(stdin.lock(), std::io::stdout(), interactive) {
        Ok(()) => std::process::exit(0),
        Err(error) => {
            eprintln!("lampas session: {error}");
            std::process::exit(1);
        }
    }
}
