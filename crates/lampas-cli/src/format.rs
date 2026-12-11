pub fn bytes(value: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut size = value as f64;
    let mut unit = 0;
    while size >= 1024.0 && unit + 1 < UNITS.len() {
        size /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        return format!("{value}B");
    }
    let text = decimal(size, 1);
    if text == "1024" && unit + 1 < UNITS.len() {
        return format!("{}{}", decimal(size / 1024.0, 1), UNITS[unit + 1]);
    }
    format!("{}{}", text, UNITS[unit])
}

pub fn duration(nanos: u64) -> String {
    const UNITS: [&str; 4] = ["ns", "us", "ms", "s"];
    let mut value = nanos as f64;
    let mut unit = 0;
    while value >= 1_000.0 && unit + 1 < UNITS.len() {
        value /= 1_000.0;
        unit += 1;
    }
    if unit == 0 {
        return format!("{nanos}ns");
    }
    let places = if unit == UNITS.len() - 1 { 2 } else { 1 };
    let text = decimal(value, places);
    if text == "1000" && unit + 1 < UNITS.len() {
        let promoted_places = if unit + 1 == UNITS.len() - 1 { 2 } else { 1 };
        return format!(
            "{}{}",
            decimal(value / 1_000.0, promoted_places),
            UNITS[unit + 1]
        );
    }
    format!("{text}{}", UNITS[unit])
}

pub fn decimal(value: f64, places: usize) -> String {
    let text = format!("{value:.places$}");
    let trimmed = text.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() {
        "0".to_owned()
    } else {
        trimmed.to_owned()
    }
}

pub fn short(value: f64) -> String {
    if value.fract() == 0.0 && value.abs() < 1e15 {
        format!("{value:.0}")
    } else {
        decimal(value, 2)
    }
}

pub fn quote(text: &str) -> String {
    if text.is_empty() {
        return "-".to_owned();
    }
    let bare = text
        .chars()
        .all(|character| !character.is_whitespace() && character != '"' && !character.is_control());
    if bare {
        return text.to_owned();
    }
    let mut quoted = String::with_capacity(text.len() + 2);
    quoted.push('"');
    for character in text.chars() {
        match character {
            '"' => quoted.push_str("\\\""),
            '\n' => quoted.push_str("\\n"),
            '\r' => quoted.push_str("\\r"),
            '\t' => quoted.push_str("\\t"),
            other => quoted.push(other),
        }
    }
    quoted.push('"');
    quoted
}

pub fn list(items: &[String]) -> String {
    if items.is_empty() {
        "-".to_owned()
    } else {
        items.join(",")
    }
}

pub fn flag(value: bool) -> u8 {
    u8::from(value)
}

pub fn layout(previous: Option<u32>, next: Option<u32>) -> String {
    match (previous, next) {
        (Some(previous), Some(next)) => format!(
            "{}>{}",
            lampas_model::vulkan::names::image_layout(previous).unwrap_or("?"),
            lampas_model::vulkan::names::image_layout(next).unwrap_or("?")
        ),
        (_, Some(next)) => lampas_model::vulkan::names::image_layout(next)
            .unwrap_or("?")
            .to_owned(),
        _ => "-".to_owned(),
    }
}

pub fn access(value: lampas_frame::ResourceAccess) -> &'static str {
    use lampas_frame::ResourceAccess;
    match value {
        ResourceAccess::Read => "R",
        ResourceAccess::Write => "W",
        ResourceAccess::ReadWrite => "RW",
    }
}

pub fn span(value: lampas_frame::ResourceSpan) -> String {
    value.describe()
}
