//! The key list. The first entries make the hint row.

/// Keys and what they do. `HINTS` of them (the first ones) are shown all the time.
pub const KEYS: [(&str, &str); 13] = [
    ("W A S D", "drive and turn"),
    ("Space", "spill water ahead"),
    ("C", "camera view"),
    ("M", "demo on and off"),
    ("R", "reset robot"),
    ("H", "show or hide this list"),
    ("G", "put ghost on robot"),
    ("Tab", "next tyre"),
    ("P", "next payload (0, 20, 40 kg)"),
    ("N", "random floor"),
    ("F", "quality: low, medium, high"),
    ("T", "show paths in the hall"),
    ("Esc", "quit"),
];

/// Hint row: (key, short meaning).
pub const HINTS: [(&str, &str); 6] = [
    ("W A S D", "drive"),
    ("Space", "spill"),
    ("C", "camera"),
    ("M", "demo"),
    ("R", "reset"),
    ("H", "all keys"),
];
