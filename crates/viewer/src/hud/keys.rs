//! The key list. The first entries make the hint row.

/// Keys and what they do. `HINTS` of them (the first ones) are shown all the time.
pub const KEYS: [(&str, &str); 17] = [
    ("W A S D", "drive the selected robot"),
    ("[  ]  or click", "previous, next, pick robot"),
    ("Space", "spill water ahead of it"),
    ("C", "camera view"),
    ("M", "demo on and off (one robot)"),
    ("R", "reset robot"),
    ("H", "show or hide this list"),
    ("G", "put ghost on robot (one robot)"),
    ("Tab", "next tyre (one robot)"),
    ("P", "next payload (one robot)"),
    ("N", "random floor"),
    ("F", "quality: low, medium, high"),
    ("T", "show paths in the hall"),
    ("L", "shared floor map on and off (with --stage e)"),
    ("Esc", "quit"),
    ("", "A fleet robot you drive goes back"),
    ("", "to traffic 3 s after the last key"),
];

/// Hint row: (key, short meaning).
pub const HINTS: [(&str, &str); 6] = [
    ("W A S D", "drive"),
    ("[ ]", "robot"),
    ("Space", "spill"),
    ("C", "camera"),
    ("R", "reset"),
    ("H", "all keys"),
];
