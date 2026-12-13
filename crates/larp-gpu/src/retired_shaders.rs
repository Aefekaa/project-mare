/// Replacements that shipped broken and are no longer shipped. A launcher
/// update only adds and overwrites files, so their `.dxil` can still be in
/// an installed folder; skipping them by name keeps the translation in use.
/// Take a name out of this list when a fixed replacement comes back.
const RETIRED: &[&str] = &[
    // Fork (otimiza/folhagem): the mesh replacements of #16 (packed-meshlet fix) and the graphics-stage
    // replacements of #109 / #123 / #31 / #63 / #80 are back, each user-data row read at itself plus the
    // host's zero (USER_ZERO, #2811) at the dword the program's NVIDIA translation has it.
    // VS_TileGridDefaultPass stays out: it leaves two of the title's vertex inputs undeclared and is
    // larger than its translation.
    "e732a8b4bea4c0dd.vertex",
    // #663, #675: the 0.6.0 local light march leaves bright blocks in nightclub fog.
    "6697dff15287e544.compute",
];
