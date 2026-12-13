# Disabled replacements

These hand-written mesh shaders shipped in v0.4.6–v0.4.8 and are not built or shipped since v0.4.9,
because they cause vertex explosions on palms, plants and ground cover (issue #16). The layer uses
its own translated shader for these hashes instead.

- `adc5c689b0552cc2` rigid prop foliage, `89a622617919c92a` skinned prop foliage (both use `foliage_mesh_common.hlsli`)
- `a6a6702e5c2a8ba9` ground cover
- `b7a81f5b96f4ca93` PBR meshlet shader (removed with the others in the user test that cleared the bug; not shown to be faulty)

Known bug (foliage_mesh_common.hlsli and a6a6702e): in packed meshlet groups (`packShift != 0`) the
meshlet is chosen from the vertex-side index `subV`, but the triangle side indexes that meshlet's
triangle list with `localP`/`subP`, and strides use each meshlet's own counts instead of the pack
counts. Triangles then join vertices of the wrong meshlet. Fix that, verify against the translated
shader (LARP_SHADER_SAVE) at the gas station with plants, and only then move a file back to `../replace/`.

Fork note (otimiza/folhagem): `adc5c689`, `89a62261` (with `foliage_mesh_common.hlsli`) and `a6a6702e` are back in
`../replace/` with their original packed-meshlet code unchanged. The NVIDIA translations of adc5c689 and a6a6702e
(LARP_SHADER_SAVE) do the same as that code: one meshlet descriptor, from `subV`, for both sides, `localP` from `subP`,
strides by that meshlet's own counts. So the "known bug" above is not what the game does. A first run with that
"fix" applied (13/12) showed models stretching now and then; it is reverted. Every row is still read at itself plus the host's zero (`ud[4].y`, USER_ZERO, dword 17 in the NVIDIA
translation of all three). Output signatures checked equal to the NVIDIA translation's. Not yet checked in game.
`b7a81f5b` (MS_VS_TransformD) is back the same way (zero at `ud[4].y`); its translation does not use the packed
meshlet mode, so the #16 fix does not apply to it.

The graphics-stage replacements retired for #109 / #31 / #63 (no `USER_ZERO`) are back too, each reading the zero
where its own NVIDIA translation has it: `ud[4].y` for `prop_foliage_gbuffer.hlsli` (64ea0f34, 6539386a),
`43e24028`, `43fc2af1` and `ped_mesh_common.hlsli` (f841ad74, 5bd95fde); `ud[3].w` for `tiled_light_rect.hlsli`
(1d7b3021, 23f70fe3, 25ebc920, 72c739b6) and `2d0cace6`; `ud[2].z` for `456f02b5`. The cbuffer sizes equal the
translations'. Input/output signatures checked equal (f841ad74 differs only in element order, same registers).
`e732a8b4` stays retired (`crates/larp-gpu/src/retired_shaders.rs`).
