// Native HLSL 6.6 replacement for adc5c689b0552cc2 (rigid prop foliage mesh shader).
// Replaces the 10,305-line / 5,726-ISA GCN-translated mesh shader with a clean SM 6.6
// mesh shader sharing foliage_mesh_common.hlsli.

#define FOLIAGE_SKINNED        0
#define FOLIAGE_CUR_INST_OFF   128u
#define FOLIAGE_MESHLET_OFF    160u
#define FOLIAGE_JITTER_OFF     192u
#define FOLIAGE_INST_META_OFF  224u
#define FOLIAGE_CULL_MASK_OFF  256u
#define FOLIAGE_WIND_CURVE_OFF 288u
#define FOLIAGE_CAM_CBV_OFF    320u

#include "foliage_mesh_common.hlsli"
