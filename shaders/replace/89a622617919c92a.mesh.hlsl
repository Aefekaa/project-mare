// Native HLSL 6.6 replacement for 89a622617919c92a (skinned 4-bone prop foliage mesh shader).
// Replaces the 10,961-line / 5,959-ISA GCN-translated mesh shader with a clean SM 6.6
// mesh shader sharing foliage_mesh_common.hlsli.

#define FOLIAGE_SKINNED        1
#define FOLIAGE_CUR_INST_OFF   160u
#define FOLIAGE_MESHLET_OFF    192u
#define FOLIAGE_JITTER_OFF     224u
#define FOLIAGE_INST_META_OFF  288u
#define FOLIAGE_CULL_MASK_OFF  320u
#define FOLIAGE_WIND_CURVE_OFF 352u
#define FOLIAGE_CAM_CBV_OFF    384u

#include "foliage_mesh_common.hlsli"
