// Shared HLSL 6.6 implementation for PS_PropFoliageDeferredTo_GBuffer:
//   - 6539386abadf88c7.pixel.hlsl (FOLIAGE_JITTER_TABLE_B_OFF = 224u, FOLIAGE_CAM_CBV_TABLE_B_OFF = 384u)
//   - 64ea0f3428db6a24.pixel.hlsl (FOLIAGE_JITTER_TABLE_B_OFF = 192u, FOLIAGE_CAM_CBV_TABLE_B_OFF = 320u)
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (16 dwords):
//     ud[2].x = slot 0 table (A), ud[2].y = slot 1 table (B), ud[2].z = slot 2 table (C),
//     ud[3].z = slot 4 Constants dword 1 (matByteOff).
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
// - No static samplers (uses SamplerDescriptorHeap[82, 75, 67]).
// - ISG1 matches paired Mesh Shaders (89a62261 / adc5c689) registers 0..9 identically.
// - OSG1: SV_Target0 (xyzw), SV_Target1 (xyzw), SV_Target2 (xy).
//
// Optimizations vs translated DXIL (1,762 IR insts, live_quad_kills=2, 31 quadReadLaneAt):
// - Native HLSL `discard` eliminates software live_quad_kills tracking and lets hardware kill
//   all-dead foliage quads immediately at Kill #1 before voxel occlusion & normal/spec samples.
// - `if (!IsHelperLane())` skips the voxel volume loop and 27-tap bitfield reads for helper/killed
//   lanes while keeping helper lanes alive for valid normal/spec Sample() and ddx/ddy derivatives.
// - Native `ddx_coarse`/`ddy_coarse` eliminates all 31 manual `quadReadLaneAt` swizzles.
// - Skips grazing-angle derivative/cross/normalize/pow completely when `grazingExp == 0`.
// - Hoists voxel volume descriptor handle + `maxDist` out of the volume loop and vectorizes the
//   84-byte volume struct from 20 scalar loads into 4x Load4 + Load3 + Load.
// - Skips ~48% of the 27 voxel taps (`d2 >= 2.25f` when `falloffExp > 0`, where weight == 0 exactly).
// - Eliminates all 67 v_mul_legacy_f32 5-inst sequences and 3 bogus WaveReadLaneFirst calls.

cbuffer UserData : register(b0, space0)
{
    // Row 4 .y (dword 17): the dword the host sets to 0 on NVIDIA (USER_ZERO, LarpCity
    // #2811), where the NVIDIA translation of this program has it. Every other row is read at itself
    // plus that zero, as the translation does: the driver returns stale root constants for some reads
    // at a row the code names (black objects, flicker, tree models swapping: #109, #31, #63).
    uint4 ud[5];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

static const uint TITLE_VIEW_LIMIT = 606782u;
static const uint HEAP_VIEW_SLOT   = 606783u;
static const uint NULL_VIEW_SLOT   = 999999u;
static const uint SHIFT_MAX_SLOT   = 2097151u;
static const uint RAW_MAX_OFFSET   = 2147483584u;

uint table_word(uint table_base, uint byte_off)
{
    return t_tables.Load(((table_base + byte_off) >> 5u) << 2u);
}

ByteAddressBuffer open_cbv(uint table_base, uint byte_off, out uint base_off)
{
    uint w = table_word(table_base, byte_off);
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : 0u;
    uint slot = min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

ByteAddressBuffer open_raw(uint table_base, uint byte_off, out uint base_off)
{
    uint w = table_word(table_base, byte_off);
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2u);
    uint slot = min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

uint raw_off(uint base_off, uint off)
{
    uint sum = base_off + off;
    return min((sum < base_off) ? off : sum, RAW_MAX_OFFSET);
}

uint title_slot(uint idx)
{
    return min(idx & 0x07ffffffu, TITLE_VIEW_LIMIT);
}

float3 safe_normalize(float3 v)
{
    float l2 = dot(v, v);
    return (l2 > 0.0f) ? (v * rsqrt(l2)) : float3(0.0f, 0.0f, 0.0f);
}

float rdn_frac(float x)
{
    float r = frac(x);
    return (r >= 1.0f) ? asfloat(0x3f7fffffu) : r;
}

struct PSInput
{
    noperspective float4 svPos        : SV_Position;   // reg 0: xyzw
    linear float4        tc0          : TEXCOORD0;     // reg 1: xyzw
    linear float3        tc1          : TEXCOORD1;     // reg 2: xyz
    linear float         color3       : COLOR3;        // reg 2: w
    linear float3        tc11         : TEXCOORD11;    // reg 3: xyz
    linear float3        tc2          : TEXCOORD2;     // reg 4: xyz
    linear float3        tc3          : TEXCOORD3;     // reg 5: xyz
    linear float3        tc4          : TEXCOORD4;     // reg 6: xyz
    nointerpolation uint tc5          : TEXCOORD5;     // reg 7: x
    nointerpolation uint isFrontFace  : SV_IsFrontFace;// reg 7: y
    linear float4        color1       : COLOR1;        // reg 8: xyzw
    linear float4        tc6          : TEXCOORD6;     // reg 9: xyzw
};

struct PSOutput
{
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float2 rt2 : SV_Target2;
};

PSOutput main(PSInput inp)
{
    const uint udZero = ud[4].y;
    const uint tabA       = ud[2u + udZero].x;
    const uint tabB       = ud[2u + udZero].y;
    const uint tabC       = ud[2u + udZero].z;
    const uint matByteOff = ud[3u + udZero].z;

    const float2 uv = inp.tc0.xy;
    const float faceSign = (inp.isFrontFace != 0u) ? 1.0f : -1.0f;

    // Bindless texture indices from buffer at table A + 0xac0 (2752), also used as voxel bitfield buffer.
    uint matBase;
    ByteAddressBuffer matBuf = open_raw(tabA, 2752u, matBase);
    uint3 texIndices = matBuf.Load3(raw_off(matBase, matByteOff));
    const uint albedoSlot = title_slot(texIndices.x);
    const uint specSlot   = title_slot(texIndices.y);
    const uint normSlot   = title_slot(texIndices.z);

    // Sample albedo texture (SamplerDescriptorHeap[82]) before Kill #1.
    Texture2D<float4> albedoTex = ResourceDescriptorHeap[albedoSlot];
    SamplerState sampAlbedo = SamplerDescriptorHeap[82];
    float4 albedo = albedoTex.Sample(sampAlbedo, uv);

    // Open material CBV (table C + 0x000) and check Kill #1 (grazing-angle / alpha cutoff).
    uint cbCBase;
    ByteAddressBuffer cbC = open_cbv(tabC, 0u, cbCBase);
    float2 grazingParams = asfloat(cbC.Load2(min(cbCBase + 160u, RAW_MAX_OFFSET))); // 0xa0: (exp, maxCutoff)
    const float grazingExp = grazingParams.x;
    const float maxCutoff  = grazingParams.y;

    [branch]
    if (grazingExp != 0.0f)
    {
        float baseCutoff = asfloat(cbC.Load(min(cbCBase + 156u, RAW_MAX_OFFSET))); // 0x9c
        float3 dpdx = ddx_coarse(inp.tc11);
        float3 dpdy = ddy_coarse(inp.tc11);
        float3 faceN = safe_normalize(cross(dpdx, dpdy));
        float3 viewN = safe_normalize(inp.tc11);
        float ndotv = abs(dot(viewN, faceN));
        float thresh = min(maxCutoff, baseCutoff + (1.0f - exp2(grazingExp * log2(ndotv))));
        if (thresh > saturate(albedo.a))
        {
            discard;
        }
    }
    else
    {
        float baseCutoff = asfloat(cbC.Load(min(cbCBase + 156u, RAW_MAX_OFFSET))); // 0x9c
        [branch]
        if (baseCutoff != 0.0f)
        {
            float thresh = min(maxCutoff, baseCutoff);
            if (thresh > saturate(albedo.a))
            {
                discard;
            }
        }
    }

    // Object metadata lookup: table B + 0x60 -> table A + 0xb20 -> table A + 0x320.
    uint propBase;
    ByteAddressBuffer propBuf = open_raw(tabB, 96u, propBase);
    uint propIdx = propBuf.Load(raw_off(propBase, 20u));

    uint objTblBase;
    ByteAddressBuffer objTblBuf = open_raw(tabA, 2848u, objTblBase);
    uint objPacked = objTblBuf.Load(raw_off(objTblBase, propIdx * 48u + 36u));
    const uint objOff = (objPacked & 0xffffu) * 76u;

    uint voxCfgBase;
    ByteAddressBuffer voxCfgBuf = open_raw(tabA, 288u, voxCfgBase);
    uint voxGlobalFlags = voxCfgBuf.Load(raw_off(voxCfgBase, 40u));

    uint objVoxBase;
    ByteAddressBuffer objVoxBuf = open_raw(tabA, 800u, objVoxBase);
    uint objFlags = objVoxBuf.Load(raw_off(objVoxBase, objOff + 72u));

    // Voxel occlusion: skipped by helper/killed lanes (does not feed any derivative).
    float voxOcc = 1.0f;
    [branch]
    if ((voxGlobalFlags & 1u) == 1u && (objFlags & 16u) == 0u && !IsHelperLane())
    {
        uint camBase;
        ByteAddressBuffer camCb = open_cbv(tabB, FOLIAGE_CAM_CBV_TABLE_B_OFF, camBase);
        float3 camOrigin = asfloat(camCb.Load3(min(camBase + 192u, RAW_MAX_OFFSET)));
        float3 relPos = inp.tc4 - camOrigin;

        uint volCount = min(objVoxBuf.Load(raw_off(objVoxBase, objOff)), 128u);
        [branch]
        if (volCount > 0u)
        {
            uint voxDescBase;
            ByteAddressBuffer voxDescBuf = open_raw(tabA, 2272u, voxDescBase);
            float maxDist = max(asfloat(voxCfgBuf.Load(raw_off(voxCfgBase, 32u))), 0.0f);

            bool foundVol = false;
            uint foundBfOff = 0xffffffffu;
            uint3 foundDims = uint3(0u, 0u, 0u);
            float3 foundGridPos = float3(0.0f, 0.0f, 0.0f);
            float foundSdf = 1.0f;

            for (uint vi = 0u; vi < volCount; ++vi)
            {
                uint volIdx = objVoxBuf.Load(raw_off(objVoxBase, objOff + 4u + (vi << 2u)));
                uint volOff = volIdx * 84u;

                uint bfByteOff = voxDescBuf.Load(raw_off(voxDescBase, volOff));
                float4 r0 = asfloat(voxDescBuf.Load4(raw_off(voxDescBase, volOff + 4u)));
                float4 r1 = asfloat(voxDescBuf.Load4(raw_off(voxDescBase, volOff + 20u)));
                float4 r2 = asfloat(voxDescBuf.Load4(raw_off(voxDescBase, volOff + 36u)));
                uint4 dMin = voxDescBuf.Load4(raw_off(voxDescBase, volOff + 52u));
                float3 bMax = asfloat(voxDescBuf.Load3(raw_off(voxDescBase, volOff + 68u)));

                uint dimsPacked = dMin.x;
                float3 bMin = asfloat(dMin.yzw);
                uint3 dims = uint3(dimsPacked & 1023u, (dimsPacked >> 10u) & 1023u, (dimsPacked >> 20u) & 1023u);
                float3 fDims = float3(dims);
                float3 voxelSize = (bMax - bMin) * rcp(fDims);

                float3 d = relPos - float3(r0.w, r1.w, r2.w);
                float3 local = d.x * r0.xyz + d.y * r1.xyz + d.z * r2.xyz;
                float3 gridPos = (local - bMin) * rcp(voxelSize);

                float sdf;
                if (all(gridPos >= 0.0f) && all(gridPos < fDims))
                {
                    float3 edgeDist = min(fDims - gridPos, gridPos) * voxelSize;
                    sdf = -min(edgeDist.x, min(edgeDist.y, edgeDist.z));
                }
                else
                {
                    float3 delta = (gridPos - clamp(gridPos, 0.0f, fDims)) * voxelSize;
                    sdf = length(delta);
                }

                if (bfByteOff != 0xffffffffu && sdf <= maxDist)
                {
                    foundVol = true;
                    foundBfOff = bfByteOff;
                    foundDims = dims;
                    foundGridPos = gridPos;
                    foundSdf = sdf;
                    break;
                }
            }

            [branch]
            if (foundVol && foundSdf <= 0.0f)
            {
                float falloffExp = asfloat(voxCfgBuf.Load(raw_off(voxCfgBase, 12u)));
                int3 baseCell = int3(floor(foundGridPos));
                float3 fracOff = 0.5f - foundGridPos;
                const float NEG_TWO_THIRDS = asfloat(0xbf2aaaabu);

                float occSum = 0.0f;
                float wSum = 0.0f;

                [branch]
                if (falloffExp > 0.0f)
                {
                    for (int ox = -1; ox <= 1; ++ox)
                    {
                        int cx = baseCell.x + ox;
                        bool inX = (uint(cx) < foundDims.x);
                        float dx = fracOff.x + float(cx);
                        float dx2 = dx * dx;

                        for (int oy = -1; oy <= 1; ++oy)
                        {
                            int cy = baseCell.y + oy;
                            bool inXY = inX && (uint(cy) < foundDims.y);
                            float dy = fracOff.y + float(cy);
                            float dxy2 = mad(dy, dy, dx2);
                            if (dxy2 >= 2.25f) continue;

                            for (int oz = -1; oz <= 1; ++oz)
                            {
                                int cz = baseCell.z + oz;
                                float dz = fracOff.z + float(cz);
                                float d2 = mad(dz, dz, dxy2);
                                if (d2 >= 2.25f) continue;

                                float t = saturate((sqrt(d2) - 1.5f) * NEG_TWO_THIRDS);
                                float w;
                                [branch]
                                if (falloffExp == 1.0f)
                                {
                                    w = t;
                                }
                                else if (falloffExp == 2.0f)
                                {
                                    w = t * t;
                                }
                                else
                                {
                                    w = exp2(falloffExp * log2(t));
                                }

                                if (inXY && (uint(cz) < foundDims.z))
                                {
                                    uint bitIdx = (uint(cz) * foundDims.y + uint(cy)) * foundDims.x + uint(cx);
                                    uint wordOff = (bitIdx >> 5u) << 2u;
                                    uint bits = matBuf.Load(raw_off(matBase, foundBfOff + wordOff));
                                    if ((bits & (1u << (bitIdx & 31u))) != 0u)
                                    {
                                        occSum += w;
                                    }
                                }
                                wSum += w;
                            }
                        }
                    }
                }
                else
                {
                    for (int ox = -1; ox <= 1; ++ox)
                    {
                        int cx = baseCell.x + ox;
                        bool inX = (uint(cx) < foundDims.x);
                        float dx = fracOff.x + float(cx);
                        float dx2 = dx * dx;

                        for (int oy = -1; oy <= 1; ++oy)
                        {
                            int cy = baseCell.y + oy;
                            bool inXY = inX && (uint(cy) < foundDims.y);
                            float dy = fracOff.y + float(cy);
                            float dxy2 = mad(dy, dy, dx2);

                            for (int oz = -1; oz <= 1; ++oz)
                            {
                                int cz = baseCell.z + oz;
                                float w = 1.0f;
                                if (falloffExp != 0.0f)
                                {
                                    float dz = fracOff.z + float(cz);
                                    float t = saturate((sqrt(mad(dz, dz, dxy2)) - 1.5f) * NEG_TWO_THIRDS);
                                    w = exp2(falloffExp * log2(t));
                                }

                                if (inXY && (uint(cz) < foundDims.z))
                                {
                                    uint bitIdx = (uint(cz) * foundDims.y + uint(cy)) * foundDims.x + uint(cx);
                                    uint wordOff = (bitIdx >> 5u) << 2u;
                                    uint bits = matBuf.Load(raw_off(matBase, foundBfOff + wordOff));
                                    if ((bits & (1u << (bitIdx & 31u))) != 0u)
                                    {
                                        occSum += w;
                                    }
                                }
                                wSum += w;
                            }
                        }
                    }
                }

                voxOcc = mad(-occSum, rcp(wSum), 1.0f);
            }
        }
    }

    // Sample normal & spec/rough/tint maps (implicit derivatives valid for whole 2x2 quad).
    Texture2D<float4> normTex = ResourceDescriptorHeap[normSlot];
    Texture2D<float4> specTex = ResourceDescriptorHeap[specSlot];
    SamplerState sampNorm = SamplerDescriptorHeap[75];
    SamplerState sampSpec = SamplerDescriptorHeap[67];

    float2 normRG = normTex.Sample(sampNorm, uv).xy;
    float4 specSample = specTex.Sample(sampSpec, uv);

    // Material constants from cbC.
    float2 c20 = asfloat(cbC.Load2(min(cbCBase + 32u, RAW_MAX_OFFSET)));  // 0x20: tintStrength, lumaScale
    float3 c84 = asfloat(cbC.Load3(min(cbCBase + 132u, RAW_MAX_OFFSET))); // 0x84: normalScale, grazingRoughScale, alphaScale

    // Tangent-space normal -> world-space normal.
    float2 nTS_xy = mad(normRG, 2.0f, -1.0f);
    float nTS_z = sqrt(max(asfloat(0x38d1b717u), mad(-nTS_xy.x, nTS_xy.x, mad(-nTS_xy.y, nTS_xy.y, 1.0f))));
    if (c84.x != 1.0f)
    {
        nTS_xy *= c84.x;
    }

    float3 vtxN = inp.tc1 * faceSign;
    float3 N_ws = safe_normalize(inp.tc2 * nTS_xy.x + inp.tc3 * nTS_xy.y + vtxN * nTS_z);

    // Specular anti-aliasing from coarse normal derivatives + grazing roughness boost.
    float3 dNdx = ddx_coarse(N_ws);
    float3 dNdy = ddy_coarse(N_ws);
    float normVar = dot(dNdy, dNdy) + dot(dNdx, dNdx);

    uint frmBase;
    ByteAddressBuffer frmBuf = open_raw(tabA, 1760u, frmBase); // 0x6e0
    float roughMipBias = asfloat(frmBuf.Load(raw_off(frmBase, 1568u))); // 0x620

    const float INV_TWO_PI = asfloat(0x3e22f983u);
    float specAA = sqrt(min(asfloat(0x3e3851ecu), (INV_TWO_PI * normVar) * (roughMipBias + 1.0f)));

    float3 viewDir = safe_normalize(inp.tc4);
    float fres1 = saturate(1.0f + dot(N_ws, viewDir));
    float fres2 = fres1 * fres1;
    float fres4 = fres2 * fres2;
    float fres10 = (fres4 * fres4) * fres2;
    float baseRough = mad(fres10, mad(c84.y + 1.0f, specSample.g, -specSample.g), specSample.g);
    float roughness = saturate(baseRough + specAA);

    // Albedo vertex tinting.
    float luma = mad(asfloat(0x3d93a92au), albedo.b, mad(asfloat(0x3e59999au), albedo.r, asfloat(0x3f372474u) * albedo.g));
    float tintLuma = c20.y * luma;
    float tintMask = c20.x * (specSample.a * inp.color1.w);
    float3 tintedAlbedo = mad(mad(tintLuma, inp.color1.rgb, -albedo.rgb), tintMask, albedo.rgb);

    // Motion vectors & distance fade.
    uint jitterBase;
    ByteAddressBuffer jitterBuf = open_raw(tabB, FOLIAGE_JITTER_TABLE_B_OFF, jitterBase);
    float2 jitterDelta = asfloat(jitterBuf.Load2(raw_off(jitterBase, 68u))); // 0x44, 0x48

    float invPrevW = rcp(inp.tc6.w);
    float2 mv = mad(jitterDelta, 0.5f, mad(inp.tc6.xy, invPrevW, -inp.svPos.xy));

    int uvInt = int(10.0f * uv.y);
    float opacity = voxOcc * inp.color3;

    [branch]
    if ((objFlags & 2u) == 0u)
    {
        uint fadeEnable = cbC.Load(min(cbCBase + 152u, RAW_MAX_OFFSET)); // 0x98
        [branch]
        if (fadeEnable != 0u)
        {
            float2 fadeRange = asfloat(frmBuf.Load2(raw_off(frmBase, 1512u))); // 0x5e8, 0x5ec
            float fadeT = saturate(fadeRange.y * (inp.svPos.w - fadeRange.x));
            float fadeT3 = (fadeT * fadeT) * fadeT;
            opacity *= fadeT;
            mv *= fadeT3;
            uvInt = int(fadeT3 * float(uvInt));
        }
    }

    // Interleaved Gradient Noise dither test (Kill #2).
    uint frameIdx = frmBuf.Load(raw_off(frmBase, 1520u)); // 0x5f0
    uint seed = (((uint(uvInt) << 4u) | 9u) + frameIdx) & 63u;
    float2 ignPos = mad(asfloat(0x40b2d2d8u), float(seed), inp.svPos.xy);
    float ign = rdn_frac(mad(asfloat(0x3d897143u), ignPos.x, asfloat(0x3bbf4590u) * ignPos.y));
    ign = rdn_frac(asfloat(0x4253ee82u) * ign);

    uint ditherCfgBase;
    ByteAddressBuffer ditherCfgBuf = open_raw(tabA, 1600u, ditherCfgBase); // 0x640
    float ditherFadeW = asfloat(ditherCfgBuf.Load(raw_off(ditherCfgBase, 608u))); // 0x260
    float alphaMul    = asfloat(ditherCfgBuf.Load(raw_off(ditherCfgBase, 620u))); // 0x26c

    uint ditherInvBase;
    ByteAddressBuffer ditherInvBuf = open_raw(tabB, 32u, ditherInvBase); // 0x20
    uint ditherInv = ditherInvBuf.Load(raw_off(ditherInvBase, 32u));

    float invOp = 1.0f - opacity;
    float fadeFactor = (ditherInv != 0u) ? (ditherFadeW * invOp) : mad(-ditherFadeW, invOp, 1.0f);
    float alphaVal = saturate((c84.z * albedo.a) * alphaMul);
    if (ign > alphaVal * fadeFactor)
    {
        discard;
    }

    // Octahedral normal encoding.
    float invL1 = rcp(abs(N_ws.y) + abs(N_ws.x) + abs(N_ws.z));
    float nx = N_ws.x * invL1;
    float ny = N_ws.y * invL1;
    float negNz = saturate(N_ws.z * (-invL1));
    float encX = mad(mad(N_ws.x, invL1, (nx >= 0.0f) ? negNz : -negNz), 0.5f, 0.5f);
    float encY = mad(mad(N_ws.y, invL1, (ny >= 0.0f) ? negNz : -negNz), 0.5f, 0.5f);

    float invSpecR = 1.0f - specSample.r;

    PSOutput outp;
    outp.rt0 = float4(tintedAlbedo, 1.0f - roughness);
    outp.rt1 = float4(encX, encY, invSpecR, invSpecR);
    outp.rt2 = mv;
    return outp;
}
