// 43fc2af1f70920f1, pixel: PS_DeferredTexturedStdNC (terrain / world deferred G-buffer pass).
// Paired with mesh shader a6a6702e5c2a8ba9 (MS_VS_TransformTerrainNormalTint).
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (16 dwords): ud[2].x = tabA, ud[2].y = tabB, ud[2].z = tabC, ud[3].z = matOff
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
// - SamplerDescriptorHeap[67] and SamplerDescriptorHeap[82]
// - ISG1: SV_ClipDistance0 (reg 0), SV_Position (reg 1), TEXCOORD0 (reg 2, uint4 nointerp),
//         TEXCOORD1 (reg 3, float4), TEXCOORD2 (reg 4, float4), TEXCOORD4 (reg 5.xy),
//         TEXCOORD5 (reg 5.zw), TEXCOORD6 (reg 6.xyz), TEXCOORD7 (reg 6.w), SV_IsFrontFace (reg 7)
// - OSG1: SV_Target0 (float4), SV_Target1 (float4, xyz used), SV_Target2 (float2)
//
// Optimizations vs translated DXIL (1,018 IR lines -> ~220 clean IR lines):
// - Removes 24 redundant f32 -> f16 -> bitpack -> f16 -> f32 round-trips on TBN / blend inputs.
// - Removes 22 wave-ballot/FirstbitLo/WaveReadLaneAt ops on uniform half-screen dimensions.
// - Replaces two 13-op WQM quad-ballot discard emulations + 3 duplicate discards with native SM6.6 discard.
// - Replaces 9 QuadReadLaneAt + 35 predicated selects with native ddx_coarse / ddy_coarse Toksvig AA.
// - Vectorizes 3 scalar material texture-slot loads into a single Load3 and eliminates duplicate cbC+176 load.
// - Drops unused SV_Barycentrics system value.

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

static const uint VIEW_TITLE_LIMIT = 606782u;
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

struct PSInput
{
    linear float          clipDist    : SV_ClipDistance0;
    noperspective float4  pos         : SV_Position;
    nointerpolation uint4 tc0         : TEXCOORD0;
    linear float4         tc1         : TEXCOORD1;
    linear float4         tc2         : TEXCOORD2;
    linear float2         tc4         : TEXCOORD4;
    linear float2         tc5         : TEXCOORD5;
    linear float3         tc6         : TEXCOORD6;
    linear float          tc7         : TEXCOORD7;
    bool                  isFrontFace : SV_IsFrontFace;
};

struct PSOutput
{
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float2 rt2 : SV_Target2;
};

PSOutput main(PSInput input)
{
    const uint udZero = ud[4].y;
    const uint tabA   = ud[2u + udZero].x;
    const uint tabB   = ud[2u + udZero].y;
    const uint tabC   = ud[2u + udZero].z;
    const uint matOff = ud[3u + udZero].z;

    // 1. Temporal Interleaved Gradient Noise + LOD dither discard #1.
    uint frameBase;
    ByteAddressBuffer frameBuf = open_raw(tabA, 1760u, frameBase);
    uint frameIdx = frameBuf.Load(raw_off(frameBase, 1520u));
    float ignPhase = (float)((frameIdx + 9u) & 63u);

    float2 ignCoord = input.pos.xy + ignPhase * 5.58823776f;
    float ign = frac(52.9829178f * frac(0.0671105608f * ignCoord.x + 0.00583714992f * ignCoord.y));

    float lodFade = f16tof32(input.tc0.y >> 16u);
    if (ign > lodFade * lodFade)
    {
        discard;
    }

    // 2. Material CBV (tabC + 0) + depth fade dither #2.
    uint cbCBase;
    ByteAddressBuffer cbC = open_cbv(tabC, 0u, cbCBase);
    uint depthFadeEnabled = cbC.Load(min(cbCBase + 200u, RAW_MAX_OFFSET));

    // Sample LOD before potential depth-fade discard so derivatives remain valid across quads.
    uint matBase;
    ByteAddressBuffer matBuf = open_raw(tabA, 2752u, matBase);
    uint3 texSlots = matBuf.Load3(raw_off(matBase, matOff));

    Texture2D<float4> albedoTex = ResourceDescriptorHeap[min(texSlots.x & 0x07ffffffu, VIEW_TITLE_LIMIT)];
    SamplerState samp82 = SamplerDescriptorHeap[82];
    float lod = albedoTex.CalculateLevelOfDetail(samp82, input.tc5);
    bool lodLeZero = (lod <= 0.0f);

    if (depthFadeEnabled != 0u)
    {
        float2 df = asfloat(frameBuf.Load2(raw_off(frameBase, 1512u)));
        float fade2 = saturate((input.pos.w - df.x) * df.y);
        if (ign > fade2)
        {
            discard;
        }
    }

    // 3. Sample albedo, normal map, and spec/roughness/metalness textures.
    Texture2D<float4> specTex = ResourceDescriptorHeap[min(texSlots.y & 0x07ffffffu, VIEW_TITLE_LIMIT)];
    Texture2D<float4> normTex = ResourceDescriptorHeap[min(texSlots.z & 0x07ffffffu, VIEW_TITLE_LIMIT)];
    SamplerState samp67 = SamplerDescriptorHeap[67];

    float4 albedo     = albedoTex.Sample(samp82, input.tc5);
    float2 normSample = normTex.Sample(samp67, input.tc5).xy;
    float3 specSample = specTex.Sample(samp67, input.tc5).xyz;

    // 4. Load remaining uniform parameters (instance, material CBV, screen size, camera offset).
    float  normalScale       = asfloat(cbC.Load(min(cbCBase + 44u, RAW_MAX_OFFSET)));
    float4 cbC176            = asfloat(cbC.Load4(min(cbCBase + 176u, RAW_MAX_OFFSET)));
    float  grazingRoughBoost = asfloat(cbC.Load(min(cbCBase + 256u, RAW_MAX_OFFSET)));

    uint alphaBase;
    ByteAddressBuffer alphaBuf = open_raw(tabA, 1600u, alphaBase);
    float globalAlpha = asfloat(alphaBuf.Load(raw_off(alphaBase, 628u)));

    // 5. Alpha test / alpha-to-coverage dither #3 (evaluated early before normal/lighting work).
    float alpha = saturate(cbC176.z * albedo.a * globalAlpha);
    if (lodLeZero)
    {
        if (ign > alpha * 2.0f)
        {
            discard;
        }
    }
    else
    {
        float alphaRef = asfloat(alphaBuf.Load(raw_off(alphaBase, 12u)));
        if (alpha < alphaRef)
        {
            discard;
        }
    }

    // 6. Decode octahedral vertex normal from tc0.z.
    float2 vtxOct = float2(f16tof32(input.tc0.z), f16tof32(input.tc0.z >> 16u)) * 2.0f - 1.0f;
    float  vtxNz  = 1.0f - abs(vtxOct.x) - abs(vtxOct.y);
    float  vtxT   = saturate(-vtxNz);
    vtxOct.x += (vtxOct.x >= 0.0f) ? -vtxT : vtxT;
    vtxOct.y += (vtxOct.y >= 0.0f) ? -vtxT : vtxT;
    float3 vtxN = normalize(float3(vtxOct.x, vtxOct.y, vtxNz));

    // 7. Reconstruct tangent-space normal and blend toward vertex normal.
    float3 N = input.tc1.xyz;
    float3 T = input.tc2.xyz;
    float  bSign = f16tof32(input.tc0.w >> 16u);
    float3 B = bSign * cross(T, N);
    float3 Nfaced = input.isFrontFace ? N : -N;

    float2 nxy = normSample * 2.0f - 1.0f;
    float  nzMap = sqrt(max(1e-4f, 1.0f - nxy.y * nxy.y - nxy.x * nxy.x));
    float3 mappedN = (normalScale * nxy.x) * T + (normalScale * nxy.y) * B + nzMap * Nfaced;

    uint instBase;
    ByteAddressBuffer instBuf = open_raw(tabA, 2528u, instBase);
    float instNormalBlend = asfloat(instBuf.Load(raw_off(instBase, 24u)));
    uint  instFlags       = instBuf.Load(raw_off(instBase, 0u));

    float nBlend = (instNormalBlend >= 0.0f) ? instNormalBlend : cbC176.x;
    float blendFactor = saturate(input.tc1.w + nBlend);
    float3 worldN = normalize(lerp(mappedN, vtxN, blendFactor));

    // 8. Grazing-angle roughness boost + Toksvig normal-variance specular AA.
    uint cbB288Base;
    ByteAddressBuffer cbB288 = open_cbv(tabB, 288u, cbB288Base);
    float3 camOffset = asfloat(cbB288.Load3(min(cbB288Base + 192u, RAW_MAX_OFFSET)));
    float3 viewDir = normalize(input.tc6 + camOffset);

    float rough0 = saturate(input.tc2.w + specSample.y);
    float fres   = saturate(1.0f + dot(worldN, viewDir));
    float fres2  = fres * fres;
    float fres4  = fres2 * fres2;
    float fres10 = (fres4 * fres4) * fres2;
    float rough1 = mad(fres10, rough0 * grazingRoughBoost, rough0);

    float3 dnx = ddx_coarse(worldN);
    float3 dny = ddy_coarse(worldN);
    float  varN = dot(dnx, dnx) + dot(dny, dny);
    float  aaScale = asfloat(frameBuf.Load(raw_off(frameBase, 1568u))) + 1.0f;
    float  roughAA = sqrt(min(0.18f, (varN * 0.15915494f) * aaScale));
    float  smoothness = saturate(1.0f - (rough1 + roughAA));

    // 9. Albedo tinting.
    float3 tint = float3(
        f16tof32(input.tc0.x),
        f16tof32(input.tc0.x >> 16u),
        f16tof32(input.tc0.y)
    );
    bool instBit0 = (instFlags & 1u) != 0u;
    uint cbC176wBits = asuint(cbC176.w);
    float3 outAlbedo;
    if (instBit0 && cbC176wBits != 0u)
    {
        float luma = dot(albedo.rgb, float3(0.2125f, 0.7154f, 0.0721f));
        float s = saturate(16.0f * cbC176.w * luma);
        outAlbedo = lerp(albedo.rgb, tint * s, specSample.z);
    }
    else
    {
        outAlbedo = albedo.rgb * lerp(1.0f, tint, cbC176.w);
    }

    // 10. Octahedral encode of worldN -> SV_Target1.xy, (1 - specSample.x) -> SV_Target1.z.
    float  invL1 = rcp(abs(worldN.x) + abs(worldN.y) + abs(worldN.z));
    float2 oct   = worldN.xy * invL1;
    float  negZ  = saturate(-worldN.z * invL1);
    oct.x += (oct.x >= 0.0f) ? negZ : -negZ;
    oct.y += (oct.y >= 0.0f) ? negZ : -negZ;

    // 11. Motion vector -> SV_Target2.
    uint dimBase;
    ByteAddressBuffer dimBuf = open_raw(tabB, 128u, dimBase);
    float2 halfScreen = asfloat(dimBuf.Load2(raw_off(dimBase, 68u))) * 0.5f;
    float2 motionVec  = (input.tc4 * rcp(input.tc7) - input.pos.xy) + halfScreen;

    PSOutput output;
    output.rt0 = float4(outAlbedo, smoothness);
    output.rt1 = float4(oct * 0.5f + 0.5f, 1.0f - specSample.x, 0.0f);
    output.rt2 = motionVec;
    return output;
}
