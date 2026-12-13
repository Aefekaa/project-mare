// 456f02b52910aabc, pixel: PS_CompositeIndirectDrawBlend (DoF bicubic B-spline composite).
// Drawn with vertex program e732a8b4bea4c0dd (VS_TileGridDefaultPass, 8x8 pixel tile grid)
// into R16G16B16A16_FLOAT with SRC_ALPHA / INV_SRC_ALPHA RGB blend (write mask 0x7), no depth.
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (12 dwords): ud[2].x = slot 0 table (A), ud[2].y = slot 1 table (B)
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
// - s0 (linear clamp), s1 (point clamp), s2 (trilinear clamp), space0
// - ISG1: SV_Position0 (reg 0, xyzw, noperspective), TEXCOORD0 (reg 1, xy, linear)
// - OSG1: SV_Target0 (reg 0, xyzw)
//
// Optimizations vs translated DXIL (757 IR insts -> clean native HLSL 6.6):
// - Early discard whenever |cocBias| <= 0.5 (mathematically guarantees alpha == 0 for all physCoc),
//   skipping dofBuf, cb1, depthTex, all CoC math, all 4 bokeh taps, and ROP RMW blending.
// - Near-field fast path (cocBias < -0.5): since |physCoc| >= 0 > cocBias, min(cocBias, |physCoc|) == cocBias
//   unconditionally, skipping depthTex and all physCoc computation (and dofBuf when jitterScale == 0).
// - Discards alpha == 0 pixels instead of returning (0,0,0,0), avoiding 16 B/px RGBA16F ROP RMW.
// - Checks uniform jitterScale == 0 before computing maxCoc / loading jitterUVScale / blue-noise.
// - Vectorizes dofParams (Load3) and cb1 pairs (Load4 at +168 and +220), and cancels 1/6 in B-spline offsets.

cbuffer UserData : register(b0, space0)
{
    // Row 2 .z (dword 10): the dword the host sets to 0 on NVIDIA (USER_ZERO, LarpCity
    // #2811), where the NVIDIA translation of this program has it. Every other row is read at itself
    // plus that zero, as the translation does: the driver returns stale root constants for some reads
    // at a row the code names (black objects, flicker, tree models swapping: #109, #31, #63).
    uint4 ud[3];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

SamplerState s0 : register(s0, space0); // linear clamp
SamplerState s1 : register(s1, space0); // point clamp
SamplerState s2 : register(s2, space0); // trilinear clamp

static const uint HEAP_VIEW_SLOT = 606783u;
static const uint NULL_VIEW_SLOT = 999999u;
static const uint SHIFT_MAX_SLOT = 2097151u;
static const uint RAW_MAX_OFFSET = 2147483584u;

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
    noperspective float4 pos : SV_Position;
    linear float2 uv : TEXCOORD0;
};

float4 main(PSInput input) : SV_Target0
{
    const uint udZero = ud[2].z;
    const uint tabA = ud[2u + udZero].x;
    const uint tabB = ud[2u + udZero].y;
    const float2 uv = input.uv;

    // Sample pre-pass CoC texture (table B + 0x60, s0 linear clamp).
    Texture2D<float4> cocTex = ResourceDescriptorHeap[min(table_word(tabB, 96u), NULL_VIEW_SLOT)];
    float cocBias = cocTex.SampleLevel(s0, uv, 0.0f).x - 1.0f;

    // Win 1A: Whenever |cocBias| <= 0.5, |min(cocBias, |physCoc|)| <= 0.5 is guaranteed for all
    // possible physCoc, so alpha == 0 unconditionally. Discard immediately before any CBV/buffer/depth
    // loads, CoC math, bokeh taps, or RGBA16F ROP read-modify-write.
    [branch]
    if (abs(cocBias) <= 0.5f)
    {
        discard;
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // Open DoF constant buffer (table B + 0xc0).
    uint cb1Base;
    ByteAddressBuffer cb1 = open_cbv(tabB, 192u, cb1Base);

    float alpha;
    float3 dofParams = float3(0.0f, 0.0f, 0.0f);
    bool haveDofParams = false;
    // Win 1B: Whenever cocBias < -0.5, since |physCoc| >= 0 > cocBias, min(cocBias, |physCoc|) == cocBias
    // unconditionally. Compute alpha directly and skip dofBuf, depthTex, and all physCoc math.
    [branch]
    if (cocBias < -0.5f)
    {
        alpha = saturate(mad(-2.0f, cocBias, -1.0f));
    }
    else
    {
        // Far-field (cocBias > 0.5): load camera/lens params from table B + 0x00 (+4, +8, +12).
        uint dofBase;
        ByteAddressBuffer dofBuf = open_raw(tabB, 0u, dofBase);
        dofParams = asfloat(dofBuf.Load3(raw_off(dofBase, 4u)));
        haveDofParams = true;
        const float focalLen  = dofParams.x;
        const float aperInv   = dofParams.y;
        const float focusDist = dofParams.z;

        // If focalLen >= focusDist, physCoc == 0 -> min(cocBias, 0) == 0 -> alpha == 0 -> discard.
        [branch]
        if (focalLen >= focusDist)
        {
            discard;
            return float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        Texture2D<float4> depthTex = ResourceDescriptorHeap[min(table_word(tabB, 160u), NULL_VIEW_SLOT)];
        float rawDepth = depthTex.SampleLevel(s1, uv, 0.0f).x;

        float2 depthProj = asfloat(cb1.Load2(min(cb1Base + 8u, RAW_MAX_OFFSET)));
        float linDepth = depthProj.x * rcp(depthProj.y + (1.0f - rawDepth));

        // Load cb_dc (0xdc) and dofMode (0xe8) in a single Load4 at +220.
        uint4 cb_dc_mode = cb1.Load4(min(cb1Base + 220u, RAW_MAX_OFFSET));
        uint dofMode = cb_dc_mode.w;
        float2 artisticScale = asfloat(cb1.Load2(min(cb1Base + 144u, RAW_MAX_OFFSET))); // 0x90 (.xy)

        float coc = 0.0f;
        [branch]
        if (dofMode != 0u)
        {
            float4 ranges = asfloat(cb1.Load4(min(cb1Base + 80u, RAW_MAX_OFFSET))); // 0x50
            if (linDepth < ranges.y)
            {
                float t = saturate((linDepth - ranges.x) * rcp(ranges.y - ranges.x));
                float s = mad(t * t, mad(-2.0f, t, 3.0f), -1.0f);
                coc = artisticScale.x * s;
            }
            else if (linDepth > ranges.z)
            {
                float t = saturate((linDepth - ranges.z) * rcp(ranges.w - ranges.z));
                coc = (artisticScale.y * (t * t)) * mad(-2.0f, t, 3.0f);
            }
        }
        else
        {
            // Load sensorScale (0xa8) and cb_b4 (0xb4) in a single Load4 at +168.
            float4 cb_lens = asfloat(cb1.Load4(min(cb1Base + 168u, RAW_MAX_OFFSET)));
            const float sensorScale = cb_lens.x;
            const float cb_b4       = cb_lens.w;
            const float cb_dc       = asfloat(cb_dc_mode.x);
            const float invLensDiff = rcp(focusDist - focalLen);

            const float aperScale = aperInv * sensorScale;
            const float lensScale = focalLen * invLensDiff;
            const float lensGain  = aperScale * lensScale;

            if (lensGain != 0.0f)
            {
                float d_mm = 1000.0f * linDepth;
                float ratio = mad(1000.0f, linDepth, -focusDist) * rcp(d_mm);
                float cocNorm = clamp(lensGain * ratio, -1.0f, 1.0f);
                coc = cb_b4 * (0.5f * (cb_dc * cocNorm));
            }

            [branch]
            if (!(artisticScale.x <= 0.0f && artisticScale.y <= 0.0f))
            {
                float4 ranges = asfloat(cb1.Load4(min(cb1Base + 80u, RAW_MAX_OFFSET))); // 0x50
                if (linDepth < ranges.y)
                {
                    float t = saturate((linDepth - ranges.x) * rcp(ranges.y - ranges.x));
                    float nearCoc = artisticScale.x * mad(t * t, mad(-2.0f, t, 3.0f), -1.0f);
                    coc = min(coc, nearCoc);
                }
                else if (linDepth > ranges.z)
                {
                    float t = saturate((linDepth - ranges.z) * rcp(ranges.w - ranges.z));
                    float farCoc = (artisticScale.y * (t * t)) * mad(-2.0f, t, 3.0f);
                    coc = max(coc, farCoc);
                }
            }
        }

        float physCoc = clamp(coc, -23.0f, 23.0f);
        float minCoc = min(cocBias, abs(physCoc));
        alpha = saturate(mad(2.0f, minCoc, -1.0f));

        // Win 1C: Discard when alpha == 0 instead of returning float4(0,0,0,0) to avoid ROP RMW.
        [branch]
        if (!(alpha > 0.0f))
        {
            discard;
            return float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    // Open CBV2 (table B + 0xe0): bokeh dimensions (and jitter params when active).
    uint cb2Base;
    ByteAddressBuffer cb2 = open_cbv(tabB, 224u, cb2Base);
    float4 bokehSizeInfo = asfloat(cb2.Load4(min(cb2Base, RAW_MAX_OFFSET))); // .xy = invSize, .zw = size

    // Win 1D: Check uniform jitterScale == 0 before computing maxCoc or touching dofBuf/blue-noise.
    float jitterScale = asfloat(cb1.Load(min(cb1Base + 252u, RAW_MAX_OFFSET))); // 0xfc
    float2 sampleUV = uv;
    [branch]
    if (jitterScale != 0.0f)
    {
        if (!haveDofParams)
        {
            uint dofBase;
            ByteAddressBuffer dofBuf = open_raw(tabB, 0u, dofBase);
            dofParams = asfloat(dofBuf.Load3(raw_off(dofBase, 4u)));
        }
        const float focalLen  = dofParams.x;
        const float aperInv   = dofParams.y;
        const float focusDist = dofParams.z;

        float maxCoc = 0.0f;
        [branch]
        if (focalLen < focusDist)
        {
            uint4 cb_dc_mode = cb1.Load4(min(cb1Base + 220u, RAW_MAX_OFFSET));
            float rawMax;
            if (cb_dc_mode.w != 0u)
            {
                rawMax = asfloat(cb1.Load(min(cb1Base + 148u, RAW_MAX_OFFSET)));
            }
            else
            {
                float4 cb_lens = asfloat(cb1.Load4(min(cb1Base + 168u, RAW_MAX_OFFSET)));
                float infCocNorm = clamp(cb_lens.x * ((focalLen * aperInv) * rcp(focusDist - focalLen)), -1.0f, 1.0f);
                rawMax = cb_lens.w * (0.5f * (asfloat(cb_dc_mode.x) * infCocNorm));
            }
            maxCoc = clamp(rawMax, -23.0f, 23.0f);
        }

        const float ONE_FIFTEENTH = asfloat(0x3d888889u);
        float jitterWeight = saturate((abs(maxCoc) - 8.0f) * ONE_FIFTEENTH);
        float jitterAmp    = jitterScale * jitterWeight;
        [branch]
        if (jitterAmp != 0.0f)
        {
            float2 jitterUVScale = asfloat(cb2.Load2(min(cb2Base + 24u, RAW_MAX_OFFSET))); // 0x18
            uint2 screenDim      = cb2.Load2(min(cb2Base + 40u, RAW_MAX_OFFSET));          // 0x28

            uint frmBase;
            ByteAddressBuffer frmBuf = open_raw(tabA, 192u, frmBase);
            uint frameIdx = frmBuf.Load(raw_off(frmBase, 1520u)); // 0x5f0

            int ix = int(float(screenDim.x) * uv.x);
            int iy = int(float(screenDim.y) * uv.y);
            uint bnIdx = ((uint(iy) << 7u) & 0x3f80u) | (uint(ix) & 0x7fu) | ((frameIdx << 14u) & 0x1c000u);

            Buffer<float4> blueNoise = ResourceDescriptorHeap[min(table_word(tabA, 256u), NULL_VIEW_SLOT)];
            uint bnRaw = asuint(blueNoise.Load(bnIdx).x);

            float2 jitter = mad(3.90625e-3f, float2(float(bnRaw & 255u), float((bnRaw >> 8u) & 255u)) + 0.5f, -0.5f);
            sampleUV = mad(jitterUVScale * jitterAmp, jitter, uv);
        }
    }

    // 4-tap bilinear B-spline bicubic reconstruction of half-res bokeh texture (table B + 0x40).
    const float2 invBokehSize = bokehSizeInfo.xy;
    const float2 bokehSize    = bokehSizeInfo.zw;

    float2 tc  = floor(mad(sampleUV, bokehSize, -0.5f));
    float2 f   = mad(bokehSize, sampleUV, -0.5f - tc);
    float2 omf = 1.0f - f;

    float2 f2   = f * f;
    float2 f3   = f2 * f;
    float2 omf2 = omf * omf;
    float2 omf3 = omf2 * omf;

    const float ONE_SIXTH = asfloat(0x3e2aaaabu);
    float2 p1   = mad(f2, mad(3.0f, f, -6.0f), 4.0f);
    float2 sum0 = omf3 + p1;
    float2 sum1 = 6.0f - sum0;
    float2 s0   = ONE_SIXTH * sum0;
    float2 s1   = 1.0f - s0;

    float2 uv0 = invBokehSize * mad(p1, rcp(sum0), tc - 0.5f);
    float2 uv1 = invBokehSize * mad(f3, rcp(sum1), tc + 1.5f);

    Texture2D<float4> bokehTex = ResourceDescriptorHeap[min(table_word(tabB, 64u), NULL_VIEW_SLOT)];
    float3 c00 = bokehTex.SampleLevel(s2, float2(uv0.x, uv0.y), 0.0f).rgb;
    float3 c01 = bokehTex.SampleLevel(s2, float2(uv0.x, uv1.y), 0.0f).rgb;
    float3 c10 = bokehTex.SampleLevel(s2, float2(uv1.x, uv0.y), 0.0f).rgb;
    float3 c11 = bokehTex.SampleLevel(s2, float2(uv1.x, uv1.y), 0.0f).rgb;

    float3 row0 = mad(c10, s1.x, c00 * s0.x);
    float3 row1 = mad(c11, s1.x, c01 * s0.x);
    float3 rgb  = mad(row1, s1.y, row0 * s0.y);

    return float4(rgb, alpha);
}
