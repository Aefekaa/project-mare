// 43e24028d4a1faef, pixel: PS_DeferredTextured (main multi-target PBR deferred G-buffer shader).
// Runs ~95 draws/frame across buildings, props, roads, vehicles, and world geometry (0.452 ms/frame).
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (16 dwords): ud[2].x = tabA, ud[2].y = tabB, ud[2].z = tabC, ud[3].z = matOff
// - s0, space0: SamplerComparisonState (rain PCF shadow)
// - s1, space0: SamplerState (rain height map)
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
// - SamplerDescriptorHeap[66, 67, 75, 82]
// - ISG1: SV_Position (reg 0), COLOR1 (reg 1), TEXCOORD0 (reg 2.xy), TEXCOORD9 (reg 2.z),
//         TEXCOORD1 (reg 3.xyz), TEXCOORD4 (reg 4.xyzw), TEXCOORD3 (reg 5.xyz), TEXCOORD10 (reg 6.xyzw)
// - OSG1: SV_Target0..3 (float4), SV_Target4 (float2)
//
// Optimizations vs translated DXIL (1,727 IR lines -> ~420 clean IR lines):
// - Eliminates all 4 x 25-instruction software v_cmp_class_f32 blocks (100 ops -> 4 native isinf checks).
// - Eliminates 16 redundant f32 -> f16 -> bitpack -> f16 -> f32 round-trips on TBN inputs.
// - Replaces 15 QuadReadLaneAt calls with native ddx_coarse / ddy_coarse (detail SampleGrad + Toksvig AA).
// - Eliminates constant-zero QuadOp branch and collapses 38 predicated selects into clean arithmetic/branches.
// - Vectorizes 5 scalar material texture-slot loads into Load4 + Load2 and merges duplicate buffer loads.
// - Replaces manual sin/cos range reductions with native sincos() and scalar sRGB branches with vector math.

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

SamplerComparisonState s0 : register(s0, space0);
SamplerState           s1 : register(s1, space0);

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

float safe_rcp_inf(float d)
{
    float r = rcp(d);
    return isinf(r) ? abs(r) : r;
}

struct PSInput
{
    noperspective float4 pos  : SV_Position;
    linear float4        col1 : COLOR1;
    linear float2        tc0  : TEXCOORD0;
    linear float         tc9  : TEXCOORD9;
    linear float3        tc1  : TEXCOORD1;
    linear float4        tc4  : TEXCOORD4;
    linear float3        tc3  : TEXCOORD3;
    linear float4        tc10 : TEXCOORD10;
};

struct PSOutput
{
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float4 rt2 : SV_Target2;
    float4 rt3 : SV_Target3;
    float2 rt4 : SV_Target4;
};

PSOutput main(PSInput input)
{
    const uint udZero = ud[4].y;
    const uint tabA   = ud[2u + udZero].x;
    const uint tabB   = ud[2u + udZero].y;
    const uint tabC   = ud[2u + udZero].z;
    const uint matOff = ud[3u + udZero].z;

    // 1. Vectorized load of all 5 material texture slots (matOff + 0, +4, +12, +16, +20).
    uint matBase;
    ByteAddressBuffer matBuf = open_raw(tabA, 2752u, matBase);
    uint4 m0 = matBuf.Load4(raw_off(matBase, matOff));
    uint2 m1 = matBuf.Load2(raw_off(matBase, matOff + 16u));

    // 2. Issue primary material texture fetches early to hide texture latency.
    Texture2D<float4> albedoTex = ResourceDescriptorHeap[min(m0.x & 0x07ffffffu, VIEW_TITLE_LIMIT)];
    Texture2D<float4> maskTex   = ResourceDescriptorHeap[min(m0.y & 0x07ffffffu, VIEW_TITLE_LIMIT)];
    Texture2D<float4> specTex   = ResourceDescriptorHeap[min(m1.x & 0x07ffffffu, VIEW_TITLE_LIMIT)];
    Texture2D<float4> normTex   = ResourceDescriptorHeap[min(m1.y & 0x07ffffffu, VIEW_TITLE_LIMIT)];

    SamplerState samp66 = SamplerDescriptorHeap[66];
    SamplerState samp67 = SamplerDescriptorHeap[67];
    SamplerState samp75 = SamplerDescriptorHeap[75];
    SamplerState samp82 = SamplerDescriptorHeap[82];

    float3 albedo = albedoTex.Sample(samp82, input.tc0).rgb;
    float4 maskS  = maskTex.Sample(samp67, input.tc0);
    float2 specS  = specTex.Sample(samp67, input.tc0).xy;
    float2 normS  = normTex.Sample(samp75, input.tc0).xy;

    // 3. Camera/screen parameters (tabB + 96) and camera world pos (tabB + 160).
    uint camBase;
    ByteAddressBuffer camBuf = open_raw(tabB, 96u, camBase);
    float4 c16 = asfloat(camBuf.Load4(raw_off(camBase, 16u)));
    float4 c32 = asfloat(camBuf.Load4(raw_off(camBase, 32u))); // .xy = +32, .zw = +40..44
    float  c48 = asfloat(camBuf.Load(raw_off(camBase, 48u)));  // +48
    float4 c68 = asfloat(camBuf.Load4(raw_off(camBase, 68u))); // width, height, invW, invH

    float ndcX = mad(input.pos.x * 2.0f, c68.z, -1.0f);
    float ndcY = mad(-input.pos.y * 2.0f, c68.w, 1.0f);
    float3 viewRay = float3(
        mad(c16.x, ndcX, mad(c16.y, ndcY, c16.z)),
        mad(c16.w, ndcX, mad(c32.x, ndcY, c32.y)),
        mad(c32.z, ndcX, mad(c32.w, ndcY, c48))
    ) * input.pos.w;

    uint cbB160Base;
    ByteAddressBuffer cbB160 = open_cbv(tabB, 160u, cbB160Base);
    float3 camPos = asfloat(cbB160.Load3(min(cbB160Base + 192u, RAW_MAX_OFFSET)));
    float3 relPos = input.tc3 - camPos;

    // 4. Wetness / rain shadow occlusion (tabA + 1600).
    uint buf1600Base;
    ByteAddressBuffer bufA1600 = open_raw(tabA, 1600u, buf1600Base);
    uint2 r532 = bufA1600.Load2(raw_off(buf1600Base, 532u));
    uint  p504 = bufA1600.Load(raw_off(buf1600Base, 504u));
    float rainOcc;
    if ((r532.x & 1u) != 0u)
    {
        float4 p172 = asfloat(bufA1600.Load4(raw_off(buf1600Base, 172u)));
        float2 p188 = asfloat(bufA1600.Load2(raw_off(buf1600Base, 188u)));
        uint2  p468 = bufA1600.Load2(raw_off(buf1600Base, 468u));

        float2 rainUV = float2(mad(p172.x, relPos.x, p172.w), mad(p172.y, relPos.y, p188.x));
        float  rainZ  = saturate(mad(p172.z, relPos.z, p188.y));

        Texture2D<float4> rainTex = ResourceDescriptorHeap[min(table_word(tabA, 5184u), NULL_VIEW_SLOT)];
        float rainH = rainTex.Sample(s1, rainUV).x;

        float hLo = f16tof32(p468.y);
        float hHi = f16tof32(p468.y >> 16u);
        float eLo = f16tof32(p468.x);
        float eK  = f16tof32(p468.x >> 16u);
        float eHi = f16tof32(p504);

        float t1 = saturate(((rainZ - rainH) - hHi) * safe_rcp_inf(hLo - hHi));
        rainOcc = saturate((exp2(-1.44269502f * t1 * eK) - eHi) * safe_rcp_inf(eLo - eHi));
    }
    else
    {
        float3 p148 = asfloat(bufA1600.Load3(raw_off(buf1600Base, 148u)));
        float3 p160 = asfloat(bufA1600.Load3(raw_off(buf1600Base, 160u)));
        float2 cmpUV = float2(mad(p148.x, relPos.x, p160.x), mad(p148.y, relPos.y, p160.y));
        float  cmpZ  = saturate(mad(p148.z, relPos.z, p160.z));

        Texture2D<float4> cmpTex = ResourceDescriptorHeap[min(table_word(tabA, 5216u), NULL_VIEW_SLOT)];
        rainOcc = cmpTex.SampleCmpLevelZero(s0, cmpUV, cmpZ);
    }

    // 5. Material constant buffer (tabC + 0).
    uint cbCBase;
    ByteAddressBuffer cbC = open_cbv(tabC, 0u, cbCBase);
    float  cbC0w  = asfloat(cbC.Load(min(cbCBase + 12u, RAW_MAX_OFFSET)));
    float4 cbC16  = asfloat(cbC.Load4(min(cbCBase + 16u, RAW_MAX_OFFSET)));
    float3 cbC32  = asfloat(cbC.Load3(min(cbCBase + 32u, RAW_MAX_OFFSET)));
    float  cbC96w = asfloat(cbC.Load(min(cbCBase + 108u, RAW_MAX_OFFSET)));
    float  cbC128y = asfloat(cbC.Load(min(cbCBase + 132u, RAW_MAX_OFFSET)));
    float2 cbC144zw = asfloat(cbC.Load2(min(cbCBase + 152u, RAW_MAX_OFFSET)));
    float3 cbC160 = asfloat(cbC.Load3(min(cbCBase + 160u, RAW_MAX_OFFSET)));
    float4 cbC176 = asfloat(cbC.Load4(min(cbCBase + 176u, RAW_MAX_OFFSET)));
    float4 cbC192 = asfloat(cbC.Load4(min(cbCBase + 192u, RAW_MAX_OFFSET)));
    float3 cbC208 = asfloat(cbC.Load3(min(cbCBase + 208u, RAW_MAX_OFFSET)));
    float  cbC224w = asfloat(cbC.Load(min(cbCBase + 236u, RAW_MAX_OFFSET)));

    // 6. TBN frame (direct float32, zero f16 round-trips).
    float3 N  = input.tc1;
    float3 T  = input.tc4.xyz;
    float3 B  = input.tc4.w * cross(T, N);
    float3 Tn = normalize(T);
    float3 Bn = normalize(B);
    float3 Nn = normalize(N);

    // 7. Optional detail texture layer (with optional UV rotation & stochastic tiling).
    float2 detUV = input.tc0;
    if (asuint(cbC192.w) != 0u)
    {
        float ang = cbC192.w * 0.00277777761f;
        float fracAng = ang - trunc(ang);
        float rad = (fracAng - round(fracAng)) * 6.28318548f;
        float sRot, cRot;
        sincos(rad, sRot, cRot);
        detUV = float2(mad(cRot, input.tc0.x, -sRot * input.tc0.y), mad(cRot, input.tc0.y, sRot * input.tc0.x));
    }

    float  detH    = 0.5f;
    float2 detNegN = float2(0.0f, 0.0f);
    if (!(cbC176.z == 24.0f && cbC176.w == 24.0f))
    {
        float detMask = (cbC192.x < 0.0f) ? maskS.x : cbC192.x;
        float sliceIdx = cbC192.y;
        if (cbC192.y < 0.0f)
        {
            uint3 tbl = cbC.Load3(min(cbCBase + 240u, RAW_MAX_OFFSET));
            uint sh = ((uint)(16.0f * maskS.y)) << 1u;
            uint id = ((tbl.x >> sh) & 3u) | (((tbl.y >> sh) & 3u) << 2u) | (((tbl.z >> sh) & 3u) << 4u);
            sliceIdx = (float)id;
        }
        float slice = round(trunc(sliceIdx));
        float2 duv = detUV * (cbC176.zw * input.tc9);

        Texture2DArray<float4> detTex = ResourceDescriptorHeap[min(m0.w & 0x07ffffffu, VIEW_TITLE_LIMIT)];
        float3 detS;
        if (cbC192.z != 0.0f)
        {
            float2 dux = ddx_coarse(duv);
            float2 duy = ddy_coarse(duv);
            Texture2DArray<float4> noiseTex = ResourceDescriptorHeap[min(table_word(tabA, 5056u), NULL_VIEW_SLOT)];
            float n  = noiseTex.SampleLevel(samp66, float3(duv * 0.02f, 0.0f), 0.0f).x * 8.0f;
            float nf = frac(n);
            float ni = floor(n);

            float t0 = ni * 0.477464795f;
            float f0 = t0 - trunc(t0);
            float off0 = sin((f0 - round(f0)) * 6.28318548f);

            float t1 = (ni + 1.0f) * 0.477464795f;
            float f1 = t1 - trunc(t1);
            float off1 = sin((f1 - round(f1)) * 6.28318548f);

            float3 d0 = detTex.SampleGrad(samp75, float3(duv + off0, slice), dux, duy).xyz;
            float3 d1 = detTex.SampleGrad(samp75, float3(duv + off1, slice), dux, duy).xyz;
            float diffSum = (d0.x + d0.y + d0.z) - (d1.x + d1.y + d1.z);
            detS = lerp(d0, d1, saturate(mad(-0.1f, diffSum, nf)));
        }
        else
        {
            detS = detTex.Sample(samp75, float3(duv, slice)).xyz;
        }

        detH = mad(detS.z - 0.5f, detMask, 0.5f);
        detNegN = -(detS.xy * 2.0f - 1.0f) * (cbC176.y * detMask);
    }

    // 8. Detail normal RNM blend -> world normal.
    float2 nBase  = normS * 2.0f - 1.0f;
    float  rnmDot = 0.5f * (nBase.x * detNegN.x + nBase.y * detNegN.y + 2.0f);
    float2 nComb  = rnmDot * nBase - detNegN;
    float  nCombZ = sqrt(max(1e-4f, 1.0f - nComb.y * nComb.y - nComb.x * nComb.x));
    float2 nScaled = (cbC96w != 1.0f) ? (nComb * cbC96w) : nComb;
    float3 worldN = normalize(nScaled.x * Tn + nScaled.y * Bn + nCombZ * Nn);

    // 9. Color modulation (vector sRGB->linear + vertex/mask smoothstep blends).
    float invA     = 1.0f - maskS.w;
    float emissive = saturate(cbC32.z + saturate(invA - cbC144zw.x));
    float prodA    = cbC144zw.x * invA;
    float oneMinusP = 1.0f - prodA;
    float maskM1 = saturate((0.5f - prodA) * 2.0f);
    float maskM2 = saturate(oneMinusP * 2.0f);
    float sm1 = cbC144zw.y * (maskM1 * maskM1 * (3.0f - 2.0f * maskM1));
    float sm2 = lerp(oneMinusP, maskM2 * maskM2 * (3.0f - 2.0f * maskM2), cbC144zw.y);

    float cavOverlay = (maskS.z < 0.5f)
        ? mad(2.0f * maskS.z, detH, -maskS.z)
        : (1.0f - 2.0f * (1.0f - maskS.z) * (1.0f - detH) - maskS.z);
    float cavMod = cbC224w * cavOverlay;

    float detRoughMod = saturate(
        specS.y
        + cbC208.y * saturate(1.0f - 2.0f * detH)
        + cbC208.z * (0.5f * saturate(2.0f * detH - 1.0f))
    );
    float detAlbedoMul = mad(saturate(detH) * 2.0f - 1.0f, cbC208.x, 1.0f);

    float3 tintLin = select(
        cbC160 > 0.04045f,
        exp2(2.4f * log2((cbC160 + 0.055f) * 0.94786733f)),
        cbC160 * 0.07739938f
    );
    float3 colMod = lerp(lerp(1.0f, input.col1.rgb, sm2), tintLin, sm1);
    float3 baseColor = (albedo * detAlbedoMul) * colMod;

    // 10. Frame / wetness / puddle / curvature parameters.
    uint frameBase;
    ByteAddressBuffer frameBuf = open_raw(tabA, 1760u, frameBase);
    float2 f304     = asfloat(frameBuf.Load2(raw_off(frameBase, 304u)));
    float4 f312     = asfloat(frameBuf.Load4(raw_off(frameBase, 312u)));
    uint   frameIdx = frameBuf.Load(raw_off(frameBase, 1520u));
    float2 f1728    = asfloat(frameBuf.Load2(raw_off(frameBase, 1728u)));

    float p232 = asfloat(bufA1600.Load(raw_off(buf1600Base, 232u)));
    uint  p548 = bufA1600.Load(raw_off(buf1600Base, 548u));

    uint objBase;
    ByteAddressBuffer objBuf = open_raw(tabB, 32u, objBase);
    float obj0  = asfloat(objBuf.Load(raw_off(objBase, 0u)));
    uint  obj12 = objBuf.Load(raw_off(objBase, 12u));
    uint  obj20 = objBuf.Load(raw_off(objBase, 20u));

    Texture2D<float4> puddleTex = ResourceDescriptorHeap[min(table_word(tabA, 3136u), NULL_VIEW_SLOT)];
    float2 puddleUV = mad(asfloat(r532.y), viewRay.xy - camPos.xy, 0.5f);
    float  puddle   = puddleTex.SampleLevel(samp66, puddleUV, 0.0f).x;

    float3 viewDir = -normalize(viewRay);
    float  fres    = saturate(1.0f - dot(worldN, viewDir));
    float  fres2   = fres * fres;
    float  fres4   = fres2 * fres2;
    float  fres10  = (fres4 * fres4) * fres2;
    float  rough1  = mad(fres10, detRoughMod * cbC16.w, detRoughMod);

    float wetBias = 0.503921568f - f16tof32(p504 >> 16u);
    float wetMin  = f16tof32(p548);
    float wetMax  = f16tof32(p548 >> 16u);
    float midWet  = max(min(puddle, wetMin), min(max(puddle, wetMin), wetMax));
    float upFade  = saturate((N.z - p232) * 1.53846157f);
    float rainWet = (midWet * rainOcc * upFade) * wetBias;

    float objWet     = (float)(obj12 & 255u) * 0.00392156886f;
    bool  objWetFlag = ((obj12 >> 11u) & 1u) != 0u;
    float wA = (obj0 <= 0.0f) ? rainWet : 0.0f;
    float wB = objWetFlag ? 0.0f : (objWet * wetBias);
    float wC = objWetFlag ? objWet : 0.0f;
    float wet0 = max(wA, wB);
    float wet1 = max(cbC16.y, wC);
    float wetness = clamp(mad(-saturate(1.0f - 10.0f * wet0), wet1, wet0), -1.0f, 1.0f);

    // 11. Depth-curve AO / curvature encode.
    float dNorm = saturate((input.pos.w - f312.x) * safe_rcp_inf(f312.y - f312.x));
    float g = 1.0f - sqrt(abs(f312.z));
    float k = (f312.z > 0.0f) ? rcp(g) : g;
    float curve;
    if (dNorm < f312.w)
    {
        curve = (f312.w * dNorm) * rcp(mad(f312.w - dNorm, k, dNorm));
    }
    else
    {
        float denom = (1.00000095f - dNorm) - (f312.w - dNorm) * k;
        curve = mad((1.0f - f312.w) * (dNorm - 1.0f), rcp(denom), 1.0f);
    }
    curve = saturate(curve);

    float aoWeight   = lerp(f304.x, f304.y, curve) * (cbC16.x + cbC0w * ((maskS.z - 0.49411765f) + cavMod));
    float geomNdotV  = max(0.17364f, dot(N, viewDir));
    float signedCurv = aoWeight * rcp(2.87952089f * geomNdotV * f304.y);
    float sqrtCurv   = sqrt(abs(signedCurv));
    float encCurv    = saturate(mad(signedCurv < 0.0f ? -sqrtCurv : sqrtCurv, 0.5f, 0.5f));

    // 12. Temporal IGN dither + quad-wide material-ID classification.
    float  ignPhase = (float)((frameIdx + 19u) & 63u);
    float2 ignCoord = input.pos.xy + ignPhase * 5.58823776f;
    float  ign      = frac(52.9829178f * frac(0.0671105608f * ignCoord.x + 0.00583714992f * ignCoord.y));

    uint  matIdFlag = (maskS.w > 0.5f) ? (uint)cbC32.x : 0u;
    float qEmiss    = emissive + QuadReadAcrossX(emissive);
    qEmiss         += QuadReadAcrossY(qEmiss);
    uint  qMat      = matIdFlag + QuadReadAcrossX(matIdFlag);
    qMat           += QuadReadAcrossY(qMat);
    bool  hasEmiss  = (qEmiss > 0.0f);
    bool  hasMat    = (qMat != 0u);

    uint  outMatId;
    float outMatParam;
    if (hasMat)
    {
        if (hasEmiss)
        {
            uint packed = (((uint)(saturate(mad(0.13333334f, ign, emissive - 0.06666667f)) * 15.0f)) << 4u) | matIdFlag;
            outMatId    = 27u;
            outMatParam = (float)(packed & 255u) * 0.00392156886f;
        }
        else
        {
            outMatId    = 26u;
            outMatParam = (float)matIdFlag * 0.00392156886f;
        }
    }
    else if (hasEmiss)
    {
        outMatId    = 5u;
        outMatParam = emissive;
    }
    else
    {
        outMatId    = 0u;
        outMatParam = 0.5f;
    }

    // 13. Toksvig normal-variance specular AA.
    float rough2 = rough1;
    if (cbC128y > 0.0f)
    {
        float3 dnx = ddx_coarse(worldN);
        float3 dny = ddy_coarse(worldN);
        float  varN = dot(dnx, dnx) + dot(dny, dny);
        float  aaScale = asfloat(frameBuf.Load(raw_off(frameBase, 1568u))) + 1.0f;
        rough2 = saturate(rough1 + sqrt(min(0.18f, (cbC128y * 0.15915494f) * varN * aaScale)));
    }

    // 14. 12+12-bit Octahedral normal packing into 3x8-bit UNORM.
    float  invL1 = rcp(abs(worldN.x) + abs(worldN.y) + abs(worldN.z));
    float2 oct   = worldN.xy * invL1;
    float  negZ  = saturate(-worldN.z * invL1);
    oct.x += (oct.x >= 0.0f) ? negZ : -negZ;
    oct.y += (oct.y >= 0.0f) ? negZ : -negZ;
    uint ox    = (uint)mad(2047.5f, oct.x, 2047.5f);
    uint oy    = (uint)mad(2047.5f, oct.y, 2047.5f);
    uint opack = ox | (oy << 12u);

    // 15. Diffuse / F0 split + motion vector + outputs.
    float  maxBase = max(max(baseColor.r, baseColor.g), baseColor.b);
    float  f0T     = saturate((maxBase - f1728.x) * safe_rcp_inf(f1728.y - f1728.x));
    float  f0Scale = saturate(mad(cbC32.y, 0.04f, 0.04f));
    float  f0Bias  = f0T * f0Scale;
    float3 diff    = baseColor * saturate(1.0f - specS.x);
    float3 f0      = mad(-specS.x, baseColor - f0Bias, 1.0f - f0Bias);
    float3 f0Enc   = sqrt(1.0f - sqrt(f0));

    float ditherOff = mad(ign, 0.00784313772f, -0.00392156886f);
    float2 motionVec = (input.tc10.xy * rcp(input.tc10.w) - input.pos.xy) + c68.xy * 0.5f;

    PSOutput output;
    output.rt0 = float4(diff, (float)outMatId * 0.00392156886f);
    output.rt1 = float4(
        1.0f - rough2,
        (float)(opack & 255u) * 0.00392156886f,
        (float)((opack >> 8u) & 255u) * 0.00392156886f,
        (float)((opack >> 16u) & 255u) * 0.00392156886f
    );
    output.rt2 = float4(f0Enc, outMatParam);
    output.rt3 = float4(
        saturate(encCurv + ditherOff),
        saturate(wetness + ditherOff),
        (float)(obj20 & 255u) * 0.00392156886f,
        (float)((obj20 >> 8u) & 255u) * 0.00392156886f
    );
    output.rt4 = motionVec;
    return output;
}
