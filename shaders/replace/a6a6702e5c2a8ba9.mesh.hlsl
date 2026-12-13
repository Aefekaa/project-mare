// Native SM 6.6 replacement for a6a6702e5c2a8ba9 (ground-cover instanced mesh shader)
// Paired with pixel shader 43fc2af1f70920f1.
//
// Key optimizations vs translated baseline (47 KB DXIL, 4,643 IR insts, 293 raw loads):
//   - Exact SetMeshOutputCounts + early primitive emit & inactive-vertex return
//   - Native uint div/mod instead of 3x 18-op float-rcp Newton-Raphson divisions
//   - Unified 2-frame [loop] for current & previous wind field + grass sway + gust wave
//   - Frame-invariant 4D 24-bit Feistel PRNG and wind constants hoisted out of 2-frame loop
//   - Vectorized Load4/Load3/Load2 across instance, patch, tile, emitter, and volume buffers
//   - Terrain tile bounds check BEFORE texture sampling; view-distance loads sunk to 2-tex blend
//   - Direct float4 outputs on TEXCOORD1/TEXCOORD2 (eliminates 16 f32->f16->f32 round-trips)

cbuffer UserData : register(b0, space0)
{
    // Rows 0-3: the program's user data. Row 4 .y: the dword the host sets to 0 on NVIDIA
    // (USER_ZERO, LarpCity #2811), at the place the translation's interface gives it (dword 17
    // for this program). Every row is read at itself plus that zero, as the translation does: the
    // driver returns stale root constants for some reads at a row the code names.
    uint4 ud[5];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);
ByteAddressBuffer vb       : register(t3,   space1);
SamplerState      s_static : register(s0,   space0);

static const uint VIEW_TITLE_LIMIT = 606782u;
static const uint HEAP_VIEW_SLOT   = 606783u;
static const uint NULL_VIEW_SLOT   = 999999u;
static const uint SHIFT_MAX_SLOT   = 2097151u;
static const uint RAW_MAX_OFFSET   = 2147483584u;

static const float INV_255   = 0.00392156886f;
static const float INV_32767 = 3.05185094e-05f;
static const float INV_65535 = 1.52590219e-05f;
static const float INV_2PI   = 0.159154937f;
static const float INV_2_24  = 5.96046448e-08f;
static const float INV_2_23  = 1.1920929e-07f;

struct RawBuf
{
    ByteAddressBuffer buf;
    uint base;
};

struct MeshVert
{
    float  clipDist : SV_ClipDistance0;
    float4 pos      : SV_Position;
    nointerpolation uint4 tc0 : TEXCOORD0;
    float4 tc1      : TEXCOORD1;
    float4 tc2      : TEXCOORD2;
    float2 tc4      : TEXCOORD4;
    float2 tc5      : TEXCOORD5;
    float3 tc6      : TEXCOORD6;
    float  tc7      : TEXCOORD7;
};

groupshared uint2 gs_meshCounts;

uint safe_addr(uint base, uint off)
{
    uint sum = off + base;
    return min(max(off, sum), RAW_MAX_OFFSET);
}

uint table_slot(uint tab, uint off)
{
    return t_tables.Load(((tab + off) >> 5) << 2);
}

RawBuf open_raw_word(uint w)
{
    bool isHi = (asint(w) < 0);
    uint idx  = isHi ? HEAP_VIEW_SLOT : w;
    uint sh   = t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2);
    RawBuf r;
    r.buf  = ResourceDescriptorHeap[idx];
    r.base = isHi ? (w << 4) : sh;
    return r;
}

RawBuf open_cbv_word(uint w)
{
    bool isHi = (asint(w) < 0);
    RawBuf r;
    r.buf  = ResourceDescriptorHeap[isHi ? HEAP_VIEW_SLOT : w];
    r.base = isHi ? (w << 4) : 0u;
    return r;
}

RawBuf open_raw(uint tab, uint off)
{
    return open_raw_word(table_slot(tab, off));
}

RawBuf open_cbv(uint tab, uint off)
{
    return open_cbv_word(table_slot(tab, off));
}

uint vb_addr(uint desc, uint idx)
{
    return ((desc >> 3) & 60u) * idx + ((desc >> 7) & 33554428u);
}

uint pack_f16x2(float lo, float hi)
{
    return (f32tof16(lo) & 65535u) | (f32tof16(hi) << 16);
}

float3 decode_oct(float2 e)
{
    float z = 1.0f - abs(e.x) - abs(e.y);
    float t = saturate(-z);
    float2 xy = e + select(e >= 0.0f, -t, t);
    return normalize(float3(xy, z));
}

uint4 pcg4d_24(uint4 s)
{
    const uint M = 16777215u;
    const uint K = 12616645u;
    const uint C = 1013904223u;
    uint4 v = (s & M) * K + C;
    v.x += (v.y & M) * (v.w & M);
    v.y += (v.x & M) * (v.z & M);
    v.z += (v.x & M) * (v.y & M);
    v.w += (v.y & M) * (v.z & M);
    v ^= (v >> 12);
    v.x += (v.y & M) * (v.w & M);
    v.y += (v.x & M) * (v.z & M);
    v.z += (v.x & M) * (v.y & M);
    v.w += (v.y & M) * (v.z & M);
    return v & M;
}

float3 sample_terrain_normal(uint rawSlot, float2 nUV, SamplerState samp65)
{
    uint slot = min(rawSlot & 0x07ffffffu, VIEW_TITLE_LIMIT);
    Texture2D<float4> tex = ResourceDescriptorHeap[NonUniformResourceIndex(slot)];
    float2 xy = mad(tex.SampleLevel(samp65, nUV, 0.0f).xy, 2.0f, -1.0f);
    float  z  = sqrt(max(1e-4f, 1.0f - xy.y * xy.y - xy.x * xy.x));
    return float3(xy, z);
}

// 5-stage world wind field evaluation (cur frame = offset 0, prev frame = offset +680)
float3 eval_wind_field(
    float3 samplePos,
    bool   isPrev,
    uint   tab0,
    RawBuf windBuf,
    RawBuf volBuf,
    Texture3D<float4> turbTex,
    Texture2D<float4> globTexB,
    Texture2D<float4> globTexA,
    Texture2D<float4> emTex,
    Texture2D<float4> terrainTex,
    SamplerState samp64,
    SamplerState samp66,
    float  windScaleMul)
{
    uint wbBase = windBuf.base + (isPrev ? 680u : 0u);

    float wbScale    = asfloat(windBuf.buf.Load(wbBase + 92u)) * windScaleMul;
    uint  windFlags  = windBuf.buf.Load(wbBase + 140u);
    bool  useAltGrid = (windFlags & 4u) != 0u;
    bool  useTurb    = ((windFlags >> 1) & 1u) != 0u;

    float3 w        = float3(0.0f, 0.0f, 0.0f);
    float  ovBlend  = 0.0f;
    float  coverage = 0.0f;

    // Stage 1: Primary or Alt local 3D wind grid
    if (!useAltGrid)
    {
        float3 gOrig = asfloat(windBuf.buf.Load3(wbBase + 296u));
        float3 gInv  = asfloat(windBuf.buf.Load3(wbBase + 332u));
        float  gS    = asfloat(windBuf.buf.Load(wbBase + 348u));
        float3 uvw   = (samplePos - gOrig) * gInv * gS;
        float3 d     = abs(uvw - 0.5f);
        if (d.x <= 0.5f && d.y <= 0.5f && d.z <= 0.5f)
        {
            coverage = saturate(-5.0f * (max(max(d.x, d.y), d.z) - 0.5f));
            Texture3D<float4> gridTex = ResourceDescriptorHeap[table_slot(tab0, isPrev ? 4320u : 3936u)];
            w = gridTex.SampleLevel(samp64, uvw, 0.0f).xyz;
            if (useTurb && (wbScale > 0.0f))
            {
                float dens = turbTex.SampleLevel(samp64, uvw, 0.0f).x;
                float p96  = asfloat(windBuf.buf.Load(wbBase + 96u));
                float p372 = asfloat(windBuf.buf.Load(wbBase + 372u));
                float k    = clamp((2.0f - p96) - length(w) / p372, 0.001f, 1.0f);
                ovBlend    = saturate((1.0f - exp2(log2(1.0f - dens) / k)) * wbScale);
            }
        }
    }
    else
    {
        float3 gOrig = asfloat(windBuf.buf.Load3(wbBase + 488u));
        float3 gInv  = asfloat(windBuf.buf.Load3(wbBase + 524u));
        float  gS    = asfloat(windBuf.buf.Load(wbBase + 540u));
        float3 uvw   = (samplePos - gOrig) * gInv * gS;
        float3 d     = abs(uvw - 0.5f);
        if (d.x <= 0.5f && d.y <= 0.5f && d.z <= 0.5f)
        {
            coverage = saturate(-10.0f * (max(max(d.x, d.y), d.z) - 0.5f));
            Texture3D<float4> altTex = ResourceDescriptorHeap[table_slot(tab0, isPrev ? 4000u : 5888u)];
            float4 s = altTex.SampleLevel(samp64, uvw, 0.0f);
            w = s.xyz;
            ovBlend = saturate(s.w * wbScale);
        }
    }

    // Stage 2: High-detail overlay 3D wind grid
    if (ovBlend > 0.0f)
    {
        float  ovScale = asfloat(windBuf.buf.Load(wbBase + 292u));
        float3 ovOrig  = asfloat(windBuf.buf.Load3(wbBase + 584u));
        float3 ovInv   = asfloat(windBuf.buf.Load3(wbBase + 620u));
        float  ovS     = asfloat(windBuf.buf.Load(wbBase + 636u));
        float3 ovUvw   = (samplePos - ovOrig) * ovInv * ovS;
        Texture3D<float4> ovTex = ResourceDescriptorHeap[table_slot(tab0, isPrev ? 5632u : 5312u)];
        float3 wOv = ovTex.SampleLevel(samp64, ovUvw, 0.0f).xyz * ovScale;
        w        = lerp(w, wOv, ovBlend);
        coverage = 1.0f;
    }

    // Stage 3: Medium-range 3D wind fallback
    if (coverage < 1.0f)
    {
        float3 mOrig = asfloat(windBuf.buf.Load3(wbBase + 392u));
        float3 mInv  = asfloat(windBuf.buf.Load3(wbBase + 428u));
        float  mS    = asfloat(windBuf.buf.Load(wbBase + 444u));
        float3 mUvw  = (samplePos - mOrig) * mS * mInv;
        float3 d     = abs(mUvw - 0.5f);
        if (d.x <= 0.5f && d.y <= 0.5f && d.z <= 0.5f)
        {
            Texture3D<float4> medTex = ResourceDescriptorHeap[table_slot(tab0, isPrev ? 3104u : 4960u)];
            float3 wMed     = medTex.SampleLevel(samp64, mUvw, 0.0f).xyz;
            float4 baseWind = asfloat(windBuf.buf.Load4(wbBase + 160u));
            float2 hMinMax  = asfloat(windBuf.buf.Load2(wbBase + 176u));
            float  medMix   = asfloat(windBuf.buf.Load(wbBase + 288u));
            float3 baseVec  = baseWind.xyz * lerp(hMinMax.x, hMinMax.y, saturate(baseWind.w * samplePos.z));
            float3 wMedAdj  = baseVec + medMix * (wMed - baseVec);
            w        = lerp(wMedAdj, w, coverage);
            coverage = saturate(-10.0f * (max(max(d.x, d.y), d.z) - 0.5f));
        }
    }

    // Stages 4 & 5: Global 2D gust emitters, terrain deflection, and local wind volumes
    if (ovBlend == 0.0f)
    {
        uint numEmitters = windBuf.buf.Load(wbBase + 284u);
        if (numEmitters != 0u)
        {
            float4 g0    = asfloat(windBuf.buf.Load4(wbBase + 184u));
            float4 g1    = asfloat(windBuf.buf.Load4(wbBase + 200u));
            float2 ampYZ = asfloat(windBuf.buf.Load2(wbBase + 216u));

            float2 uvB     = (samplePos.xy - g1.xy) * g1.z;
            float3 gustAmp = globTexB.SampleLevel(samp66, uvB, 0.0f).xyz * float3(g1.w, ampYZ.x, ampYZ.y);

            float2 uvA     = (samplePos.xy - g0.xy) * g0.z;
            float3 disp    = globTexA.SampleLevel(samp66, uvA, 0.0f).xyz;
            float2 dispOff = mad(disp.xy, 2.0f, -1.0f) * g0.w;

            float  d2         = dot(disp, disp);
            float3 scaledDisp = (d2 > 0.001f) ? (gustAmp * (disp * rsqrt(d2))) : float3(0.0f, 0.0f, 0.0f);

            RawBuf emBuf     = open_raw(tab0, isPrev ? 1984u : 1024u);
            float3 maxGust   = float3(0.0f, 0.0f, 0.0f);
            float3 maxAbsDir = float3(0.0f, 0.0f, 0.0f);
            uint   emCount   = min(numEmitters, 256u);

            [loop]
            for (uint i = 0u; i < emCount; ++i)
            {
                uint   eOff = i * 60u;
                float4 e0   = asfloat(emBuf.buf.Load4(safe_addr(emBuf.base, eOff)));
                float4 e1   = asfloat(emBuf.buf.Load4(safe_addr(emBuf.base, eOff + 16u)));
                float4 e2   = asfloat(emBuf.buf.Load4(safe_addr(emBuf.base, eOff + 32u)));
                float2 e3   = asfloat(emBuf.buf.Load2(safe_addr(emBuf.base, eOff + 52u)));

                float3 rel = float3(samplePos.xy - e0.xy + dispOff, samplePos.z - e0.z);
                float  u_u = dot(e2.yzw, rel);
                float  u_v = -dot(float3(e0.w, e1.x, e1.y), rel);
                float3 gs  = emTex.SampleLevel(samp66, float2(u_u, u_v) * e3.x, 0.0f).xyz;

                maxGust = max(maxGust, (e3.y * scaledDisp) * gs);
                float3 emDir = float3(e1.z, e1.w, e2.x);
                maxAbsDir = select(abs(emDir) > abs(maxAbsDir), emDir, maxAbsDir);
            }

            w += (maxGust.x + maxGust.y + maxGust.z) * maxAbsDir;
        }

        // Stage 5: Terrain heightfield deflection + local wind volumes
        if (coverage < 1.0f)
        {
            uint tw, th;
            terrainTex.GetDimensions(tw, th);

            float3 tOrig  = asfloat(windBuf.buf.Load3(wbBase + 236u));
            float4 tScale = asfloat(windBuf.buf.Load4(wbBase + 256u));
            float2 tCell  = asfloat(windBuf.buf.Load2(wbBase + 272u));
            float2 uvT    = float2((samplePos.x - tOrig.x) * tScale.y,
                                   mad(-(samplePos.y - tOrig.y), tScale.z, 1.0f));
            float4 g = terrainTex.GatherRed(s_static, uvT);
            float2 f = frac(mad(float2(tw, th), uvT, -0.5f));

            float hTop  = lerp(g.w, g.z, f.x);
            float hBot  = lerp(g.x, g.y, f.x);
            float terrZ = mad(tScale.x, lerp(hTop, hBot, f.y), tOrig.z);

            float dHdY = lerp(g.x - g.w, g.y - g.z, f.x) * tCell.y;
            float dHdX = lerp(g.z - g.w, g.y - g.x, f.y) * tCell.y;
            float cY2  = 2.0f * tCell.x;
            float cX2  = 2.0f * tScale.w;
            float3 terrN = normalize(float3(cY2 * dHdX, -cX2 * dHdY, -(cY2 * cX2)));

            float4 bw      = asfloat(windBuf.buf.Load4(wbBase + 160u));
            float2 hMM     = asfloat(windBuf.buf.Load2(wbBase + 176u));
            float3 ambWind = bw.xyz * lerp(hMM.x, hMM.y, saturate(bw.w * samplePos.z));

            uint numVols   = windBuf.buf.Load(wbBase + 0u);
            uint volStart  = isPrev ? numVols : 0u;
            uint volEnd    = isPrev ? (numVols << 1) : numVols;
            float3 volWind = float3(0.0f, 0.0f, 0.0f);

            if (volStart < volEnd)
            {
                float hAbove   = samplePos.z - terrZ;
                uint  volSteps = min(volEnd - volStart, 256u);

                [loop]
                for (uint k = 0u; k < volSteps; ++k)
                {
                    uint   vOff     = (volStart + k) * 144u;
                    float3 vOrig    = asfloat(volBuf.buf.Load3(safe_addr(volBuf.base, vOff)));
                    float2 vInvXY   = asfloat(volBuf.buf.Load2(safe_addr(volBuf.base, vOff + 24u)));
                    float4 vScl     = asfloat(volBuf.buf.Load4(safe_addr(volBuf.base, vOff + 36u)));
                    float3 vRange   = asfloat(volBuf.buf.Load3(safe_addr(volBuf.base, vOff + 52u)));
                    float3 vTexMin  = asfloat(volBuf.buf.Load3(safe_addr(volBuf.base, vOff + 64u)));
                    float3 vTexInv  = asfloat(volBuf.buf.Load3(safe_addr(volBuf.base, vOff + 80u)));
                    float3 vOutMin  = asfloat(volBuf.buf.Load3(safe_addr(volBuf.base, vOff + 96u)));
                    float3 vOutRng  = asfloat(volBuf.buf.Load3(safe_addr(volBuf.base, vOff + 112u)));
                    uint4  vHdr     = volBuf.buf.Load4(safe_addr(volBuf.base, vOff + 128u));

                    float  vWeight  = asfloat(vHdr.x);
                    float  vMipScl  = asfloat(vHdr.y);
                    uint   normMode = vHdr.z;
                    uint   vTexSlot = min(vHdr.w & 0x07ffffffu, VIEW_TITLE_LIMIT);

                    float3 rel = samplePos - vOrig;
                    float2 vUV = float2(rel.x * vInvXY.x, mad(-rel.y, vInvXY.y, 1.0f));
                    Texture2D<float4> vTex = ResourceDescriptorHeap[vTexSlot];
                    float3 vRaw = vTex.SampleLevel(samp64, vUV, rel.z * vMipScl).xyz;
                    float3 vDir = mad(saturate((vRaw - vTexMin) * vTexInv), vOutRng, vOutMin);

                    if (normMode == 1u)
                    {
                        float l2 = dot(vDir.xy, vDir.xy);
                        vDir.xy = (l2 > 1e-4f) ? (vDir.xy * rsqrt(l2)) : float2(0.0f, 0.0f);
                    }
                    else if (normMode == 2u)
                    {
                        float l2 = dot(vDir, vDir);
                        vDir = (l2 > 1e-4f) ? (vDir * rsqrt(l2)) : float3(0.0f, 0.0f, 0.0f);
                    }

                    float tTop = saturate((hAbove - vRange.y) * vRange.z);
                    float tBot = saturate((vScl.w - hAbove) * vRange.x);
                    float wAct = (tTop < 1.0f) ? vWeight : 0.0f;
                    float xyS  = (tTop > 0.0f) ? (vScl.y * tTop) : (vScl.x * tBot);
                    float zV   = (vScl.z * vDir.z) * (1.0f - max(tTop, tBot));
                    volWind += wAct * float3(xyS * vDir.xy, zV);
                }
            }

            float3 rawW = ambWind + volWind;
            float3 proj = rawW - dot(rawW, terrN) * terrN;
            float  p2   = dot(proj, proj);
            float3 defl = (p2 > 0.001f) ? (proj * (rsqrt(p2) * length(rawW))) : float3(0.0f, 0.0f, 0.0f);

            float3 tBlend   = asfloat(windBuf.buf.Load3(wbBase + 224u));
            float  tFactor  = tBlend.z * saturate((tBlend.x + (terrZ - samplePos.z)) * tBlend.y);
            float3 terrWind = lerp(rawW, defl, tFactor);
            w = lerp(terrWind, w, coverage);
        }
    }

    return w;
}

[numthreads(128, 1, 1)]
[outputtopology("triangle")]
void main(
    uint  tid     : SV_GroupIndex,
    uint3 groupId : SV_GroupID,
    out vertices MeshVert verts[128],
    out indices  uint3    tris[128])
{
    uint udZero    = ud[4].y;
    uint4 udRow2   = ud[2u + udZero];
    uint tab0      = udRow2.x;
    uint tab1      = udRow2.y;
    uint tab2      = udRow2.z;
    uint packedCmd = ud[3u + udZero].y;

    uint gid       = groupId.x;
    uint packShift = packedCmd >> 29;

    RawBuf meshletBuf = open_raw(tab1, 96u);
    uint   meshletHdr0  = meshletBuf.buf.Load(meshletBuf.base);
    uint   meshletCount = meshletHdr0 & 131071u;

    // Packed groups (#16): a vertex thread works for meshlet subV = tid / packV and a triangle
    // thread for meshlet subP = tid / packP; each side reads its own meshlet, and both step by
    // the pack's counts (the first meshlet's descriptor word).
    uint baseMeshlet = gid;
    uint subV  = 0u;
    uint subP  = 0u;
    uint packV = 0u;
    uint packP = 0u;

    if (packShift != 0u)
    {
        baseMeshlet = gid << packShift;
        uint packWord = meshletBuf.buf.Load(meshletBuf.base + 12u);
        packV = (packWord & 127u) + 1u;
        packP = ((packWord >> 7) & 127u) + 1u;
        subV = tid / packV;
        subP = tid / packP;
    }
    uint slotV = baseMeshlet + subV;
    uint slotP = baseMeshlet + subP;

    uint instSlot    = slotV / meshletCount;
    uint subMeshlet  = slotV % meshletCount;
    uint subMeshletP = slotP % meshletCount;

    uint totalPacked = 0u;
    if (((packedCmd & 0x08000000u) != 0u) && (packShift != 0u))
    {
        RawBuf listBuf = open_raw(tab0, 2752u);
        uint   listWord = listBuf.buf.Load(min(listBuf.base + ((packedCmd << 2) & 0x1ffffffcu), RAW_MAX_OFFSET));
        totalPacked = listWord >> 15;
    }

    uint  idxByteBase = meshletBuf.buf.Load(meshletBuf.base + 4u);
    uint2 mDesc       = meshletBuf.buf.Load2(safe_addr(meshletBuf.base, 12u + (subMeshlet << 4)));
    uint2 mDescP      = (subMeshletP == subMeshlet) ? mDesc
                      : meshletBuf.buf.Load2(safe_addr(meshletBuf.base, 12u + (subMeshletP << 4)));
    uint  mVertCount  = (mDesc.x & 127u) + 1u;
    uint  mPrimCount  = ((mDescP.x >> 7) & 127u) + 1u;
    uint  vertListIdx = (mDesc.y & 65535u) | ((mDesc.x << 2) & 65536u);
    uint  primListIdx = (mDescP.y >> 16) | ((mDescP.x << 1) & 65536u);

    uint primSectionBase = ((meshletHdr0 << 4) & 0x1ffff0u) | 12u;
    uint vertSectionBase = primSectionBase + (idxByteBase << 2);
    uint vertStreamOff   = vertSectionBase + (vertListIdx << 1);

    uint totalVerts   = mVertCount;
    uint totalPrims   = mPrimCount;
    uint localV       = tid;
    uint localP       = tid;
    uint primVertBase = 0u;

    if (packShift != 0u)
    {
        uint packCount = min(baseMeshlet + (1u << packShift), totalPacked) - baseMeshlet;
        totalVerts   = packCount * packV;
        totalPrims   = packCount * packP;
        localV       = tid - subV * packV;
        localP       = tid - subP * packP;
        primVertBase = subP * packV;
    }

    uint outV = totalVerts;
    uint outP = totalPrims;
    if (packShift != 0u)
    {
        if (tid == 0u)
            gs_meshCounts = uint2(totalVerts, totalPrims);
        GroupMemoryBarrierWithGroupSync();
        outV = gs_meshCounts.x;
        outP = gs_meshCounts.y;
    }

    bool invalid = (outV == 0u) || (outP == 0u) || (outV > 128u) || (outP > 128u);
    SetMeshOutputCounts(invalid ? 0u : outV, invalid ? 0u : outP);
    if (invalid)
        return;

    // Emit triangle indices first so primitive registers die before vertex & wind work
    if (tid < outP)
    {
        uint3 tri = uint3(0u, 0u, 0u);
        // A meshlet shorter than the pack's counts leaves its last slots empty.
        if (tid < totalPrims && localP < mPrimCount)
        {
            uint  triWord = meshletBuf.buf.Load(safe_addr(meshletBuf.base, primSectionBase + ((localP + primListIdx) << 2)));
            uint3 idx     = uint3(triWord & 127u, (triWord >> 7) & 127u, (triWord >> 14) & 127u) + primVertBase;
            if (idx.x < outV && idx.y < outV && idx.z < outV)
                tri = idx;
        }
        tris[tid] = tri;
    }

    if (tid >= outV)
        return;

    if (tid >= totalVerts || localV >= mVertCount)
    {
        MeshVert z = (MeshVert)0;
        verts[tid] = z;
        return;
    }

    // -------------------------------------------------------------------------
    // Phase 1: Vertex fetch from root raw VB (t3, space1)
    // -------------------------------------------------------------------------
    uint vByteOff = vertStreamOff + (localV << 1);
    uint vIdxWord = meshletBuf.buf.Load(min(meshletBuf.base + (vByteOff & 0x7ffffffcu), RAW_MAX_OFFSET));
    uint vbIdx    = ((vByteOff & 2u) != 0u) ? (vIdxWord >> 16) : (vIdxWord & 65535u);

    uint4  vbDesc0      = vb.Load4(0u);
    uint4  posMinAndSwz = vb.Load4(96u);
    float4 posSclAndUv  = asfloat(vb.Load4(112u));
    float3 posMin       = asfloat(posMinAndSwz.xyz);
    uint   posSwz       = posMinAndSwz.w;
    float3 posScale     = posSclAndUv.xyz;
    float  uvScale      = posSclAndUv.w;

    uint2 pRaw = vb.Load2(vb_addr(vbDesc0.x, vbIdx));
    float p0   = mad(float(pRaw.x >> 8), posScale.x, posMin.x);
    float p1   = mad(float((pRaw.x & 255u) | ((pRaw.y & 65535u) << 8)), posScale.y, posMin.y);
    float p2   = mad(float(pRaw.y >> 16), posScale.z, posMin.z);

    float3 localPos = (posSwz == 0u) ? float3(p2, p1, p0)
                    : (posSwz == 1u) ? float3(p1, p2, p0)
                                     : float3(p0, p1, p2);

    uint ntWord = vb.Load(vb_addr(vbDesc0.z, vbIdx));
    float3 rawLocalN;
    float3 rawLocalT;
    if (asint(ntWord) < 0)
    {
        rawLocalN = decode_oct(mad(float2(ntWord & 1023u, (ntWord >> 10) & 1023u), 0.00195503421f, -1.0f));
        float ang = mad(float((ntWord >> 20) & 1023u), 0.00614192151f, -3.14159274f);
        float sa, ca;
        sincos(ang, sa, ca);
        float s = (rawLocalN.z >= 0.0f) ? 1.0f : -1.0f;
        float a = rcp(s + rawLocalN.z);
        float b = rawLocalN.x * rawLocalN.y * a;
        rawLocalT = float3(
            mad(s * rawLocalN.x * rawLocalN.x * a - 1.0f, ca, -b * sa),
            mad(s * b, ca, -(rawLocalN.y * rawLocalN.y * a - s) * sa),
            mad(s * rawLocalN.x, ca, -rawLocalN.y * sa)
        );
    }
    else
    {
        rawLocalN = decode_oct(mad(float2(ntWord & 255u, (ntWord >> 8) & 255u), 0.00784313772f, -1.0f));
        rawLocalT = decode_oct(mad(float2((ntWord >> 16) & 127u, (ntWord >> 23) & 127u), 0.0157480314f, -1.0f));
    }
    float bitanSign = (((ntWord >> 30) & 1u) != 0u) ? -1.0f : 1.0f;

    // Vertex color 0 (G, B, A channels) and vertex color 1 (R = tint blend, B = alt wind weight)
    uint colAddr = vb_addr(vbDesc0.y, vbIdx);
    float3 vtxColGBA;
    if ((vbDesc0.y & 15u) == 6u)
    {
        uint c = vb.Load(colAddr);
        vtxColGBA = float3((c >> 8) & 255u, (c >> 16) & 255u, c >> 24) * INV_255;
    }
    else
    {
        vtxColGBA = asfloat(vb.Load3(colAddr + 4u));
    }

    uint  col1Desc  = vb.Load(48u);
    uint  col1Raw   = vb.Load(vb_addr(col1Desc, vbIdx));
    float vtxTintW  = float(col1Raw & 255u) * INV_255;
    float vtxCol1B  = float((col1Raw >> 16) & 255u) * INV_255;

    uint   uvAddr = vb_addr(vbDesc0.w, vbIdx);
    float2 uv;
    if ((vbDesc0.w & 15u) == 2u)
    {
        uv = asfloat(vb.Load2(uvAddr));
    }
    else
    {
        uint p   = vb.Load(uvAddr);
        int2 s16 = int2(int(p << 16) >> 16, int(p) >> 16);
        uv = max(float2(s16) * INV_32767, -1.0f) * uvScale;
    }

    // -------------------------------------------------------------------------
    // Phase 2: Patch, grass type, instance transform & flatten/cull mask
    // -------------------------------------------------------------------------
    // Coalesce contiguous tab1 descriptor table loads: (32,64), (128,160,192,224), (256,288)
    uint2 t1_32_64  = t_tables.Load2(((tab1 + 32u)  >> 5) << 2);
    uint4 t1_128    = t_tables.Load4(((tab1 + 128u) >> 5) << 2);
    uint2 t1_256    = t_tables.Load2(((tab1 + 256u) >> 5) << 2);
    uint2 t0_896    = t_tables.Load2(((tab0 + 896u) >> 5) << 2);

    RawBuf propBuf     = open_raw_word(t1_32_64.x);
    uint   propId      = propBuf.buf.Load(propBuf.base + 20u);
    RawBuf propInfoBuf = open_raw(tab0, 2848u);
    uint   propInfoOff = propId * 48u;
    uint   patchIdx    = propInfoBuf.buf.Load(safe_addr(propInfoBuf.base, propInfoOff + 8u))  >> 16;
    uint   typeIdx     = propInfoBuf.buf.Load(safe_addr(propInfoBuf.base, propInfoOff + 24u)) >> 16;
    uint   patchOff    = patchIdx << 6;
    uint   typeOff     = typeIdx * 912u;

    RawBuf grassTypeBuf = open_raw(tab0, 1920u);
    uint4  gtHdr        = grassTypeBuf.buf.Load4(min(grassTypeBuf.base + typeOff + 124u, RAW_MAX_OFFSET));
    bool   useUnifScale = (gtHdr.x == 0u);
    float2 bendHeightMM = asfloat(gtHdr.yz);
    int    tileCount    = asint(gtHdr.w);

    RawBuf grassGlobalBuf = open_raw(tab0, 2528u);
    uint   groundFlags    = grassGlobalBuf.buf.Load(grassGlobalBuf.base);
    float4 g128           = asfloat(grassGlobalBuf.buf.Load4(grassGlobalBuf.base + 128u));
    float  g144           = asfloat(grassGlobalBuf.buf.Load(grassGlobalBuf.base + 144u));

    RawBuf instMetaBuf = open_raw_word(t1_128.y);
    uint   instMeta    = instMetaBuf.buf.Load(safe_addr(instMetaBuf.base, instSlot << 2));
    uint   instIdx     = instMeta & 65535u;
    float  lodFade     = float((instMeta >> 16) & 255u) * INV_255;

    RawBuf patchBuf  = open_raw_word(t0_896.y);
    float4 pA        = asfloat(patchBuf.buf.Load4(min(patchBuf.base + patchOff,       RAW_MAX_OFFSET)));
    float4 pB        = asfloat(patchBuf.buf.Load4(min(patchBuf.base + patchOff + 16u, RAW_MAX_OFFSET)));
    float  pScaleMax = asfloat(patchBuf.buf.Load(min(patchBuf.base  + patchOff + 32u, RAW_MAX_OFFSET)));
    float3 patchMin  = pA.xyz;
    float3 patchSize = float3(pA.w, pB.xy);
    float  pScaleMin = pB.w;

    RawBuf instBuf = open_raw_word(t1_32_64.y);
    uint4  instRaw = instBuf.buf.Load4(min(instBuf.base + (instIdx << 4), RAW_MAX_OFFSET));

    float3 posQ     = float3(instRaw.x & 65535u, instRaw.x >> 16, instRaw.y & 65535u) * INV_65535;
    float2 tiltXY   = mad(float2((instRaw.y >> 16) & 255u, instRaw.y >> 24), 0.00784313772f, -1.0f);
    float3 instTint = float3(instRaw.z & 255u, (instRaw.z >> 8) & 255u, (instRaw.z >> 16) & 255u) * INV_255;
    float  scaleQ   = float(instRaw.z >> 24) * INV_255;
    uint   rotIdx   = ((instRaw.w >> 8) & 255u) % 72u;

    RawBuf rotMatBuf = open_raw(tab0, 256u);
    uint   rotOff    = rotIdx * 48u;
    float3 mR0 = asfloat(rotMatBuf.buf.Load3(safe_addr(rotMatBuf.base, rotOff)));
    float3 mR1 = asfloat(rotMatBuf.buf.Load3(safe_addr(rotMatBuf.base, rotOff + 16u)));
    float3 mR2 = asfloat(rotMatBuf.buf.Load3(safe_addr(rotMatBuf.base, rotOff + 32u)));

    float  instScale = max(0.0f, mad(scaleQ, pScaleMax - pScaleMin, pScaleMin));
    float3 instPos   = mad(posQ, patchSize, patchMin);
    float  xyScale   = useUnifScale ? instScale : 1.0f;
    float3 scaledLocalPos = float3(localPos.xy * xyScale, localPos.z * instScale);

    // Rodrigues tilt matrix composed with quantized Y/Z rotation
    float  tz2         = max(1e-4f, 1.0f - tiltXY.y * tiltXY.y - tiltXY.x * tiltXY.x);
    float  tz          = sqrt(tz2);
    float  lenXY2      = dot(tiltXY, tiltXY);
    float  sinTheta    = sqrt(lenXY2);
    float  invLenXY    = rsqrt(lenXY2);
    float2 ax          = float2(-tiltXY.y, tiltXY.x) * invLenXY;
    float  oneMinusCos = 1.0f - tz;
    bool   hasTilt     = (tz < 1.0f);

    float T00 = hasTilt ? mad(ax.x * ax.x, oneMinusCos, tz) : 1.0f;
    float T01 = hasTilt ? (ax.x * ax.y * oneMinusCos)       : 0.0f;
    float T02 = hasTilt ? (ax.y * sinTheta)                 : 0.0f;
    float T11 = hasTilt ? mad(ax.y * ax.y, oneMinusCos, tz) : 1.0f;
    float T12 = hasTilt ? -(ax.x * sinTheta)                : 0.0f;
    float T20 = hasTilt ? -(ax.y * sinTheta)                : 0.0f;
    float T21 = hasTilt ? (ax.x * sinTheta)                 : 0.0f;
    float T22 = min(1.0f, tz);

    float3 tRow0 = float3(T00, T01, T02);
    float3 tRow1 = float3(T01, T11, T12);
    float3 tRow2 = float3(T20, T21, T22);

    float3 instBasisX = float3(dot(mR0, tRow0), dot(mR0, tRow1), dot(mR0, tRow2));
    float3 instBasisY = float3(dot(mR1, tRow0), dot(mR1, tRow1), dot(mR1, tRow2));
    float3 instBasisZ = float3(dot(mR2, tRow0), dot(mR2, tRow1), dot(mR2, tRow2));

    float3 baseOffXY    = scaledLocalPos.x * instBasisX + scaledLocalPos.y * instBasisY;
    float3 baseWorldPos = float3(baseOffXY.xy + instPos.xy,
                                 mad(scaledLocalPos.z, instBasisZ.z, baseOffXY.z) + instPos.z);

    SamplerState samp64 = SamplerDescriptorHeap[64];
    SamplerState samp65 = SamplerDescriptorHeap[65];
    SamplerState samp66 = SamplerDescriptorHeap[66];
    SamplerState samp67 = SamplerDescriptorHeap[67];

    // Flatten / clear decal mask test
    bool  clipVertex    = false;
    float invSize       = rcp(g128.x);
    float invHalfSize   = rcp(g128.x * 0.5f);
    float border        = mad(10.0f, invSize, -1.0f);
    float invTenOverSz  = rcp(10.0f * invSize);
    float2 relNorm      = (baseWorldPos.xy - g128.yz) * invHalfSize;
    float2 maskFade2    = saturate(mad(-(border + abs(relNorm)), invTenOverSz, 1.0f));
    if (min(maskFade2.x, maskFade2.y) > 0.0f)
    {
        float2 maskUV = float2(mad(0.5f, relNorm.x, g128.w + 0.5f),
                               mad(-0.5f, relNorm.y, 0.5f - g144));
        Texture2D<float4> maskTex = ResourceDescriptorHeap[t1_128.w];
        float4 m = maskTex.SampleLevel(samp66, maskUV, 0.0f);
        bool keep = (m.w != 0.0f) | (((m.x != 0.0f) | (m.y != 0.0f)) & ((m.x != 1.0f) | (m.y != 1.0f) | (m.z != 1.0f)));
        clipVertex = !keep;
    }

    // World & camera CBVs (needed for clip projection and optional 2-normal-map distance blend)
    RawBuf worldMatBuf = open_raw_word(t1_128.z);
    float3 cw0 = asfloat(worldMatBuf.buf.Load3(worldMatBuf.base));
    float3 cw1 = asfloat(worldMatBuf.buf.Load3(worldMatBuf.base + 16u));
    float3 cw2 = asfloat(worldMatBuf.buf.Load3(worldMatBuf.base + 32u));
    float3 cw3 = asfloat(worldMatBuf.buf.Load3(worldMatBuf.base + 48u));

    RawBuf camCb = open_cbv_word(t1_256.y);

    // Terrain normal-map tile lookup (skip texture fetches on non-covering tiles)
    float3 terrNormal = float3(0.0f, 0.0f, 1.0f);
    if (tileCount >= 1)
    {
        uint maxTiles = min(asuint(tileCount), 256u);
        [loop]
        for (uint ti = 0u; ti < maxTiles; ++ti)
        {
            uint4 tile = grassTypeBuf.buf.Load4(safe_addr(grassTypeBuf.base, typeOff + 140u + (ti << 4)));
            if ((tile.z | tile.w) == 0u)
                continue;

            float2 localXY = mad(-512.0f, float2(asint(tile.x), asint(tile.y)), baseWorldPos.xy);
            float2 uv01    = float2(1.953125e-03f * localXY.x, mad(-1.953125e-03f, localXY.y, 1.0f));
            if (uv01.x >= 0.0f && uv01.x <= 1.0f && uv01.y >= 0.0f && uv01.y <= 1.0f)
            {
                float2 nUV = float2(mad(0.00194549561f, localXY.x, 1.953125e-03f),
                                    mad(-0.00194549561f, localXY.y, 0.998046875f));
                bool hasA = (tile.z != 0u);
                bool hasB = (tile.w != 0u);

                float3 nA = hasA ? sample_terrain_normal(tile.z, nUV, samp65) : float3(0.0f, 0.0f, 1.0f);
                float3 nB = hasB ? sample_terrain_normal(tile.w, nUV, samp65) : float3(0.0f, 0.0f, 1.0f);
                nA.y = -nA.y;

                if (hasA && !hasB)
                {
                    terrNormal = nA;
                }
                else if (!hasA && hasB)
                {
                    terrNormal = nB;
                }
                else
                {
                    float blendRange = asfloat(grassGlobalBuf.buf.Load(grassGlobalBuf.base + 168u));
                    if (blendRange <= 0.0f)
                    {
                        terrNormal = nA;
                    }
                    else
                    {
                        float  blendStart = asfloat(grassGlobalBuf.buf.Load(grassGlobalBuf.base + 164u));
                        float3 baseXform  = baseWorldPos.x * cw0 + baseWorldPos.y * cw1 + baseWorldPos.z * cw2 + cw3;
                        float3 vR0        = asfloat(camCb.buf.Load3(camCb.base));
                        float3 vR1        = asfloat(camCb.buf.Load3(camCb.base + 16u));
                        float3 vR2        = asfloat(camCb.buf.Load3(camCb.base + 32u));
                        float3 vR3        = asfloat(camCb.buf.Load3(camCb.base + 48u));
                        float  camDist    = length(baseXform.x * vR0 + baseXform.y * vR1 + baseXform.z * vR2 + vR3);
                        float  t          = saturate((camDist - blendStart) / blendRange);
                        terrNormal        = lerp(nA, nB, t);
                    }
                }
                break;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Phase 3: Tangent frame & unified 2-frame wind simulation
    // -------------------------------------------------------------------------
    RawBuf cb2     = open_cbv(tab2, 0u);
    float4 cb2_160 = asfloat(cb2.buf.Load4(cb2.base + 160u));
    uint   windOn  = cb2.buf.Load(cb2.base + 124u);

    bool  altWindCh   = ((groundFlags >> 1) & 1u) != 0u;
    uint  windSeedVal = altWindCh ? asuint(vtxColGBA.z) : asuint(vtxColGBA.x);
    float windWeight  = altWindCh ? vtxCol1B            : vtxColGBA.y;

    float  terrNormalMod = cb2_160.y * (terrNormal.z - 0.5f);
    float3 upBasis = normalize(float3(mad(cb2_160.z, terrNormal.x, instBasisZ.x),
                                      mad(cb2_160.z, terrNormal.y, instBasisZ.y),
                                      instBasisZ.z));
    float3 frameF1 = cross(upBasis, instBasisX);
    float3 frameF0 = cross(frameF1, upBasis);

    // Determine how many wind-field frames are actually observable:
    //   windOn != 0                     -> 2 frames (cur + prev bend & windNormalBlend)
    //   windOn == 0 && !(groundFlags&8) -> 1 frame  (cur wind length for windNormalBlend only)
    //   windOn == 0 &&  (groundFlags&8) -> 0 frames (all wind outputs are strictly 0)
    uint   windFrames  = (windOn != 0u) ? 2u : (((groundFlags & 8u) == 0u) ? 1u : 0u);
    float3 curBendDir  = float3(0.0f, 0.0f, 0.0f);
    float  curBendAmp  = 0.0f;
    float  curWindLen  = 0.0f;
    float3 prevBendDir = float3(0.0f, 0.0f, 0.0f);
    float  prevBendAmp = 0.0f;

    [branch]
    if (windFrames != 0u)
    {
        // Hoist all frame-invariant wind buffers, textures, constants, and 4D PCG hash out of 2-frame loop
        RawBuf windBuf = open_raw_word(t0_896.x);
        RawBuf volBuf  = open_raw(tab0, 2656u);

        Texture3D<float4> turbTex     = ResourceDescriptorHeap[table_slot(tab0, 3456u)];
        Texture2D<float4> globTexB    = ResourceDescriptorHeap[table_slot(tab0, 5856u)];
        Texture2D<float4> globTexA    = ResourceDescriptorHeap[table_slot(tab0, 4896u)];
        Texture2D<float4> emTex       = ResourceDescriptorHeap[table_slot(tab0, 5792u)];
        Texture2D<float4> terrainTex  = ResourceDescriptorHeap[table_slot(tab0, 4704u)];

        float2 frameTimesO2Pi = float2(0.0f, 0.0f);
        float4 cb2_128        = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 cb2_144        = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float2 hashUvBase     = float2(0.0f, 0.0f);
        float2 hashDir        = float2(0.0f, 0.0f);
        float4 g220           = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float3 g236           = float3(0.0f, 0.0f, 0.0f);
        bool   gustEnabled    = ((groundFlags & 4u) == 0u);

        if (windOn != 0u)
        {
            RawBuf timeBuf = open_raw(tab0, 1760u);
            frameTimesO2Pi = asfloat(timeBuf.buf.Load2(timeBuf.base + 1544u)) * INV_2PI;
            cb2_128        = asfloat(cb2.buf.Load4(cb2.base + 128u));
            cb2_144        = asfloat(cb2.buf.Load4(cb2.base + 144u));

            uint4 h1   = pcg4d_24(uint4(asuint(instBasisZ.x + instPos.x),
                                        asuint(instBasisZ.y + instPos.y),
                                        asuint(instBasisZ.z + instPos.z),
                                        windSeedVal));
            uint4 h2   = pcg4d_24(h1);
            hashUvBase = float2(h1.xy) * INV_2_24;
            hashDir    = normalize(mad(float2(h2.xy), INV_2_23, -1.0f));

            if (gustEnabled)
            {
                g220 = asfloat(grassGlobalBuf.buf.Load4(grassGlobalBuf.base + 220u));
                g236 = asfloat(grassGlobalBuf.buf.Load3(grassGlobalBuf.base + 236u));
            }
        }

        Texture1D<float4> windCurve1D = ResourceDescriptorHeap[t1_256.x];
        Texture2D<float4> noiseTex    = ResourceDescriptorHeap[table_slot(tab0, 3840u)];
        Texture2D<float4> gustTex     = ResourceDescriptorHeap[table_slot(tab0, 4064u)];

        [loop]
        for (uint frame = 0u; frame < windFrames; ++frame)
        {
            bool   isPrev  = (frame != 0u);
            uint   wbBase  = windBuf.base + (isPrev ? 680u : 0u);
            float3 worldW  = eval_wind_field(baseWorldPos, isPrev, tab0, windBuf, volBuf,
                                             turbTex, globTexB, globTexA, emTex, terrainTex,
                                             samp64, samp66, cb2_160.x);
            float  windStr = asfloat(windBuf.buf.Load(wbBase + 280u));
            float3 ws      = worldW * windStr;
            float  wLenSq  = dot(ws, ws);
            float3 wDir    = (wLenSq > 0.001f) ? (ws * rsqrt(wLenSq)) : float3(0.0f, 0.0f, 0.0f);
            float  wLen    = sqrt(wLenSq);

            float3 bDir = wDir;
            float  bAmp = 0.0f;

            if (windOn != 0u)
            {
                float fTime  = isPrev ? frameTimesO2Pi.y : frameTimesO2Pi.x;
                float f0     = 0.01f * cb2_128.z;
                float f1     = 0.01f * cb2_128.w;
                float invWW  = 1.0f - windWeight;
                float t0     = mad(cb2_144.z, f0 * invWW, f0 * fTime);
                float t1     = mad(cb2_144.z, f1 * invWW, f1 * fTime);
                float curveT = saturate((wLen - cb2_128.x) / (cb2_128.y - cb2_128.x));
                float curveR = windCurve1D.SampleLevel(samp65, curveT, 0.0f).x;

                float n0 = noiseTex.SampleLevel(samp67, mad(hashDir, t0, hashUvBase), 0.0f).z;
                float n1 = noiseTex.SampleLevel(samp67, mad(hashDir, t1, hashUvBase), 0.0f).z;

                float baseBend = lerp(cb2_144.x * n0, cb2_144.y * n1, curveR)
                               * ((cb2_144.w + 1.0f) * windWeight / (cb2_144.w + windWeight));
                bAmp = baseBend;

                if (gustEnabled)
                {
                    float3 baseWindDir = asfloat(windBuf.buf.Load3(wbBase + 160u));
                    float  sPh, cPh;
                    sincos(fTime, sPh, cPh);
                    float  wCos   = mad(cPh, 0.5f, 0.5f);
                    float  wSin   = mad(sPh, 0.5f, 0.5f);
                    float2 gustUV = mad(g220.y, instPos.xy, -(baseWindDir.xy * (g220.z * fTime)));
                    float3 gSmp   = gustTex.SampleLevel(samp66, gustUV, 0.0f).xyz;
                    float  gVal   = lerp(gSmp.x, lerp(gSmp.y, gSmp.z, wSin), wCos);

                    float  gustMin   = mad(g220.x, cb2_128.y - cb2_128.x, cb2_128.x);
                    float  gustLenT  = saturate((wLen - gustMin) / (cb2_128.y - gustMin));
                    float  hT        = saturate((localPos.z - bendHeightMM.x) / (bendHeightMM.y - bendHeightMM.x));
                    float  gustMod   = gVal * gustLenT * exp2(log2(hT) * mad(g236.x, gVal, 1.0f));

                    bDir = normalize(lerp(baseWindDir, wDir, g236.y));
                    bAmp = lerp(g220.w * gustMod, baseBend, g236.z);
                }
            }

            if (isPrev)
            {
                prevBendDir = bDir;
                prevBendAmp = bAmp;
            }
            else
            {
                curBendDir = bDir;
                curBendAmp = bAmp;
                curWindLen = wLen;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Phase 4: Final bent world positions, clip projections & vertex output
    // -------------------------------------------------------------------------
    float3 curAxis      = normalize(mad(curBendAmp,  curBendDir,  instBasisZ));
    float3 prevAxis     = normalize(mad(prevBendAmp, prevBendDir, instBasisZ));
    float3 curWorldPos  = mad(scaledLocalPos.z, curAxis,  baseOffXY) + instPos;
    float3 prevWorldPos = mad(scaledLocalPos.z, prevAxis, baseOffXY) + instPos;
    float  curWorldZ    = clipVertex ? -5001.0f : curWorldPos.z;
    float  clipDist     = (curWorldZ < -5000.0f) ? -1.0f : 0.0f;

    float3 worldN = normalize(rawLocalN.x * frameF0 + rawLocalN.y * frameF1 + rawLocalN.z * upBasis);
    float3 worldT = normalize(rawLocalT.x * frameF0 + rawLocalT.y * frameF1 + rawLocalT.z * upBasis);

    // Octahedral-encoded instance tilt + terrain normal
    float3 tiltTerrN = normalize(float3(tiltXY.x + cb2_160.z * terrNormal.x,
                                        tiltXY.y + cb2_160.z * terrNormal.y,
                                        tz));
    float  invL1  = rcp(abs(tiltTerrN.x) + abs(tiltTerrN.y) + abs(tiltTerrN.z));
    float  wrap   = saturate(-tiltTerrN.z * invL1);
    float2 octXY  = mad(tiltTerrN.xy, invL1, select(tiltTerrN.xy >= 0.0f, wrap, -wrap));
    float2 oct01  = mad(octXY, 0.5f, 0.5f);

    float3 tintLin = mad(instTint * instTint - 1.0f, vtxTintW, 1.0f);

    float2 g204            = asfloat(grassGlobalBuf.buf.Load2(grassGlobalBuf.base + 204u));
    float  g216            = asfloat(grassGlobalBuf.buf.Load(grassGlobalBuf.base + 216u));
    float  windNormalBlend = (((groundFlags >> 3) & 1u) != 0u)
                           ? 0.0f
                           : ((cb2_160.w * g216) * saturate((curWindLen - g204.x) / (g204.y - g204.x)));

    float3 pw0 = asfloat(worldMatBuf.buf.Load3(worldMatBuf.base + 64u));
    float3 pw1 = asfloat(worldMatBuf.buf.Load3(worldMatBuf.base + 80u));
    float3 pw2 = asfloat(worldMatBuf.buf.Load3(worldMatBuf.base + 96u));
    float3 pw3 = asfloat(worldMatBuf.buf.Load3(worldMatBuf.base + 112u));

    float3 curXformPos  = curWorldPos.x  * cw0 + curWorldPos.y  * cw1 + curWorldZ      * cw2 + cw3;
    float3 prevXformPos = prevWorldPos.x * pw0 + prevWorldPos.y * pw1 + prevWorldPos.z * pw2 + pw3;

    float4 vp0 = asfloat(camCb.buf.Load4(camCb.base + 352u));
    float4 vp1 = asfloat(camCb.buf.Load4(camCb.base + 368u));
    float4 vp2 = asfloat(camCb.buf.Load4(camCb.base + 384u));
    float4 vp3 = asfloat(camCb.buf.Load4(camCb.base + 400u));
    float4 curClip = curXformPos.x * vp0 + curXformPos.y * vp1 + curXformPos.z * vp2 + vp3;

    float4 pvp0 = asfloat(camCb.buf.Load4(camCb.base + 416u));
    float4 pvp1 = asfloat(camCb.buf.Load4(camCb.base + 432u));
    float4 pvp2 = asfloat(camCb.buf.Load4(camCb.base + 448u));
    float4 pvp3 = asfloat(camCb.buf.Load4(camCb.base + 464u));
    float4 prevClip = prevXformPos.x * pvp0 + prevXformPos.y * pvp1 + prevXformPos.z * pvp2 + pvp3;

    RawBuf jitterBuf   = open_raw_word(t1_128.x);
    float2 jitterScale = asfloat(jitterBuf.buf.Load2(jitterBuf.base + 68u));

    MeshVert o;
    o.clipDist = clipDist;
    o.pos      = curClip;
    o.tc0      = uint4(pack_f16x2(tintLin.x, tintLin.y),
                       pack_f16x2(tintLin.z, lodFade),
                       pack_f16x2(oct01.x, oct01.y),
                       f32tof16(bitanSign) << 16);
    o.tc1      = float4(worldN, windNormalBlend);
    o.tc2      = float4(worldT, terrNormalMod);
    o.tc4      = float2(prevClip.x * 0.5f * jitterScale.x,
                        prevClip.y * -0.5f * jitterScale.y);
    o.tc5      = uv;
    o.tc6      = float3(curWorldPos.x, curWorldPos.y, curWorldZ);
    o.tc7      = prevClip.w;
    verts[tid] = o;
}
