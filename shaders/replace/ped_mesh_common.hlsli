// Shared implementation for pre-skinned pedestrian mesh shaders (MS_VS_PedTransformPreSkinD_b1a27fc2_Wrapped):
// - f841ad74ec6e7367.mesh.hlsl (default: TANGENT0/TANGENT1, t_vb[76] aniso desc, UV0 decals, TEXCOORD18.zw = UV1)
// - 5bd95fdec765c0d6.mesh.hlsl (PED_MESH_VARIANT_5BD9: TEXCOORD13/TEXCOORD19, t_vb[72] aniso desc,
//                               per-decal UV channel selection via decal[+96], TEXCOORD18.zw = UV3)
//
// Interface (matches translated DXIL 1:1):
// - b0, space0: UserData (16 dwords):
//     ud[2].x = tab0, ud[2].y = tab1, ud[3].y = meshletParam (bit 28: indirect meshlet list)
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
// - t3,   space1: vertex buffer raw SRV
// - ResourceDescriptorHeap: raw SRVs, CBVs (as raw ByteAddressBuffer), Buffer<float4> indirect list
//
// Optimizations vs translated DXIL (~2,600 lines -> ~1,700 lines, -35%+ bytecode / -30%+ insts):
// - Emits exact SetMeshOutputCounts(vertCount, primCount) instead of fixed (128, 128) + 128 dummy tris.
// - Emits triangle indices immediately and exits early for tid >= vertCount.
// - Checks pre-skinned vertex kill sentinel (0xFFFFFFFF) BEFORE decoding t_vb attributes or matrices.
// - Opens a single pre-skin buffer handle (eliminates 7 duplicate useBufB branches & handle lookups).
// - Coalesces adjacent t_tables slots (tab1+0/32, tab1+192/224), pre-skin prevNT+prevPos (Load2/3/4),
//   draw72+84 (Load4), ped0..12 (Load4), aligned float3 world matrices, and decal fields (Load3s).
// - Uses SM 6.6 typed ByteAddressBuffer.Load<floatN>() and explicit mad() chains for matrix/cross math.
// - Deduplicates the double decal-index fallback lookup and defers fbBuf/decalBuf/uv1 opens until needed.
// - Replaces GCN software sin/cos range reduction with native sincos() and shares decode helpers.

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
ByteAddressBuffer t_vb     : register(t3,   space1);

static const uint VIEW_TITLE_LIMIT = 606782u;
static const uint HEAP_VIEW_SLOT   = 606783u;
static const uint NULL_VIEW_SLOT   = 999999u;
static const uint SHIFT_MAX_SLOT   = 2097151u;
static const uint RAW_MAX_OFFSET   = 2147483584u;

uint table_word(uint table_base, uint byte_off)
{
    return t_tables.Load(((table_base + byte_off) >> 5u) << 2u);
}

uint2 table_word2(uint table_base, uint byte_off)
{
    return t_tables.Load2(((table_base + byte_off) >> 5u) << 2u);
}

ByteAddressBuffer open_raw_word(uint w, out uint base_off)
{
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2u);
    uint slot = min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
    return ResourceDescriptorHeap[slot];
}

ByteAddressBuffer open_raw(uint table_base, uint byte_off, out uint base_off)
{
    return open_raw_word(table_word(table_base, byte_off), base_off);
}

ByteAddressBuffer open_cbv(uint table_base, uint byte_off, out uint base_off)
{
    uint w = table_word(table_base, byte_off);
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : 0u;
    uint slot = min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
    return ResourceDescriptorHeap[slot];
}

uint raw_off(uint base_off, uint off)
{
    uint sum = base_off + off;
    return min(max(off, sum), RAW_MAX_OFFSET);
}

uint raw_off_simple(uint base_off, uint off)
{
    return min(base_off + off, RAW_MAX_OFFSET);
}

uint vb_attr_off(uint desc, uint vIdx)
{
    uint stride = (desc >> 3u) & 60u;
    uint base   = (desc >> 7u) & 33554428u;
    return stride * vIdx + base;
}

float3 cross_mad(float3 a, float3 b)
{
    return mad(a.yzx, b.zxy, -(a.zxy * b.yzx));
}

float2 load_uv(uint desc, uint vIdx, float uvScale)
{
    uint off = vb_attr_off(desc, vIdx);
    [branch]
    if ((desc & 15u) == 2u)
    {
        return t_vb.Load<float2>(off);
    }
    uint packed = t_vb.Load(off);
    int su = int(packed << 16u) >> 16;
    int sv = int(packed) >> 16;
    float fu = max(float(su) * (1.0f / 32767.0f), -1.0f);
    float fv = max(float(sv) * (1.0f / 32767.0f), -1.0f);
    return float2(fu, fv) * uvScale;
}

float3 oct_decode_norm(float ox, float oy)
{
    float oz = 1.0f - abs(ox) - abs(oy);
    float t  = saturate(-oz);
    float nx = ox + ((ox >= 0.0f) ? -t : t);
    float ny = oy + ((oy >= 0.0f) ? -t : t);
    return normalize(float3(nx, ny, oz));
}

void decode_packed_nt(uint w, out float3 outN, out float3 outT, out float outSign)
{
    outSign = (((w >> 30u) & 1u) != 0u) ? -1.0f : 1.0f;
    [branch]
    if ((w & 0x80000000u) != 0u)
    {
        float ox = mad(2.0f / 1023.0f, float(w & 1023u), -1.0f);
        float oy = mad(2.0f / 1023.0f, float((w >> 10u) & 1023u), -1.0f);
        outN = oct_decode_norm(ox, oy);

        float angle = mad(float((w >> 20u) & 1023u), 0.00614192151f, -3.14159274f);
        float sinA, cosA;
        sincos(angle, sinA, cosA);

        float s     = (outN.z >= 0.0f) ? 1.0f : -1.0f;
        float a     = 1.0f / (outN.z + s);
        float sNx   = s * outN.x;
        float aNxNy = a * outN.x * outN.y;
        float b1x   = mad(a * outN.x, sNx, -1.0f);
        float b1y   = s * aNxNy;
        float b2y   = mad(a * outN.y, outN.y, -s);

        outT = float3(
            mad(b1x, cosA, -(aNxNy  * sinA)),
            mad(b1y, cosA, -(b2y    * sinA)),
            mad(sNx, cosA, -(outN.y * sinA)));
    }
    else
    {
        float ox = mad(2.0f / 255.0f, float(w & 255u), -1.0f);
        float oy = mad(2.0f / 255.0f, float((w >> 8u) & 255u), -1.0f);
        outN = oct_decode_norm(ox, oy);

        float tx = mad(2.0f / 127.0f, float((w >> 16u) & 127u), -1.0f);
        float ty = mad(2.0f / 127.0f, float((w >> 23u) & 127u), -1.0f);
        outT = oct_decode_norm(tx, ty);
    }
}

float3 decode_skin_pos_24_24_16(uint2 w)
{
    uint ux = w.x >> 8u;
    uint uy = (w.x & 255u) | ((w.y & 65535u) << 8u);
    uint uz = w.y >> 16u;
    // Match the depth-prepass shader's exact unfused `v_mad_f32` rounding
    // so `SV_Position` stays bit-invariant across `DepthFunc = EQUAL` passes.
    precise float px = 3.57627897e-07f * float(ux);
    precise float py = 3.57627897e-07f * float(uy);
    precise float pz = 9.15541314e-05f * float(uz);
    precise float rx = px + (-3.0f);
    precise float ry = py + (-3.0f);
    precise float rz = pz + (-3.0f);
    return float3(rx, ry, rz);
}

float3 decode_skin_pos_10_10_10(uint w)
{
    float3 u = float3(float(w & 1023u), float((w >> 10u) & 1023u), float((w >> 20u) & 1023u));
    // Match exact unfused sequence: t = (1/1023)*u; t2 = t + t; pos = 3*t2 - 3.
    precise float3 t  = (1.0f / 1023.0f) * u;
    precise float3 t2 = t + t;
    precise float3 p  = 3.0f * t2;
    precise float3 r  = p + (-3.0f);
    return r;
}

float2 apply_decal_xform(ByteAddressBuffer decalBuf, uint decalBase, uint entryOff, float2 srcUV)
{
    uint flags = decalBuf.Load(raw_off(decalBase, entryOff + 80u));
    [branch]
    if ((flags & 256u) == 0u)
    {
        return srcUV;
    }

    float3 r0 = decalBuf.Load<float3>(raw_off(decalBase, entryOff + 20u));
    float3 r1 = decalBuf.Load<float3>(raw_off(decalBase, entryOff + 36u));
    return float2(
        mad(r0.y, srcUV.y, mad(r0.x, srcUV.x, r0.z)),
        mad(r1.y, srcUV.y, mad(r1.x, srcUV.x, r1.z)));
}

struct VertexOut
{
    float4 pos  : SV_Position;   // r0.xyzw
    float4 tc0  : TEXCOORD0;     // r1.xyzw
    float4 tc1  : TEXCOORD1;     // r2.xyzw
    float4 tc2  : TEXCOORD2;     // r3.xyzw
    float4 tc3  : TEXCOORD3;     // r4.xyzw
    float3 tc4  : TEXCOORD4;     // r5.xyz
    float  tc7  : TEXCOORD7;     // r5.w
    float3 tc5  : TEXCOORD5;     // r6.xyz
    float  tc8  : TEXCOORD8;     // r6.w
    float3 tc6  : TEXCOORD6;     // r7.xyz
    float  tc14 : TEXCOORD14;    // r7.w
    float4 tc11 : TEXCOORD11;    // r8.xyzw
    float3 tc12 : TEXCOORD12;    // r9.xyz
    float  tc15 : TEXCOORD15;    // r9.w
#ifdef PED_MESH_VARIANT_5BD9
    float3 tan0 : TEXCOORD13;    // r10.xyz
#else
    float3 tan0 : TANGENT0;      // r10.xyz
#endif
    float  tc16 : TEXCOORD16;    // r10.w
    float4 tc18 : TEXCOORD18;    // r11.xyzw
#ifdef PED_MESH_VARIANT_5BD9
    float3 tan1 : TEXCOORD19;    // r12.xyz
#else
    float3 tan1 : TANGENT1;      // r12.xyz
#endif
    float  col1 : COLOR1;        // r12.w
};

[OutputTopology("triangle")]
[numthreads(128, 1, 1)]
void main(
    uint tid : SV_GroupIndex,
    uint3 groupId : SV_GroupID,
    out vertices VertexOut verts[128],
    out indices uint3 tris[128])
{
    const uint udZero = ud[4].y;
    const uint tab0         = ud[2u + udZero].x;
    const uint tab1         = ud[2u + udZero].y;
    const uint meshletParam = ud[3u + udZero].y;
    const uint gid          = groupId.x;

    uint meshletBase;
    ByteAddressBuffer meshletBuf = open_raw(tab1, 128u, meshletBase);
    uint2 meshHeader = meshletBuf.Load2(meshletBase);

    uint meshletIdx;
    [branch]
    if ((meshletParam & 0x10000000u) != 0u)
    {
        uint listSlot = min(meshletParam & 1023u, VIEW_TITLE_LIMIT);
        uint listIdx  = ((meshletParam >> 6u) & 2097136u) + gid;
        Buffer<float4> indBuf = ResourceDescriptorHeap[listSlot];
        meshletIdx = WaveReadLaneFirst(asuint(indBuf.Load(listIdx).x)) & 65535u;
    }
    else
    {
        uint meshletCount = meshHeader.x & 131071u;
        meshletIdx = (gid < meshletCount) ? gid : 0u;
    }

    uint2 mDesc = meshletBuf.Load2(raw_off_simple(meshletBase, (meshletIdx << 4u) | 12u));
    const uint vertCount = (mDesc.x & 127u) + 1u;
    const uint primCount = ((mDesc.x >> 7u) & 127u) + 1u;
    const uint dataBase  = ((meshHeader.x << 4u) & 2097136u) | 12u;

    SetMeshOutputCounts(vertCount, primCount);

    // Emit triangle indices first to release primitive registers before vertex shading.
    if (tid < primCount)
    {
        uint triStart  = ((mDesc.x << 1u) & 65536u) | (mDesc.y >> 16u);
        uint triByte   = dataBase + ((triStart + tid) << 2u);
        uint packedTri = meshletBuf.Load(raw_off_simple(meshletBase, triByte));
        uint3 tri = uint3(packedTri & 127u, (packedTri >> 7u) & 127u, (packedTri >> 14u) & 127u);
        bool oob = (tri.x >= vertCount) || (tri.y >= vertCount) || (tri.z >= vertCount);
        tris[tid] = oob ? uint3(0u, 0u, 0u) : tri;
    }

    if (tid >= vertCount)
    {
        return;
    }

    // Fetch 16-bit vertex index from the meshlet vertex index stream.
    uint vertStart  = ((mDesc.x << 2u) & 65536u) | (mDesc.y & 65535u);
    uint idxByteOff = dataBase + (meshHeader.y << 2u) + (vertStart << 1u) + (tid << 1u);
    uint idxWord    = meshletBuf.Load(raw_off_simple(meshletBase, idxByteOff & 0x7FFFFFFCu));
    uint vIdx       = ((idxByteOff & 2u) != 0u) ? (idxWord >> 16u) : (idxWord & 65535u);

    // Coalesce tab1+0 (drawBuf) and tab1+32 (instIdBuf) descriptor words into one Load2.
    uint2 tab1_0_32 = table_word2(tab1, 0u);
    uint drawBase;
    ByteAddressBuffer drawBuf = open_raw_word(tab1_0_32.x, drawBase);
    uint4 draw72        = drawBuf.Load4(drawBase + 72u);
    uint  decalSlotIdx  = draw72.x;
    uint  preSkinInfo   = draw72.w;

    // Open the selected pre-skinned vertex buffer ONCE (tab0 + 2688 vs tab0 + 1056).
    bool useBufB  = (preSkinInfo & 0x03000000u) != 0u;
    uint skinOff0 = (preSkinInfo << 4u) & 0x0FFFFFF0u;
    uint skinBase;
    ByteAddressBuffer skinBuf = open_raw(tab0, useBufB ? 2688u : 1056u, skinBase);

    bool fmtHi      = ((preSkinInfo >> 29u) & 1u) != 0u;
    bool fmtMid     = ((preSkinInfo >> 28u) & 1u) != 0u;
    bool hasPrevPos = ((preSkinInfo >> 30u) & 1u) != 0u;
    uint posStride  = fmtHi ? 12u : (fmtMid ? 4u : 8u);
    uint prevStride = hasPrevPos ? (posStride + 4u) : 0u;

    // Decode current pre-skinned position and check for culled/killed sentinel FIRST.
    uint curOff = skinOff0 + 32u + posStride * vIdx;
    float3 curPos;
    bool killed;
    [branch]
    if (fmtHi)
    {
        uint3 w = skinBuf.Load3(raw_off(skinBase, curOff));
        killed = (w.x & w.y & w.z) == 0xFFFFFFFFu;
        curPos = asfloat(w);
    }
    else if (fmtMid)
    {
        uint w = skinBuf.Load(raw_off(skinBase, curOff));
        killed = (w == 0xFFFFFFFFu);
        curPos = decode_skin_pos_10_10_10(w);
    }
    else
    {
        uint2 w = skinBuf.Load2(raw_off(skinBase, curOff));
        killed = (w.x & w.y) == 0xFFFFFFFFu;
        curPos = decode_skin_pos_24_24_16(w);
    }

    [branch]
    if (killed)
    {
        VertexOut deadV = (VertexOut)0;
        deadV.pos = float4(0.0f, 0.0f, -1.0f, 1.0f);
        verts[tid] = deadV;
        return;
    }

    // Coalesced fetch of pre-skinned packed normal/tangent (+0) and previous position (+4).
    uint skinVertCount = skinBuf.Load(raw_off_simple(skinBase, skinOff0));
    uint prevOff       = skinOff0 + 32u + posStride * skinVertCount + prevStride * vIdx;
    uint prevNTWord;
    float3 prevPos;
    [branch]
    if (fmtHi)
    {
        uint4 p = skinBuf.Load4(raw_off(skinBase, prevOff));
        prevNTWord = p.x;
        prevPos    = asfloat(p.yzw);
    }
    else if (fmtMid)
    {
        uint2 p = skinBuf.Load2(raw_off(skinBase, prevOff));
        prevNTWord = p.x;
        prevPos    = decode_skin_pos_10_10_10(p.y);
    }
    else
    {
        uint3 p = skinBuf.Load3(raw_off(skinBase, prevOff));
        prevNTWord = p.x;
        prevPos    = decode_skin_pos_24_24_16(p.yz);
    }

    float3 skinN, skinT;
    float  skinBSign;
    decode_packed_nt(prevNTWord, skinN, skinT, skinBSign);

    // Vertex buffer descriptors and quantization bounds from t_vb.
    uint4  vbDesc0  = t_vb.Load4(0u);
    uint4  vbDesc48 = t_vb.Load4(48u);
    float4 quantMin = t_vb.Load<float4>(96u);
    float4 quantScl = t_vb.Load<float4>(112u);
    uint   swizMode = asuint(quantMin.w);
    float  uvScale  = quantScl.w;

    // Decode bind-pose quantized local position (24-24-16 across 2 dwords).
    uint2 posRaw = t_vb.Load2(vb_attr_off(vbDesc0.x, vIdx));
    float decX   = mad(float(posRaw.x >> 8u),                                 quantScl.x, quantMin.x);
    float decY   = mad(float((posRaw.x & 255u) | ((posRaw.y & 65535u) << 8u)), quantScl.y, quantMin.y);
    float decZ   = mad(float(posRaw.y >> 16u),                                quantScl.z, quantMin.z);

    float3 localP;
    if (swizMode == 0u)
    {
        localP = float3(decZ, decY, decX);
    }
    else if (swizMode == 1u)
    {
        localP = float3(decY, decZ, decX);
    }
    else
    {
        localP = float3(decX, decY, decZ);
    }

    // Decode vertex colour 0 (attribute 1).
    uint colOff = vb_attr_off(vbDesc0.y, vIdx);
    float3 col0;
    [branch]
    if ((vbDesc0.y & 15u) == 6u)
    {
        uint c = t_vb.Load(colOff);
        col0 = float3(float(c & 255u), float((c >> 8u) & 255u), float((c >> 16u) & 255u)) * (1.0f / 255.0f);
    }
    else
    {
        col0 = t_vb.Load<float3>(colOff);
    }

    // Decode mask channels (maskA.w from vbDesc48.x, maskB.z from vbDesc48.y).
    float maskA_w = float(t_vb.Load(vb_attr_off(vbDesc48.x, vIdx)) >> 24u) * (1.0f / 255.0f);
    float maskB_z = float((t_vb.Load(vb_attr_off(vbDesc48.y, vIdx)) >> 16u) & 255u) * (1.0f / 255.0f);

    // Decode UVs.
    float2 uv0 = load_uv(vbDesc0.w,  vIdx, uvScale);
#ifndef PED_MESH_VARIANT_5BD9
    float2 uv1 = load_uv(t_vb.Load(16u), vIdx, uvScale);
#endif
    float2 uv2 = load_uv(vbDesc48.z, vIdx, uvScale);
    float2 uv3 = load_uv(vbDesc48.w, vIdx, uvScale);

    // Decode bind-pose normal/tangent (vbDesc0.z) and anisotropic tangent direction (t_vb[76 or 72]).
    float3 bindN, bindT;
    float  bindBSign;
    decode_packed_nt(t_vb.Load(vb_attr_off(vbDesc0.z, vIdx)), bindN, bindT, bindBSign);

#ifdef PED_MESH_VARIANT_5BD9
    uint anisoDesc = t_vb.Load(72u);
#else
    uint anisoDesc = t_vb.Load(76u);
#endif
    uint anisoWord = t_vb.Load(vb_attr_off(anisoDesc, vIdx));
    float4 anisoDir = float4(
        mad(float(anisoWord & 1023u),          2.0f / 1023.0f, -1.0f),
        mad(float((anisoWord >> 10u) & 1023u), 2.0f / 1023.0f, -1.0f),
        mad(float((anisoWord >> 20u) & 1023u), 2.0f / 1023.0f, -1.0f),
        mad(float(anisoWord >> 30u),           2.0f / 3.0f,    -1.0f));

    // Coalesce tab1+192 (velBuf) and tab1+224 (xformBuf) descriptor words into one Load2.
    uint2 tab1_192_224 = table_word2(tab1, 192u);
    uint xformBase;
    ByteAddressBuffer xformBuf = open_raw_word(tab1_192_224.y, xformBase);
    float3 curM0  = xformBuf.Load<float3>(xformBase +   0u);
    float3 curM1  = xformBuf.Load<float3>(xformBase +  16u);
    float3 curM2  = xformBuf.Load<float3>(xformBase +  32u);
    float3 curM3  = xformBuf.Load<float3>(xformBase +  48u);
    float3 prevM0 = xformBuf.Load<float3>(xformBase +  64u);
    float3 prevM1 = xformBuf.Load<float3>(xformBase +  80u);
    float3 prevM2 = xformBuf.Load<float3>(xformBase +  96u);
    float3 prevM3 = xformBuf.Load<float3>(xformBase + 112u);

    // Exact bit-invariant `SV_Position` path matching the depth-prepass mesh shader:
    // unfused `precise` multiply-adds in the exact console summation order
    // (svWorldPos: ((curM3 + curM2*z) + curM1*y) + curM0*x;
    //  clipPos:    vp3 + (vp2*z + (vp1*y + vp0*x))).
    precise float3 sw0 = curM0 * curPos.x;
    precise float3 sw1 = curM1 * curPos.y;
    precise float3 sw2 = curM2 * curPos.z;
    precise float3 swA = curM3 + sw2;
    precise float3 swB = sw1 + swA;
    precise float3 svWorldPos = sw0 + swB;

    float3 worldPos     = mad(curM2,  curPos.z,  mad(curM1,  curPos.y,  mad(curM0,  curPos.x,  curM3)));
    float3 prevWorldPos = mad(prevM2, prevPos.z, mad(prevM1, prevPos.y, mad(prevM0, prevPos.x, prevM3)));
    float3 worldN       = mad(curM2,  skinN.z,   mad(curM1,  skinN.y,   curM0 * skinN.x));
    float3 worldT       = mad(curM2,  skinT.z,   mad(curM1,  skinT.y,   curM0 * skinT.x));
    float3 worldB       = cross_mad(worldT, worldN) * skinBSign;

    // Reconstruct world-space anisotropic tangent frame from bind-pose tangent projection.
    float3 bindB  = cross_mad(bindT, bindN) * bindBSign;
    float  tDot   = dot(anisoDir.xyz, bindT);
    float  bDot   = dot(anisoDir.xyz, bindB);
    float3 tAniso = normalize(mad(bDot, worldB, tDot * worldT));
    float3 bAniso = cross_mad(tAniso, worldN) * anisoDir.w;

    // Camera view-projection and previous view-projection (tab1 + 320), velocity scale (tab1 + 192).
    uint camBase;
    ByteAddressBuffer camBuf = open_cbv(tab1, 320u, camBase);
    float4 vp0  = camBuf.Load<float4>(camBase + 352u);
    float4 vp1  = camBuf.Load<float4>(camBase + 368u);
    float4 vp2  = camBuf.Load<float4>(camBase + 384u);
    float4 vp3  = camBuf.Load<float4>(camBase + 400u);
    float4 pvp0 = camBuf.Load<float4>(camBase + 416u);
    float4 pvp1 = camBuf.Load<float4>(camBase + 432u);
    float4 pvp2 = camBuf.Load<float4>(camBase + 448u);
    float4 pvp3 = camBuf.Load<float4>(camBase + 464u);

    precise float4 cp0 = vp0 * svWorldPos.x;
    precise float4 cp1 = vp1 * svWorldPos.y;
    precise float4 cp2 = vp2 * svWorldPos.z;
    precise float4 cpA = cp1 + cp0;
    precise float4 cpB = cp2 + cpA;
    precise float4 clipPos = vp3 + cpB;
    float3 prevClipXYW = mad(pvp2.xyw, prevWorldPos.z, mad(pvp1.xyw, prevWorldPos.y, mad(pvp0.xyw, prevWorldPos.x, pvp3.xyw)));

    uint velBase;
    ByteAddressBuffer velBuf = open_raw_word(tab1_192_224.x, velBase);
    float2 velScale = velBuf.Load<float2>(velBase + 68u);

    // Instance metadata -> ped index and decal map row index.
    uint instIdBase;
    ByteAddressBuffer instIdBuf = open_raw_word(tab1_0_32.y, instIdBase);
    uint instIdx = instIdBuf.Load(instIdBase + 20u);
    uint instOff = instIdx * 48u;

    uint instMetaBase;
    ByteAddressBuffer instMetaBuf = open_raw(tab0, 2848u, instMetaBase);
    uint decalBaseIdx = instMetaBuf.Load(raw_off(instMetaBase, instOff +  4u)) & 65535u;
    uint pedIdx       = instMetaBuf.Load(raw_off(instMetaBase, instOff + 28u)) >> 16u;

    // Ped state wetness, sweat/wrinkle, and secondary height mask (tab0 + 32, stride 416).
    uint pedBase;
    ByteAddressBuffer pedBuf = open_raw(tab0, 32u, pedBase);
    uint   pedOff = pedIdx * 416u;
    float4 ped0   = pedBuf.Load<float4>(raw_off_simple(pedBase, pedOff));
    uint   ped16  = pedBuf.Load(raw_off_simple(pedBase, pedOff + 16u));
    float  ped76  = pedBuf.Load<float>(raw_off_simple(pedBase, pedOff +  76u));
    float  ped108 = pedBuf.Load<float>(raw_off_simple(pedBase, pedOff + 108u));
    uint4  ped352_364 = pedBuf.Load4(raw_off_simple(pedBase, pedOff + 352u));
    float  ped352 = asfloat(ped352_364.x);
    uint   ped364 = ped352_364.w;
    float  ped400 = pedBuf.Load<float>(raw_off_simple(pedBase, pedOff + 400u));

    float invRange = 1.0f / ped76;
    float h0       = (ped0.w >= 0.0f) ? localP.z : 0.0f;
    float tLow0    = saturate((h0 - ped0.x) * invRange);
    float tHi0     = saturate(mad(-(h0 - ped0.y), invRange, 1.0f));
    float wet0     = mad(tLow0, ped0.w - ped0.z, ped0.z) * tHi0;
    float wetAbs   = abs(max(ped400, wet0));

    float tc7 = 0.0f;
    float tc8 = 0.0f;
    [branch]
    if ((ped364 & 32u) != 0u)
    {
        float ped256 = pedBuf.Load<float>(raw_off_simple(pedBase, pedOff + 256u));
        float sA = saturate(ped256 * saturate((col0.x - 0.25f)    * 1.4545455f));
        float sB = saturate(ped256 * saturate((col0.x - 0.03125f) * 4.57142878f));
        tc7 = saturate(mad(-ped352, wetAbs, sA));
        tc8 = saturate(mad(-ped352, wetAbs, sB));
    }

    // Global rain/wetness modulation (tab0 + 1760).
    uint envBase;
    ByteAddressBuffer envBuf = open_raw(tab0, 1760u, envBase);
    float2 env1452  = envBuf.Load<float2>(envBase + 1452u);
    float  env1484  = envBuf.Load<float>(envBase + 1484u);
    float  rainMask = saturate(mad(env1452.x, ped108, env1452.y));
    float  maskFac  = mad(env1484, 1.0f - maskA_w, maskA_w);
    float  tc0_z    = max(wetAbs, maskFac * rainMask);
    float  tc0_w    = max(wetAbs, rainMask);

    // Secondary packed height wetness (ped16 bytes: b0, b1 in [0,255], tLow1/tHi1 in [0,1]).
    float b0    = float(ped16 & 255u);
    float b1    = float((ped16 >>  8u) & 255u);
    float b2    = float((ped16 >> 16u) & 255u);
    float b3    = float(ped16 >> 24u);
    float p2    = mad(-2.0f / 255.0f, b2, 1.0f);
    float p3    = mad(-2.0f / 255.0f, b3, 1.0f);
    float tLow1 = saturate((p2 + localP.z) * invRange);
    float tHi1  = saturate(mad(-(p3 + localP.z), invRange, 1.0f));
    float w1    = mad(tLow1, b1 - b0, b0);
    float tc3_w = (w1 * (1.0f / 255.0f)) * tHi1;

    // Decal index lookup with single deduplicated fallback (tab0 + 2624, fallback tab1 + 416).
    uint decalMapBase;
    ByteAddressBuffer decalMapBuf = open_raw(tab0, 2624u, decalMapBase);
    uint mapRowBase = decalBaseIdx << 8u;
    int  decalIdx   = asint(decalMapBuf.Load(raw_off(decalMapBase, mapRowBase + (decalSlotIdx << 2u))));
    [branch]
    if (decalIdx < 0)
    {
        uint fbBase;
        ByteAddressBuffer fbBuf = open_cbv(tab1, 416u, fbBase);
        uint fbSlot = (fbBuf.Load(fbBase + 8u) >> 16u) & 255u;
        [branch]
        if (fbSlot != 255u)
        {
            decalIdx = asint(decalMapBuf.Load(raw_off_simple(decalMapBase, mapRowBase + (fbSlot << 2u))));
        }
        decalIdx = WaveReadLaneFirst(decalIdx);
    }

    float2 decalUV0 = float2(0.0f, 0.0f);
    float2 decalUV1 = float2(0.0f, 0.0f);
    [branch]
    if (decalIdx >= 0)
    {
        uint decalBase;
        ByteAddressBuffer decalBuf = open_raw(tab0, 768u, decalBase);
        uint entry0 = uint(decalIdx) * 100u;
        uint entry1 = entry0 + 100u;

        uint3 hdr0 = decalBuf.Load3(raw_off(decalBase, entry0));
        uint3 hdr1 = decalBuf.Load3(raw_off(decalBase, entry1));
        bool act0  = (hdr0.x | hdr0.z) != 0u;
        bool act1  = (hdr1.x | hdr1.z) != 0u;

#ifdef PED_MESH_VARIANT_5BD9
        uint uvChan0 = act0 ? ((decalBuf.Load(raw_off(decalBase, entry0 + 96u)) >> 16u) & 255u) : 0u;
        uint uvChan1 = act1 ? ((decalBuf.Load(raw_off(decalBase, entry1 + 96u)) >> 16u) & 255u) : 0u;

        // Load UV1 at most once, only if an active decal selects it.
        float2 uv1 = uv0;
        [branch]
        if ((act0 && (uvChan0 != 0u)) || (act1 && (uvChan1 == 1u)))
        {
            uv1 = load_uv(t_vb.Load(16u), vIdx, uvScale);
        }

        [branch]
        if (act0)
        {
            float2 src0 = (uvChan0 != 0u) ? uv1 : uv0;
            decalUV0 = apply_decal_xform(decalBuf, decalBase, entry0, src0);
        }
        [branch]
        if (act1)
        {
            float2 src1 = (uvChan1 == 2u) ? uv2 : ((uvChan1 == 1u) ? uv1 : uv0);
            decalUV1 = apply_decal_xform(decalBuf, decalBase, entry1, src1);
        }
#else
        [branch]
        if (act0)
        {
            decalUV0 = apply_decal_xform(decalBuf, decalBase, entry0, uv0);
        }
        [branch]
        if (act1)
        {
            decalUV1 = apply_decal_xform(decalBuf, decalBase, entry1, uv0);
        }
#endif
    }

    VertexOut v;
    v.pos  = clipPos;
    v.tc0  = float4(uv0, tc0_z, tc0_w);
    v.tc1  = float4(worldN, 0.0f);
    v.tc2  = float4(decalUV0, decalUV1);
    v.tc3  = float4(1.0f, col0.y, col0.z, tc3_w);
    v.tc4  = worldPos;
    v.tc7  = tc7;
    v.tc5  = worldT;
    v.tc8  = tc8;
    v.tc6  = worldB;
    v.tc14 = velScale.x * (0.5f * prevClipXYW.x);
    v.tc11 = float4(uv2, uv3);
    v.tc12 = localP;
    v.tc15 = velScale.y * (-0.5f * prevClipXYW.y);
    v.tan0 = tAniso;
    v.tc16 = prevClipXYW.z;
#ifdef PED_MESH_VARIANT_5BD9
    v.tc18 = float4(0.0f, 0.0f, uv3);
#else
    v.tc18 = float4(0.0f, 0.0f, uv1);
#endif
    v.tan1 = bAniso;
    v.col1 = 1.0f - maskB_z;
    verts[tid] = v;
}
