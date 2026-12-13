// b7a81f5b96f4ca93, mesh: standard deferred-PBR meshlet shader (paired with 43e24028 pixel shader).
// Runs up to 84.5x/frame (0.201 ms in heavy swamp scenes).
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (16 dwords):
//     ud[2].x = tab0, ud[2].y = tab1, ud[2].z = tab2,
//     ud[3].y = meshletParam (bit 28: indirect meshlet list), ud[3].z = drawConstOff
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
// - t3,   space1: vertex buffer raw SRV
// - ResourceDescriptorHeap: raw SRVs, Texture1D<float4> colour LUT, Buffer<float4> indirect list
//
// Optimizations vs translated DXIL (1,396 lines -> ~420 lines):
// - Emits exact SetMeshOutputCounts(vertCount, primCount) instead of fixed (128, 128) + 128 dummy tris.
// - Emits triangle indices early to release primitive registers before vertex decode & transforms.
// - Collapses 45-line GCN resinfo shuffle into native Texture1D.GetDimensions() + 4 bit ops.
// - Eliminates redundant f32->f16->pack->unpack->f32 round-trips on normal/tangent vertex outputs.
// - Merges duplicate branches on packedNT sign bit and UV matrix flag; vectorizes matrix & LUT loads.
// - Replaces GCN software sin/cos range reduction with native sincos().

cbuffer UserData : register(b0, space0)
{
    // Row 4 .y (dword 17): the dword the host sets to 0 on NVIDIA (USER_ZERO, LarpCity #2811), where
    // the NVIDIA translation of this program has it; every other row is read at itself plus it.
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

ByteAddressBuffer open_raw(uint table_base, uint byte_off, out uint base_off)
{
    uint w = table_word(table_base, byte_off);
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2u);
    uint slot = min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
    return ResourceDescriptorHeap[slot];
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

float3 oct_decode_norm(float ox, float oy)
{
    float oz = 1.0f - abs(ox) - abs(oy);
    float t = saturate(-oz);
    float nx = ox + ((ox >= 0.0f) ? -t : t);
    float ny = oy + ((oy >= 0.0f) ? -t : t);
    return normalize(float3(nx, ny, oz));
}

struct VertexOut
{
    float4 pos  : SV_Position;
    float4 col1 : COLOR1;
    float2 uv0  : TEXCOORD0;
    float  tc9  : TEXCOORD9;
    float3 tc1  : TEXCOORD1;
    float4 tc4  : TEXCOORD4;
    float3 tc3  : TEXCOORD3;
    float4 tc10 : TEXCOORD10;
};

[OutputTopology("triangle")]
[numthreads(128, 1, 1)]
void main(
    uint tid : SV_GroupIndex,
    uint3 groupId : SV_GroupID,
    out vertices VertexOut verts[128],
    out indices uint3 tris[128])
{
    const uint udZero       = ud[4].y;
    const uint tab0         = ud[2u + udZero].x;
    const uint tab1         = ud[2u + udZero].y;
    const uint tab2         = ud[2u + udZero].z;
    const uint meshletParam = ud[3u + udZero].y;
    const uint drawConstOff = ud[3u + udZero].z;
    const uint gid          = groupId.x;

    uint meshletBase;
    ByteAddressBuffer meshletBuf = open_raw(tab1, 64u, meshletBase);
    uint2 meshHeader = meshletBuf.Load2(meshletBase);

    uint meshletIdx;
    [branch]
    if ((meshletParam & 0x10000000u) != 0u)
    {
        uint listSlot = min(meshletParam & 1023u, VIEW_TITLE_LIMIT);
        uint listIdx = ((meshletParam >> 6u) & 2097136u) + gid;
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
        uint triStart = ((mDesc.x << 1u) & 65536u) | (mDesc.y >> 16u);
        uint triByte  = dataBase + ((triStart + tid) << 2u);
        uint packedTri = meshletBuf.Load(raw_off_simple(meshletBase, triByte));
        uint3 tri = uint3(packedTri & 127u, (packedTri >> 7u) & 127u, (packedTri >> 14u) & 127u);
        bool oob = (tri.x >= vertCount) || (tri.y >= vertCount) || (tri.z >= vertCount);
        tris[tid] = oob ? uint3(0u, 0u, 0u) : tri;
    }

    if (tid >= vertCount)
    {
        return;
    }

    // Fetch 16-bit vertex index for this thread from the meshlet index stream.
    uint vertStart = ((mDesc.x << 2u) & 65536u) | (mDesc.y & 65535u);
    uint idxByteOff = dataBase + (meshHeader.y << 2u) + (vertStart << 1u) + (tid << 1u);
    uint idxWord = meshletBuf.Load(raw_off_simple(meshletBase, idxByteOff & 0x7FFFFFFCu));
    uint vIdx = ((idxByteOff & 2u) != 0u) ? (idxWord >> 16u) : (idxWord & 65535u);

    // Vertex stream descriptors and quantization bounds from t_vb.
    uint4  vbDesc   = t_vb.Load4(0u);
    float4 quantMin = asfloat(t_vb.Load4(96u));
    float4 quantScl = asfloat(t_vb.Load4(112u));
    uint   swizMode = asuint(quantMin.w);

    // Decode quantized position (24-bit X, 24-bit Y, 16-bit Z across 2 dwords).
    uint posStride = (vbDesc.x >> 3u) & 60u;
    uint posBase   = (vbDesc.x >> 7u) & 33554428u;
    uint2 posRaw   = t_vb.Load2(posStride * vIdx + posBase);
    float decX = mad(float(posRaw.x >> 8u),                                 quantScl.x, quantMin.x);
    float decY = mad(float((posRaw.x & 255u) | ((posRaw.y & 65535u) << 8u)), quantScl.y, quantMin.y);
    float decZ = mad(float(posRaw.y >> 16u),                                quantScl.z, quantMin.z);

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

    // Decode colour-LUT index channel (vertex attribute 1).
    uint colStride = (vbDesc.y >> 3u) & 60u;
    uint colBase   = (vbDesc.y >> 7u) & 33554428u;
    uint colOff    = colStride * vIdx + colBase;
    float colChan;
    [branch]
    if ((vbDesc.y & 15u) == 6u)
    {
        uint cWord = t_vb.Load(colOff);
        colChan = float((cWord >> 16u) & 255u) * (1.0f / 255.0f);
    }
    else
    {
        colChan = asfloat(t_vb.Load(colOff + 8u));
    }

    // Decode UV0 (vertex attribute 3).
    uint uvStride = (vbDesc.w >> 3u) & 60u;
    uint uvBase   = (vbDesc.w >> 7u) & 33554428u;
    uint uvOff    = uvStride * vIdx + uvBase;
    float2 rawUV;
    [branch]
    if ((vbDesc.w & 15u) == 2u)
    {
        rawUV = asfloat(t_vb.Load2(uvOff));
    }
    else
    {
        uint uvPacked = t_vb.Load(uvOff);
        int su = int(uvPacked << 16u) >> 16;
        int sv = int(uvPacked) >> 16;
        float fu = max(float(su) * (1.0f / 32767.0f), -1.0f);
        float fv = max(float(sv) * (1.0f / 32767.0f), -1.0f);
        rawUV = float2(fu, fv) * quantScl.w;
    }

    // Decode packed normal + tangent (vertex attribute 2).
    uint ntStride = (vbDesc.z >> 3u) & 60u;
    uint ntBase   = (vbDesc.z >> 7u) & 33554428u;
    uint packedNT = t_vb.Load(ntStride * vIdx + ntBase);

    float3 localN;
    float3 localT;
    [branch]
    if ((packedNT & 0x80000000u) != 0u)
    {
        float ox = mad(2.0f / 1023.0f, float(packedNT & 1023u), -1.0f);
        float oy = mad(2.0f / 1023.0f, float((packedNT >> 10u) & 1023u), -1.0f);
        localN = oct_decode_norm(ox, oy);

        float angle = mad(float((packedNT >> 20u) & 1023u), 0.0061419215f, -3.14159274f);
        float sinA, cosA;
        sincos(angle, sinA, cosA);

        float s = (localN.z >= 0.0f) ? 1.0f : -1.0f;
        float a = 1.0f / (localN.z + s);
        float sNx = s * localN.x;
        float aNxNy = a * localN.x * localN.y;
        float b1x = mad(a * localN.x, sNx, -1.0f);
        float b1y = s * aNxNy;
        float b2y = mad(a * localN.y, localN.y, -s);

        localT = float3(
            mad(b1x, cosA, -(aNxNy * sinA)),
            mad(b1y, cosA, -(b2y * sinA)),
            mad(sNx, cosA, -(localN.y * sinA)));
    }
    else
    {
        float ox = mad(2.0f / 255.0f, float(packedNT & 255u), -1.0f);
        float oy = mad(2.0f / 255.0f, float((packedNT >> 8u) & 255u), -1.0f);
        localN = oct_decode_norm(ox, oy);

        float tx = mad(2.0f / 127.0f, float((packedNT >> 16u) & 127u), -1.0f);
        float ty = mad(2.0f / 127.0f, float((packedNT >> 23u) & 127u), -1.0f);
        localT = oct_decode_norm(tx, ty);
    }

    float tangentSign = (((packedNT >> 30u) & 1u) != 0u) ? -1.0f : 1.0f;
    float3 safeN = (dot(localN, localN) < 0.1f) ? float3(0.0f, 0.0f, 1.0f) : localN;

    // Uniform material/instance metadata loads.
    uint lutSlotBase;
    ByteAddressBuffer lutSlotBuf = open_raw(tab0, 2752u, lutSlotBase);
    uint lutSlot = lutSlotBuf.Load(raw_off(lutSlotBase, drawConstOff + 8u)) & 0x07ffffffu;

    uint instIdBase;
    ByteAddressBuffer instIdBuf = open_raw(tab1, 32u, instIdBase);
    uint instIdx = instIdBuf.Load(instIdBase + 20u);

    uint instMetaBase;
    ByteAddressBuffer instMetaBuf = open_raw(tab0, 2848u, instMetaBase);
    uint2 instMeta = instMetaBuf.Load2(raw_off(instMetaBase, instIdx * 48u));
    uint matPaletteIdx = instMeta.x & 65535u;
    uint uvMatGroup    = instMeta.y >> 16u;

    uint matParamBase;
    ByteAddressBuffer matParamBuf = open_cbv(tab2, 0u, matParamBase);
    float4 matParam = asfloat(matParamBuf.Load4(matParamBase));

    uint palIdxBase;
    ByteAddressBuffer palIdxBuf = open_raw(tab0, 2336u, palIdxBase);
    float palRowF = asfloat(palIdxBuf.Load(raw_off_simple(palIdxBase, matPaletteIdx << 3u)));
    float rowChoice = (palRowF < 0.0f) ? matParam.x : palRowF;

    // Sample 1D colour LUT using native GetDimensions (replaces 45-op GCN resinfo shuffle).
    Texture1D<float4> colLut = ResourceDescriptorHeap[min(lutSlot, VIEW_TITLE_LIMIT)];
    uint lutW = 0u;
    colLut.GetDimensions(lutW);
    uint wMod8     = lutW & 7u;
    uint rowStride = 256u >> wMod8;
    uint numRows   = lutW >> (8u - wMod8);
    uint rowIdx    = min(uint(rowChoice), numRows - 1u);
    uint colIdx    = uint(mad(255.0f, colChan, 0.5f));
    float4 outCol1 = colLut.Load(int2(int(rowIdx * rowStride + colIdx), 0));

    // Load current and previous 4x4 world matrices (tab1 + 128).
    uint worldBase;
    ByteAddressBuffer worldBuf = open_raw(tab1, 128u, worldBase);
    float4 curM0  = asfloat(worldBuf.Load4(worldBase +   0u));
    float4 curM1  = asfloat(worldBuf.Load4(worldBase +  16u));
    float4 curM2  = asfloat(worldBuf.Load4(worldBase +  32u));
    float4 curM3  = asfloat(worldBuf.Load4(worldBase +  48u));
    float4 prevM0 = asfloat(worldBuf.Load4(worldBase +  64u));
    float4 prevM1 = asfloat(worldBuf.Load4(worldBase +  80u));
    float4 prevM2 = asfloat(worldBuf.Load4(worldBase +  96u));
    float4 prevM3 = asfloat(worldBuf.Load4(worldBase + 112u));

    float scaleLen = length(curM0.xyz);

    float4 worldPos = curM0 * localP.x + curM1 * localP.y + curM2 * localP.z + curM3;
    float3 worldN   = normalize(curM0.xyz * safeN.x + curM1.xyz * safeN.y + curM2.xyz * safeN.z);
    float3 worldT   = curM0.xyz * localT.x + curM1.xyz * localT.y + curM2.xyz * localT.z;
    float4 prevWPos = prevM0 * localP.x + prevM1 * localP.y + prevM2 * localP.z + prevM3;

    // Camera view-projection and previous view-projection matrices (tab1 + 160).
    uint camBase;
    ByteAddressBuffer camBuf = open_cbv(tab1, 160u, camBase);
    float4 vp0  = asfloat(camBuf.Load4(camBase + 352u));
    float4 vp1  = asfloat(camBuf.Load4(camBase + 368u));
    float4 vp2  = asfloat(camBuf.Load4(camBase + 384u));
    float4 vp3  = asfloat(camBuf.Load4(camBase + 400u));
    float4 pvp0 = asfloat(camBuf.Load4(camBase + 416u));
    float4 pvp1 = asfloat(camBuf.Load4(camBase + 432u));
    float4 pvp2 = asfloat(camBuf.Load4(camBase + 448u));
    float4 pvp3 = asfloat(camBuf.Load4(camBase + 464u));

    float4 clipPos  = vp0 * worldPos.x + vp1 * worldPos.y + vp2 * worldPos.z + vp3 * worldPos.w;
    float4 prevClip = pvp0 * prevWPos.x + pvp1 * prevWPos.y + pvp2 * prevWPos.z + pvp3 * prevWPos.w;

    // Screen-space velocity scale (tab1 + 96, +68).
    uint velBase;
    ByteAddressBuffer velBuf = open_raw(tab1, 96u, velBase);
    float2 velScale = asfloat(velBuf.Load2(velBase + 68u));

    // Optional UV affine transform (single branch instead of two).
    float2 outUV = rawUV;
    [branch]
    if (!(matParam.z < 0.0f))
    {
        uint uvMatBase;
        ByteAddressBuffer uvMatBuf = open_raw(tab0, 1536u, uvMatBase);
        uint uvMatOff = uvMatGroup * 96u + uint(matParam.z) * 12u;
        float3 ux = asfloat(uvMatBuf.Load3(raw_off(uvMatBase, uvMatOff)));
        float3 uy = asfloat(uvMatBuf.Load3(raw_off(uvMatBase, uvMatOff + 48u)));
        outUV = float2(
            mad(ux.x, rawUV.x, mad(ux.y, rawUV.y, ux.z)),
            mad(uy.x, rawUV.x, mad(uy.y, rawUV.y, uy.z)));
    }

    VertexOut v;
    v.pos  = clipPos;
    v.col1 = outCol1;
    v.uv0  = outUV;
    v.tc9  = scaleLen;
    v.tc1  = worldN;
    v.tc4  = float4(worldT, tangentSign);
    v.tc3  = worldPos.xyz;
    v.tc10 = float4(prevClip.x * 0.5f * velScale.x, prevClip.y * -0.5f * velScale.y, prevClip.z, prevClip.w);
    verts[tid] = v;
}
