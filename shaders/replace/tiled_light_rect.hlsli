// Shared zero-GS vertex implementation for the 4 identical tiled-lighting TOPO(19)
// vertex shaders:
// - 25ebc92075b62822 (60 pipelines)
// - 1d7b30217b395cd8 (60 pipelines)
// - 72c739b61097456d (60 pipelines)
// - 23f70fe3863757dc (60 pipelines)
//
// Zero-GS rectangle expansion:
// - On console, the title draws 3 vertices per tile under TOPO(19) (RECTANGLES) with
//   cb5.vertsPerTile == 3 and relies on hardware rectangle completion.
// - On PC, `pipeline/host.rs` omits `rect_list_gs` and `draw.rs` / `indirect.rs` expand
//   each 3-vertex rectangle into 6 triangle-list vertices (2 CCW triangles covering
//   [tileX, tileX + 1] x [tileY, tileY + 1]).
// - Culled tiles emit quiet NaN (asfloat(0xFFFFFFFFu)) in SV_Position.xy, matching the
//   console shader's hardware primitive cull (`v_mov_b32 v10, -1`) without running a GS.
// - Also collapses the duplicated t87 branch into a single path and skips loading t87
//   uniformly when mode == 0.
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (12 dwords):
//     ud[2].x = slot 0 table (A)
//     ud[2].y = slot 1 table (B)
//     ud[2].z = slot 2 root constant 0 (materialClassId)
//     ud[2].w = slot 2 root constant 1 (mode: 0 = always, 1 = t87 > 0, 2 = t87 == 0)
// - t252, space1: descriptor table slot lists
// - ISG1: SV_VertexID (no VB inputs)
// - OSG1: SV_Position (reg 0, xyzw, noperspective)

cbuffer UserData : register(b0, space0)
{
    // Row 3 .w (dword 15): the dword the host sets to 0 on NVIDIA (USER_ZERO, LarpCity
    // #2811), where the NVIDIA translation of this program has it. Every other row is read at itself
    // plus that zero, as the translation does: the driver returns stale root constants for some reads
    // at a row the code names (black objects, flicker, tree models swapping: #109, #31, #63).
    uint4 ud[4];
};

ByteAddressBuffer t_tables : register(t252, space1);

static const uint HEAP_VIEW_SLOT = 606783u;
static const uint NULL_VIEW_SLOT = 999999u;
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

// Two CCW triangles (in NDC, where y decreases downward) covering [0, 1] x [0, 1]:
// Tri 0: (0,0) -> (0,1) -> (1,0)
// Tri 1: (1,0) -> (0,1) -> (1,1)
static const float2 TILE_CORNERS[6] = {
    float2(0.0f, 0.0f),
    float2(0.0f, 1.0f),
    float2(1.0f, 0.0f),
    float2(1.0f, 0.0f),
    float2(0.0f, 1.0f),
    float2(1.0f, 1.0f),
};

float4 main(uint vid : SV_VertexID) : SV_Position
{
    const uint udZero = ud[3].w;
    const uint tabA     = ud[2u + udZero].x;
    const uint tabB     = ud[2u + udZero].y;
    const uint matClass = ud[2u + udZero].z;
    const uint mode     = ud[2u + udZero].w;

    // Constant buffer b5 at table A + 0x1640 (dword 1424).
    uint cb5Base;
    ByteAddressBuffer cb5 = open_cbv(tabA, 5696u, cb5Base);
    uint4 hdr = cb5.Load4(min(cb5Base, RAW_MAX_OFFSET));
    const float invTileCols = asfloat(hdr.x);
    const float invTileRows = asfloat(hdr.y);
    const uint  cbVpt       = hdr.z;
    const uint  numTilesX   = cb5.Load(min(cb5Base + 16u, RAW_MAX_OFFSET));

    // Material depth encoding: matClass / 65535.0f (0x37800080).
    const float z = float(matClass) * asfloat(0x37800080u);
    const float nanVal = asfloat(0xFFFFFFFFu);

    [branch]
    if (cbVpt == 0u || numTilesX == 0u)
    {
        return float4(nanVal, nanVal, z, 1.0f);
    }

    // Host expands 3-vertex TOPO(19) rectangles into 6 triangle-list vertices per tile.
    uint tileIdx;
    uint localVert;
    [branch]
    if (cbVpt == 3u)
    {
        tileIdx = vid / 6u;
        localVert = vid - tileIdx * 6u;
    }
    else
    {
        tileIdx = vid / cbVpt;
        localVert = vid - tileIdx * cbVpt;
    }

    const uint tileY = tileIdx / numTilesX;
    const uint tileX = tileIdx - tileY * numTilesX;
    const int3 coord = int3(tileX, tileY, 0);

    // Primary material bitmask (t85 at table B + 0x0e0, bit matClass % 30).
    const uint groupIdx = matClass / 30u;
    const uint bitInGroup = matClass - groupIdx * 30u;
    const uint mask85 = 1u << bitInGroup;

    Texture2D<float4> tex85 = ResourceDescriptorHeap[min(table_word(tabB, 224u), NULL_VIEW_SLOT)];
    const uint m85 = asuint(tex85.Load(coord).x);

    [branch]
    if ((m85 & mask85) == 0u)
    {
        return float4(nanVal, nanVal, z, 1.0f);
    }

    // Secondary group bitmask (t86 at table B + 0x0c0, bit (matClass / 30) & 31).
    // When that bit is 0 AND (cb5[+0x3c] & 2) != 0, cull the tile.
    Texture2D<float4> tex86 = ResourceDescriptorHeap[min(table_word(tabB, 192u), NULL_VIEW_SLOT)];
    const uint m86 = asuint(tex86.Load(coord).x);
    const uint mask86 = 1u << (groupIdx & 31u);

    if ((m86 & mask86) == 0u)
    {
        const uint cbFlags = cb5.Load(min(cb5Base + 60u, RAW_MAX_OFFSET));
        if ((cbFlags & 2u) != 0u)
        {
            return float4(nanVal, nanVal, z, 1.0f);
        }
    }

    // Optional tertiary float test (t87 at table B + 0x100):
    // mode == 0: always pass (skip texture load uniformly)
    // mode == 1: pass if t87 > 0.0
    // mode == 2: pass if t87 == 0.0
    // other:     always cull
    [branch]
    if (mode != 0u)
    {
        if (mode == 1u || mode == 2u)
        {
            Texture2D<float4> tex87 = ResourceDescriptorHeap[min(table_word(tabB, 256u), NULL_VIEW_SLOT)];
            const float v87 = tex87.Load(coord).x;
            const bool pass = (mode == 1u) ? (v87 > 0.0f) : (v87 == 0.0f);
            if (!pass)
            {
                return float4(nanVal, nanVal, z, 1.0f);
            }
        }
        else
        {
            return float4(nanVal, nanVal, z, 1.0f);
        }
    }

    const float2 corner = TILE_CORNERS[min(localVert, 5u)];
    const float2 p = float2(float(tileX), float(tileY)) + corner;
    const float ndcX = mad(invTileCols + invTileCols, p.x, -1.0f);
    const float ndcY = mad(-(invTileRows + invTileRows), p.y, 1.0f);
    return float4(ndcX, ndcY, z, 1.0f);
}
