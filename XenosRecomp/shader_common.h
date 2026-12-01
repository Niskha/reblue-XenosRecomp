#ifndef SHADER_COMMON_H_INCLUDED
#define SHADER_COMMON_H_INCLUDED

#define SPEC_CONSTANT_R11G11B10_NORMAL  (1 << 0)
#define SPEC_CONSTANT_ALPHA_TEST        (1 << 1)

#ifdef UNLEASHED_RECOMP
    #define SPEC_CONSTANT_BICUBIC_GI_FILTER (1 << 2)
    #define SPEC_CONSTANT_ALPHA_TO_COVERAGE (1 << 3)
    #define SPEC_CONSTANT_REVERSE_Z         (1 << 4)
#endif

// SPIR-V vertex input locations, shared with reblue's host input-layout
// builder. A semantic missing here gets no location from the emitter.
#define REBLUE_VERTEX_INPUT_LOCATIONS(X) \
    X(Position,  0,  0) \
    X(Position,  1,  1) \
    X(Position,  2,  2) \
    X(Position,  3,  3) \
    X(Position,  4,  4) \
    X(Normal,    0,  5) \
    X(Tangent,   0,  6) \
    X(TexCoord,  0,  7) \
    X(TexCoord,  1,  8) \
    X(TexCoord,  2,  9) \
    X(Color,     0, 10)

// SPEC_CONSTANTS_ONLY keeps the HLSL below out of host C++ TUs, which IntelliSense would otherwise parse.
#if (!defined(__cplusplus) || defined(__INTELLISENSE__)) && !defined(SHADER_COMMON_SPEC_CONSTANTS_ONLY)

#define FLT_MIN asfloat(0xff7fffff)
#define FLT_MAX asfloat(0x7f7fffff)

#if defined(__spirv__) && !defined(__WEBGPU__)

struct PushConstants
{
    uint64_t VertexShaderConstants;
    uint64_t PixelShaderConstants;
    uint64_t SharedConstants;
};

[[vk::push_constant]] ConstantBuffer<PushConstants> g_PushConstants;

#ifdef REBLUE_RECOMP
// 256-bit boolean register file (BD bool addresses reach ~158), then per-usage 16-bit-pair swap masks.
#define g_Booleans(i)              vk::RawBufferLoad<uint>(g_PushConstants.SharedConstants + 256 + (i)*4)
#define g_SwappedTexcoords         vk::RawBufferLoad<uint>(g_PushConstants.SharedConstants + 288)
#define g_HalfPixelOffset          vk::RawBufferLoad<float2>(g_PushConstants.SharedConstants + 292)
#define g_AlphaThreshold           vk::RawBufferLoad<float>(g_PushConstants.SharedConstants + 300)
#define g_SwappedNormals           vk::RawBufferLoad<uint>(g_PushConstants.SharedConstants + 304)
#define g_SwappedBinormals         vk::RawBufferLoad<uint>(g_PushConstants.SharedConstants + 308)
#define g_SwappedTangents          vk::RawBufferLoad<uint>(g_PushConstants.SharedConstants + 312)
#define g_SwappedBlendWeights      vk::RawBufferLoad<uint>(g_PushConstants.SharedConstants + 316)
#define g_SwappedPositions         vk::RawBufferLoad<uint>(g_PushConstants.SharedConstants + 320)
#define g_SintTexcoords            vk::RawBufferLoad<uint>(g_PushConstants.SharedConstants + 324)
#define g_ShadowPcfScale           vk::RawBufferLoad<float>(g_PushConstants.SharedConstants + 328)
#define g_PixelScaleInv            vk::RawBufferLoad<float2>(g_PushConstants.SharedConstants + 344)
#define g_ScaledFetchSlots         vk::RawBufferLoad<uint>(g_PushConstants.SharedConstants + 352)
#define g_FetchScale               vk::RawBufferLoad<float2>(g_PushConstants.SharedConstants + 356)
#else
#define g_Booleans                 vk::RawBufferLoad<uint>(g_PushConstants.SharedConstants + 256)
#define g_SwappedTexcoords         vk::RawBufferLoad<uint>(g_PushConstants.SharedConstants + 260)
#define g_HalfPixelOffset          vk::RawBufferLoad<float2>(g_PushConstants.SharedConstants + 264)
#define g_AlphaThreshold           vk::RawBufferLoad<float>(g_PushConstants.SharedConstants + 272)
#endif

[[vk::constant_id(0)]] const uint g_SpecConstants = 0;

#define g_SpecConstants() g_SpecConstants

#else

#ifdef __WEBGPU__
// The recompiler emits clamp(rcp(x), FLT_MIN, FLT_MAX). When dxc folds x to a constant zero,
// naga's WGSL keeps 1.0 / 0.0 as a const-expression, which overflows f32 and fails shader
// creation. Return the clamped value (+-FLT_MAX) directly for zero; other inputs are unchanged.
#define rcp(x) select((x) == 0.0, asfloat((asuint(x) & 0x80000000u) | 0x7f7fffffu), 1.0 / (x))
#define rsqrt(x) select((x) == 0.0, asfloat((asuint(x) & 0x80000000u) | 0x7f7fffffu), 1.0 / sqrt(x))
#endif

#if defined(REBLUE_RECOMP) && defined(__WEBGPU__)
// WebGPU: same byte layout as the D3D12 path; the float2s at bytes 292 and 356 are
// split into scalars because WGSL requires 8-byte alignment for vec2<f32>, and gaps are
// explicit members because naga's WGSL output drops SPIR-V member offsets.
#define DEFINE_SHARED_CONSTANTS() \
    float4 webgpuSharedPadding0[16] : packoffset(c0); \
    uint4 g_BooleansArr[2] : packoffset(c16); \
    uint g_SwappedTexcoords : packoffset(c18.x); \
    float g_HalfPixelOffsetX : packoffset(c18.y); \
    float g_HalfPixelOffsetY : packoffset(c18.z); \
    float g_AlphaThreshold : packoffset(c18.w); \
    uint g_SwappedNormals : packoffset(c19.x); \
    uint g_SwappedBinormals : packoffset(c19.y); \
    uint g_SwappedTangents : packoffset(c19.z); \
    uint g_SwappedBlendWeights : packoffset(c19.w); \
    uint g_SwappedPositions : packoffset(c20.x); \
    uint g_SintTexcoords : packoffset(c20.y); \
    float g_ShadowPcfScale : packoffset(c20.z); \
    float webgpuSharedPadding1 : packoffset(c20.w); \
    float webgpuSharedPadding2 : packoffset(c21.x); \
    float webgpuSharedPadding3 : packoffset(c21.y); \
    float2 g_PixelScaleInv : packoffset(c21.z); \
    uint g_ScaledFetchSlots : packoffset(c22.x); \
    float g_FetchScaleX : packoffset(c22.y); \
    float g_FetchScaleY : packoffset(c22.z);

#define g_HalfPixelOffset float2(g_HalfPixelOffsetX, g_HalfPixelOffsetY)
#define g_FetchScale float2(g_FetchScaleX, g_FetchScaleY)
#define g_Booleans(i) (g_BooleansArr[(i) / 4][(i) % 4])
#elif defined(REBLUE_RECOMP)
#define DEFINE_SHARED_CONSTANTS() \
    uint4 g_BooleansArr[2] : packoffset(c16); \
    uint g_SwappedTexcoords : packoffset(c18.x); \
    float2 g_HalfPixelOffset : packoffset(c18.y); \
    float g_AlphaThreshold : packoffset(c18.w); \
    uint g_SwappedNormals : packoffset(c19.x); \
    uint g_SwappedBinormals : packoffset(c19.y); \
    uint g_SwappedTangents : packoffset(c19.z); \
    uint g_SwappedBlendWeights : packoffset(c19.w); \
    uint g_SwappedPositions : packoffset(c20.x); \
    uint g_SintTexcoords : packoffset(c20.y); \
    float g_ShadowPcfScale : packoffset(c20.z); \
    float2 g_PixelScaleInv : packoffset(c21.z); \
    uint g_ScaledFetchSlots : packoffset(c22.x); \
    float2 g_FetchScale : packoffset(c22.y);

#define g_Booleans(i) (g_BooleansArr[(i) / 4][(i) % 4])
#else
#define DEFINE_SHARED_CONSTANTS() \
    uint g_Booleans : packoffset(c16.x); \
    uint g_SwappedTexcoords : packoffset(c16.y); \
    float2 g_HalfPixelOffset : packoffset(c16.z); \
    float g_AlphaThreshold : packoffset(c17.x);
#endif

#ifdef __WEBGPU__
#ifdef WEBGPU_SPEC_CONSTANTS
// Specialization variant baked in at compile time.
#define g_SpecConstants() (WEBGPU_SPEC_CONSTANTS)
#else
// Becomes a WGSL pipeline-overridable constant (override, @id(0)).
[[vk::constant_id(0)]] const uint g_SpecConstantsValue = 0;
#define g_SpecConstants() g_SpecConstantsValue
#endif
// Constant buffers: bind group 0 (b0 vertex, b1 pixel, b2 shared).
#define CONSTANT_BUFFER_SPACE space0
#else
uint g_SpecConstants();
#define CONSTANT_BUFFER_SPACE space4
#endif

#endif

#ifdef REBLUE_RECOMP
// Test Xenos boolean register N in the unified VS(0..127)/PS(128..255) file.
#define BOOL_BIT(n) ((g_Booleans((n) / 32u) & (1u << ((n) & 31u))) != 0)

// Fetch offsets are in logical texels, so a texture the host allocated larger gets them scaled up.
#define FETCH_OFFSET_SCALE(slot) (((g_ScaledFetchSlots >> (slot)) & 1u) != 0 ? g_FetchScale : float2(1.0, 1.0))
#endif

#ifdef __WEBGPU__
// One fixed binding per fetch slot (0-15) and dimension instead of bindless heaps.
// Bind group 1: 2D at bindings 0-15, 3D at 16-31, cube at 32-47. Bind group 2: samplers 0-15.
// dxc drops the declarations a shader does not reference.
#define WEBGPU_FETCH_SLOT(N, N3D, NCUBE) \
    [[vk::binding(N, 1)]] Texture2D<float4> g_Texture2D_##N; \
    [[vk::binding(N3D, 1)]] Texture3D<float4> g_Texture3D_##N; \
    [[vk::binding(NCUBE, 1)]] TextureCube<float4> g_TextureCube_##N; \
    [[vk::binding(N, 2)]] SamplerState g_Sampler_##N;
WEBGPU_FETCH_SLOT(0, 16, 32) WEBGPU_FETCH_SLOT(1, 17, 33) WEBGPU_FETCH_SLOT(2, 18, 34) WEBGPU_FETCH_SLOT(3, 19, 35)
WEBGPU_FETCH_SLOT(4, 20, 36) WEBGPU_FETCH_SLOT(5, 21, 37) WEBGPU_FETCH_SLOT(6, 22, 38) WEBGPU_FETCH_SLOT(7, 23, 39)
WEBGPU_FETCH_SLOT(8, 24, 40) WEBGPU_FETCH_SLOT(9, 25, 41) WEBGPU_FETCH_SLOT(10, 26, 42) WEBGPU_FETCH_SLOT(11, 27, 43)
WEBGPU_FETCH_SLOT(12, 28, 44) WEBGPU_FETCH_SLOT(13, 29, 45) WEBGPU_FETCH_SLOT(14, 30, 46) WEBGPU_FETCH_SLOT(15, 31, 47)

// The recompiler's <name>_Texture<dim>DescriptorIndex macros expand to the slot's objects.
#define TEXTURE2D_ARG Texture2D<float4>
#define TEXTURE3D_ARG Texture3D<float4>
#define TEXTURECUBE_ARG TextureCube<float4>
#define SAMPLER_ARG SamplerState
#define TEXTURE2D(x) (x)
#define TEXTURE3D(x) (x)
#define TEXTURECUBE(x) (x)
#define SAMPLER(x) (x)
#else
Texture2D<float4> g_Texture2DDescriptorHeap[] : register(t0, space0);
Texture3D<float4> g_Texture3DDescriptorHeap[] : register(t0, space1);
TextureCube<float4> g_TextureCubeDescriptorHeap[] : register(t0, space2);
SamplerState g_SamplerDescriptorHeap[] : register(s0, space3);

#define TEXTURE2D_ARG uint
#define TEXTURE3D_ARG uint
#define TEXTURECUBE_ARG uint
#define SAMPLER_ARG uint
#define TEXTURE2D(x) g_Texture2DDescriptorHeap[x]
#define TEXTURE3D(x) g_Texture3DDescriptorHeap[x]
#define TEXTURECUBE(x) g_TextureCubeDescriptorHeap[x]
#define SAMPLER(x) g_SamplerDescriptorHeap[x]
#endif

uint2 getTexture2DDimensions(Texture2D<float4> texture)
{
    uint2 dimensions;
    texture.GetDimensions(dimensions.x, dimensions.y);
    return dimensions;
}

float4 tfetch2D(TEXTURE2D_ARG resourceDescriptorIndex, SAMPLER_ARG samplerDescriptorIndex, float2 texCoord, float2 offset)
{
    Texture2D<float4> texture = TEXTURE2D(resourceDescriptorIndex);
    return texture.Sample(SAMPLER(samplerDescriptorIndex), texCoord + offset / getTexture2DDimensions(texture));
}

float2 getWeights2D(TEXTURE2D_ARG resourceDescriptorIndex, SAMPLER_ARG samplerDescriptorIndex, float2 texCoord, float2 offset)
{
    Texture2D<float4> texture = TEXTURE2D(resourceDescriptorIndex);
    return select(isnan(texCoord), 0.0, frac(texCoord * getTexture2DDimensions(texture) + offset - 0.5));
}

#ifdef REBLUE_RECOMP
// Bilinear-filtered shadow compare over the four neighboring depth texels.
float shadowCmp2D(TEXTURE2D_ARG resourceDescriptorIndex, float2 texCoord, float ref)
{
    Texture2D<float4> texture = TEXTURE2D(resourceDescriptorIndex);
    int2 dimensions = int2(getTexture2DDimensions(texture));
    float2 coord = texCoord * dimensions - 0.5;
    float2 weights = frac(coord);
    int2 base = int2(floor(coord));
    int2 c0 = clamp(base, int2(0, 0), dimensions - 1);
    int2 c1 = clamp(base + 1, int2(0, 0), dimensions - 1);
    float4 taps = float4(
        texture.Load(int3(c0, 0)).x,
        texture.Load(int3(c1.x, c0.y, 0)).x,
        texture.Load(int3(c0.x, c1.y, 0)).x,
        texture.Load(int3(c1, 0)).x) > ref;
    return lerp(lerp(taps.x, taps.y, weights.x), lerp(taps.z, taps.w, weights.x), weights.y);
}
#endif

float w0(float a)
{
    return (1.0f / 6.0f) * (a * (a * (-a + 3.0f) - 3.0f) + 1.0f);
}

float w1(float a)
{
    return (1.0f / 6.0f) * (a * a * (3.0f * a - 6.0f) + 4.0f);
}

float w2(float a)
{
    return (1.0f / 6.0f) * (a * (a * (-3.0f * a + 3.0f) + 3.0f) + 1.0f);
}

float w3(float a)
{
    return (1.0f / 6.0f) * (a * a * a);
}

float g0(float a)
{
    return w0(a) + w1(a);
}

float g1(float a)
{
    return w2(a) + w3(a);
}

float h0(float a)
{
    return -1.0f + w1(a) / (w0(a) + w1(a)) + 0.5f;
}

float h1(float a)
{
    return 1.0f + w3(a) / (w2(a) + w3(a)) + 0.5f;
}

float4 tfetch2DBicubic(TEXTURE2D_ARG resourceDescriptorIndex, SAMPLER_ARG samplerDescriptorIndex, float2 texCoord, float2 offset)
{
    Texture2D<float4> texture = TEXTURE2D(resourceDescriptorIndex);
    SamplerState samplerState = SAMPLER(samplerDescriptorIndex);
    uint2 dimensions = getTexture2DDimensions(texture);
    
    float x = texCoord.x * dimensions.x + offset.x;
    float y = texCoord.y * dimensions.y + offset.y;

    x -= 0.5f;
    y -= 0.5f;
    float px = floor(x);
    float py = floor(y);
    float fx = x - px;
    float fy = y - py;

    float g0x = g0(fx);
    float g1x = g1(fx);
    float h0x = h0(fx);
    float h1x = h1(fx);
    float h0y = h0(fy);
    float h1y = h1(fy);

    float4 r =
        g0(fy) * (g0x * texture.Sample(samplerState, float2(px + h0x, py + h0y) / float2(dimensions)) +
            g1x * texture.Sample(samplerState, float2(px + h1x, py + h0y) / float2(dimensions))) +
        g1(fy) * (g0x * texture.Sample(samplerState, float2(px + h0x, py + h1y) / float2(dimensions)) +
            g1x * texture.Sample(samplerState, float2(px + h1x, py + h1y) / float2(dimensions)));

    return r;
}

float4 tfetch3D(TEXTURE3D_ARG resourceDescriptorIndex, SAMPLER_ARG samplerDescriptorIndex, float3 texCoord)
{
    return TEXTURE3D(resourceDescriptorIndex).Sample(SAMPLER(samplerDescriptorIndex), texCoord);
}

struct CubeMapData
{
	#ifdef REBLUE_RECOMP
    // BD's cube-shadow PCF issues up to 9 cube ops per shader (bd_mirror_cs_ps /
    // bd_glass_cs_ps); overflowing this array drops the stored directions and
    // every tfetchCube reads OOB -> point-light shadows vanish.
    float3 cubeMapDirections[9];
    #else
    float3 cubeMapDirections[2];
    #endif
    uint cubeMapIndex;
};

float4 tfetchCube(TEXTURECUBE_ARG resourceDescriptorIndex, SAMPLER_ARG samplerDescriptorIndex, float3 texCoord, inout CubeMapData cubeMapData)
{
    return TEXTURECUBE(resourceDescriptorIndex).Sample(SAMPLER(samplerDescriptorIndex), cubeMapData.cubeMapDirections[texCoord.z]);
}

#ifdef REBLUE_RECOMP
// DEC3N normal decode; IA binds as R32_UINT so lane .x carries the raw bits (asuint recovers them).
float4 tfetchR11G11B10(float4 value)
{
    if (g_SpecConstants() & SPEC_CONSTANT_R11G11B10_NORMAL)
    {
        uint v = asuint(value.x);
        return float4(
            (v & 0x00000400 ? -1.0 : 0.0) + ((v & 0x3FF) / 1024.0),
            (v & 0x00200000 ? -1.0 : 0.0) + (((v >> 11) & 0x3FF) / 1024.0),
            (v & 0x80000000 ? -1.0 : 0.0) + (((v >> 22) & 0x1FF) / 512.0),
            0.0);
    }
    return value;
}

// Undo the engine bswap32 16-bit-pair swap (.yxwz) for any 16-bit-packed semantic flagged in the mask.
float4 swapFloats(uint swappedMask, float4 value, uint semanticIndex)
{
    return (swappedMask & (1u << semanticIndex)) != 0 ? value.yxwz : value;
}

// Recover X360 integer-cast-to-float TEXCOORDs from R16G16(B16A16)_UINT bindings (sign-extend low 16 bits).
float4 sintTexcoord(uint mask, float4 value, uint semanticIndex)
{
    if ((mask & (1u << semanticIndex)) != 0)
    {
#ifdef __WEBGPU__
        // WebGPU has no SSCALED formats and refuses an integer format at a float input, so the
        // host binds SNORM: scale it back. Exact for -32767..32767; -32768 reads as -32767.
        return round(value * 32767.0);
#else
        int4 si = (int4(asuint(value)) << 16) >> 16;
        return float4(si);
#endif
    }
    return value;
}
#else
float4 tfetchR11G11B10(uint4 value)
{
    if (g_SpecConstants() & SPEC_CONSTANT_R11G11B10_NORMAL)
    {
        return float4(
            (value.x & 0x00000400 ? -1.0 : 0.0) + ((value.x & 0x3FF) / 1024.0),
            (value.x & 0x00200000 ? -1.0 : 0.0) + (((value.x >> 11) & 0x3FF) / 1024.0),
            (value.x & 0x80000000 ? -1.0 : 0.0) + (((value.x >> 22) & 0x1FF) / 512.0),
            0.0);
    }
    else
    {
        return asfloat(value);
    }
}

float4 tfetchTexcoord(uint swappedTexcoords, float4 value, uint semanticIndex)
{
    return (swappedTexcoords & (1ull << semanticIndex)) != 0 ? value.yxwz : value;
}
#endif

float4 cube(float4 value, inout CubeMapData cubeMapData)
{
    uint index = cubeMapData.cubeMapIndex;
    cubeMapData.cubeMapDirections[index] = value.xyz;
    ++cubeMapData.cubeMapIndex;
    
    return float4(0.0, 0.0, 0.0, index);
}

float4 dst(float4 src0, float4 src1)
{
    float4 dest;
    dest.x = 1.0;
    dest.y = src0.y * src1.y;
    dest.z = src0.z;
    dest.w = src1.w;
    return dest;
}

float4 max4(float4 src0)
{
    return max(max(src0.x, src0.y), max(src0.z, src0.w));
}

float2 getPixelCoord(TEXTURE2D_ARG resourceDescriptorIndex, float2 texCoord)
{
    return getTexture2DDimensions(TEXTURE2D(resourceDescriptorIndex)) * texCoord;
}

float computeMipLevel(float2 pixelCoord)
{
    float2 dx = ddx(pixelCoord);
    float2 dy = ddy(pixelCoord);
    float deltaMaxSqr = max(dot(dx, dx), dot(dy, dy));
    return max(0.0, 0.5 * log2(deltaMaxSqr));
}

#endif

#endif
