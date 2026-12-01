#include "shader.h"
#include "shader_recompiler.h"
#include "dxc_compiler.h"

#include <cstdlib>
#include <fstream>
#include <iterator>
#include <mutex>
#include <string>
#include <vector>

static std::unique_ptr<uint8_t[]> readAllBytes(const char* filePath, size_t& fileSize)
{
    FILE* file = fopen(filePath, "rb");
    fseek(file, 0, SEEK_END);
    fileSize = ftell(file);
    fseek(file, 0, SEEK_SET);
    auto data = std::make_unique<uint8_t[]>(fileSize);
    fread(data.get(), 1, fileSize, file);
    fclose(file);
    return data;
}

static void writeAllBytes(const char* filePath, const void* data, size_t dataSize)
{
    FILE* file = fopen(filePath, "wb");
    fwrite(data, 1, dataSize, file);
    fclose(file);
}

// One WGSL module: a shader with one specialization variant baked in. naga 22 can't convert WGSL
// override constants (SpecConstantOp), so every subset of a shader's spec-constant bits is its own
// module, and the renderer picks the one matching the bits it needs.
struct WgslVariant
{
    uint32_t specConstants = 0;
    std::string code;
};

struct RecompiledShader
{
    uint8_t* data = nullptr;
    IDxcBlob* dxil = nullptr;
    std::vector<uint8_t> spirv;
    std::vector<WgslVariant> wgsl;
    uint32_t specConstantsMask = 0;
    std::string sourceName;
};

// Every subset of mask's bits, 0 first.
static std::vector<uint32_t> specConstantVariants(uint32_t mask)
{
    std::vector<uint32_t> variants;
    uint32_t subset = 0;
    do
    {
        variants.push_back(subset);
        subset = (subset - mask) & mask;
    } while (subset != 0);
    return variants;
}

static std::string readAllText(const std::filesystem::path& path)
{
    std::ifstream stream(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

// Single-quotes a path for the shell; false if it holds a quote, which would break out of it.
static bool shellQuote(const std::filesystem::path& path, std::string& out)
{
    std::string s = path.string();
    if (s.find('\'') != std::string::npos)
        return false;
    out = "'" + s + "'";
    return true;
}

// Member offsets of each uniform block in a SPIR-V module, keyed by (descriptor set << 16) |
// binding. A block that is a single struct at offset 0 (how naga wraps a WGSL uniform struct) is
// replaced by that struct. False for a malformed module.
static bool uniformLayouts(const uint8_t* data, size_t size, std::map<uint32_t, std::vector<uint32_t>>& layouts)
{
    if (size % 4 != 0 || size < 20)
        return false;
    std::vector<uint32_t> words(size / 4);
    memcpy(words.data(), data, size);
    if (words[0] != 0x07230203)
        return false;

    std::unordered_map<uint32_t, uint32_t> sets, bindings, pointees, variables;
    std::unordered_map<uint32_t, std::map<uint32_t, uint32_t>> offsets; // struct -> member -> offset
    std::unordered_map<uint32_t, std::vector<uint32_t>> members;          // struct -> member types
    for (size_t at = 5; at < words.size();)
    {
        const uint32_t opcode = words[at] & 0xFFFF;
        const uint32_t count = words[at] >> 16;
        if (count == 0 || at + count > words.size())
            return false;
        const uint32_t* op = &words[at];
        if (opcode == 71 && count >= 4 && op[2] == 34) // OpDecorate DescriptorSet
            sets[op[1]] = op[3];
        else if (opcode == 71 && count >= 4 && op[2] == 33) // OpDecorate Binding
            bindings[op[1]] = op[3];
        else if (opcode == 72 && count >= 5 && op[3] == 35) // OpMemberDecorate Offset
            offsets[op[1]][op[2]] = op[4];
        else if (opcode == 30) // OpTypeStruct
            members[op[1]].assign(op + 2, op + count);
        else if (opcode == 32 && count >= 4 && op[2] == 2) // OpTypePointer Uniform
            pointees[op[1]] = op[3];
        else if (opcode == 59 && count >= 4 && op[3] == 2) // OpVariable Uniform
            variables[op[2]] = op[1];
        at += count;
    }

    for (const auto& [variable, pointer] : variables)
    {
        auto pointee = pointees.find(pointer);
        if (pointee == pointees.end() || !sets.count(variable) || !bindings.count(variable))
            continue;
        uint32_t type = pointee->second;
        const auto& typeOffsets = offsets[type];
        if (typeOffsets.size() == 1 && typeOffsets.begin()->second == 0 && members[type].size() == 1 &&
            offsets.count(members[type][0]))
            type = members[type][0];
        std::vector<uint32_t>& layout = layouts[(sets[variable] << 16) | bindings[variable]];
        for (const auto& [member, offset] : offsets[type])
            layout.push_back(offset);
    }
    return true;
}

// SPIR-V to WGSL with naga, then the fixes Chrome's WGSL compiler (Tint) needs:
// - naga prints FLT_MAX as a decimal slightly above the f32 range, which Tint rejects, so it is
//   written as the exact hex literal;
// - recompiled shaders sample textures under branches on constants that WGSL's uniformity analysis
//   can't prove uniform (it rejects textureSample there), so derivative_uniformity is turned off, as
//   D3D and Vulkan never checked it.
// Then the WGSL goes back to SPIR-V with naga, and every uniform block's member offsets must equal
// dxc's: naga 22 writes WGSL structs without SPIR-V's offsets, so a gap the HLSL didn't pad would
// silently move constants, which nothing else would catch.
// Returns an error, or an empty string on success.
static std::string convertToWgsl(const std::string& naga, const std::filesystem::path& workDir, const std::string& stem,
    const void* spirv, size_t spirvSize, std::string& wgsl)
{
    const std::filesystem::path spvPath = workDir / (stem + ".spv");
    const std::filesystem::path wgslPath = workDir / (stem + ".wgsl");
    const std::filesystem::path logPath = workDir / (stem + ".log");
    writeAllBytes(spvPath.string().c_str(), spirv, spirvSize);

    std::string nagaQuoted, spvQuoted, wgslQuoted, logQuoted;
    if (!shellQuote(naga, nagaQuoted) || !shellQuote(spvPath, spvQuoted) || !shellQuote(wgslPath, wgslQuoted) ||
        !shellQuote(logPath, logQuoted))
        return "path-with-quote";

    const std::string command = fmt::format("{} --input-kind spv --keep-coordinate-space {} {} > {} 2>&1",
        nagaQuoted, spvQuoted, wgslQuoted, logQuoted);
    if (std::system(command.c_str()) != 0)
        return "naga-failed: " + readAllText(logPath);

    wgsl = readAllText(wgslPath);
    constexpr std::string_view nagaFltMax = "340282350000000000000000000000000000000f";
    for (size_t at = wgsl.find(nagaFltMax); at != std::string::npos; at = wgsl.find(nagaFltMax, at))
        wgsl.replace(at, nagaFltMax.size(), "0x1.fffffep+127f");

    // naga 22 can't read the diagnostic directive back, so the round trip goes before it.
    const std::filesystem::path checkWgslPath = workDir / (stem + ".check.wgsl");
    const std::filesystem::path checkSpvPath = workDir / (stem + ".check.spv");
    writeAllBytes(checkWgslPath.string().c_str(), wgsl.data(), wgsl.size());
    std::string checkWgslQuoted, checkSpvQuoted;
    if (!shellQuote(checkWgslPath, checkWgslQuoted) || !shellQuote(checkSpvPath, checkSpvQuoted))
        return "path-with-quote";
    const std::string back = fmt::format("{} {} {} > {} 2>&1", nagaQuoted, checkWgslQuoted, checkSpvQuoted, logQuoted);
    if (std::system(back.c_str()) != 0)
        return "naga-roundtrip-failed: " + readAllText(logPath);
    const std::string roundTrip = readAllText(checkSpvPath);
    std::map<uint32_t, std::vector<uint32_t>> expected, actual;
    if (!uniformLayouts(static_cast<const uint8_t*>(spirv), spirvSize, expected) ||
        !uniformLayouts(reinterpret_cast<const uint8_t*>(roundTrip.data()), roundTrip.size(), actual))
        return "layout-check: malformed SPIR-V";
    for (const auto& [key, layout] : expected)
    {
        auto it = actual.find(key);
        if (it == actual.end() || it->second != layout)
            return fmt::format("layout-check: uniform block set {} binding {} has other member offsets in WGSL", key >> 16,
                key & 0xFFFF);
    }

    wgsl.insert(0, "diagnostic(off, derivative_uniformity);\n");

    for (const auto& path : {spvPath, wgslPath, logPath, checkWgslPath, checkSpvPath})
        std::filesystem::remove(path);
    return {};
}

// Per-shader recompile failures, collected from the parallel loop and reported before exit.
struct ShaderFailure
{
    XXH64_hash_t hash;
    std::string reason;
};

static std::mutex g_failureMutex;
static std::vector<ShaderFailure> g_failures;

int main(int argc, char** argv)
{
#ifndef XENOS_RECOMP_INPUT
    if (argc < 4)
    {
        printf("Usage: XenosRecomp [input path] [output path] [shader common header file path] [optional: HLSL dump dir]");
        return 0;
    }
#endif

    const char* input =
#ifdef XENOS_RECOMP_INPUT 
        XENOS_RECOMP_INPUT
#else
        argv[1]
#endif
    ;

    const char* output =
#ifdef XENOS_RECOMP_OUTPUT 
        XENOS_RECOMP_OUTPUT
#else
        argv[2]
#endif
        ;
    
    const char* includeInput =
#ifdef XENOS_RECOMP_INCLUDE_INPUT
        XENOS_RECOMP_INCLUDE_INPUT
#else
        argv[3]
#endif
        ;

    std::string hlslDumpDir;
    if (argc > 4)
        hlslDumpDir = argv[4];
    else if (const char* env = std::getenv("XENOS_RECOMP_HLSL_DUMP"))
        hlslDumpDir = env;

    // A WebGPU build sets XENOS_RECOMP_NAGA to a naga executable: each shader then also becomes WGSL
    // (g_compressedWgslCache). Without it the output is what it always was.
    std::string naga;
    if (const char* env = std::getenv("XENOS_RECOMP_NAGA"))
        naga = env;
    std::filesystem::path wgslWorkDir;
    if (!naga.empty())
    {
        wgslWorkDir = std::filesystem::path(output).parent_path() / "xenos_recomp_wgsl";
        std::filesystem::create_directories(wgslWorkDir);
    }

    size_t includeSize = 0;
    auto includeData = readAllBytes(includeInput, includeSize);
    std::string_view include(reinterpret_cast<const char*>(includeData.get()), includeSize);

    if (std::filesystem::is_directory(input))
    {
        std::vector<std::unique_ptr<uint8_t[]>> files;
        std::map<XXH64_hash_t, RecompiledShader> shaders;

        for (auto& file : std::filesystem::recursive_directory_iterator(input))
        {
            if (std::filesystem::is_directory(file))
            {
                continue;
            }
            
            size_t fileSize = 0;
            auto fileData = readAllBytes(file.path().string().c_str(), fileSize);
            bool foundAny = false;
            int containerIndex = 0;

            for (size_t i = 0; fileSize > sizeof(ShaderContainer) && i < fileSize - sizeof(ShaderContainer) - 1;)
            {
                auto shaderContainer = reinterpret_cast<const ShaderContainer*>(fileData.get() + i);
                size_t dataSize = shaderContainer->virtualSize + shaderContainer->physicalSize;

                if ((shaderContainer->flags & 0xFFFFFF00) == 0x102A1100 &&
                    dataSize <= (fileSize - i) &&
                    shaderContainer->field1C == 0 &&
                    shaderContainer->field20 == 0)
                {
                    XXH64_hash_t hash = XXH3_64bits(shaderContainer, dataSize);
                    auto shader = shaders.try_emplace(hash);
                    if (shader.second)
                    {
                        shader.first->second.data = fileData.get() + i;
                        std::string stem = file.path().stem().string();
                        if (containerIndex > 0)
                            stem += fmt::format(".{}", containerIndex);
                        shader.first->second.sourceName = std::move(stem);
                        foundAny = true;
                    }

                    ++containerIndex;
                    i += dataSize;
                }
                else
                {
                    i += sizeof(uint32_t);
                }
            }

            if (foundAny)
                files.emplace_back(std::move(fileData));
        }

        if (!hlslDumpDir.empty())
            std::filesystem::create_directories(hlslDumpDir);

        std::atomic<uint32_t> progress = 0;

        std::for_each(std::execution::par_unseq, shaders.begin(), shaders.end(), [&](auto& hashShaderPair)
            {
                auto& shader = hashShaderPair.second;
                const XXH64_hash_t hash = hashShaderPair.first;

                auto recordFailure = [hash](const char* reason)
                {
                    std::lock_guard<std::mutex> lock(g_failureMutex);
                    g_failures.push_back({hash, reason});
                };

                thread_local ShaderRecompiler recompiler;
                recompiler = {};
                recompiler.recompile(shader.data, include);

                shader.specConstantsMask = recompiler.specConstantsMask;

                if (!hlslDumpDir.empty())
                {
                    auto path = std::filesystem::path(hlslDumpDir) /
                        (shader.sourceName.empty()
                            ? fmt::format("{}_{:016X}", recompiler.isPixelShader ? "ps" : "vs", hash)
                            : shader.sourceName);
                    path += ".hlsl";

                    std::string contents = fmt::format(
                        "// {} shader  hash=0x{:016X}  specConstants=0x{:X}\n",
                        recompiler.isPixelShader ? "pixel" : "vertex",
                        hash, recompiler.specConstantsMask);
                    contents.append(recompiler.out);
                    writeAllBytes(path.string().c_str(), contents.data(), contents.size());
                }

                thread_local DxcCompiler dxcCompiler;

#ifdef XENOS_RECOMP_DXIL
                shader.dxil = dxcCompiler.compile(recompiler.out, recompiler.isPixelShader, recompiler.specConstantsMask != 0, false);
                if (shader.dxil == nullptr)
                {
                    recordFailure("dxc-dxil-compile-failed");
                    return;
                }
                if (*(reinterpret_cast<uint32_t*>(shader.dxil->GetBufferPointer()) + 1) == 0)
                {
                    recordFailure("dxil-not-signed");
                    return;
                }
#endif

                IDxcBlob* spirv = dxcCompiler.compile(recompiler.out, recompiler.isPixelShader, false, true);
                if (spirv == nullptr)
                {
                    recordFailure("dxc-spirv-compile-failed");
                    return;
                }

                if (!smolv::Encode(spirv->GetBufferPointer(), spirv->GetBufferSize(), shader.spirv, smolv::kEncodeFlagStripDebugInfo))
                {
                    spirv->Release();
                    recordFailure("smolv-encode-failed");
                    return;
                }

                spirv->Release();

                if (!naga.empty())
                {
                    for (uint32_t variant : specConstantVariants(recompiler.specConstantsMask))
                    {
                        const std::wstring define = L"-DWEBGPU_SPEC_CONSTANTS=" + std::to_wstring(variant) + L"u";
                        IDxcBlob* webgpuSpirv = dxcCompiler.compile(recompiler.out, recompiler.isPixelShader, false, true,
                            true, define.c_str());
                        if (webgpuSpirv == nullptr)
                        {
                            recordFailure("dxc-webgpu-spirv-compile-failed");
                            return;
                        }

                        WgslVariant wgsl{variant, {}};
                        const std::string error = convertToWgsl(naga, wgslWorkDir, fmt::format("{:016X}_{:X}", hash, variant),
                            webgpuSpirv->GetBufferPointer(), webgpuSpirv->GetBufferSize(), wgsl.code);
                        webgpuSpirv->Release();
                        if (!error.empty())
                        {
                            fmt::println(stderr, "hash=0x{:016X} variant=0x{:X}: {}", hash, variant, error);
                            recordFailure("wgsl-conversion-failed");
                            return;
                        }

                        shader.wgsl.push_back(std::move(wgsl));
                    }
                }

                size_t currentProgress = ++progress;
                if ((currentProgress % 10) == 0 || (currentProgress == shaders.size() - 1))
                    fmt::println("Recompiling shaders... {}%", currentProgress / float(shaders.size()) * 100.0f);
            });

        if (!g_failures.empty())
        {
            fmt::println(stderr, "Recompile failures ({}):", g_failures.size());
            for (const auto& failure : g_failures)
                fmt::println(stderr, "  hash=0x{:016X} reason={}", failure.hash, failure.reason);
            return 2;
        }

        fmt::println("Creating shader cache...");

        StringBuffer f;
#ifdef REBLUE_RECOMP
        f.println("#include \"gpu/shaders/shader_cache.h\"");
#else
        f.println("#include \"shader_cache.h\"");
#endif
        f.println("ShaderCacheEntry g_shaderCacheEntries[] = {{");

        std::vector<uint8_t> dxil;
        std::vector<uint8_t> spirv;

        for (auto& [hash, shader] : shaders)
        {
            f.println("\t{{ 0x{:X}, {}, {}, {}, {}, {} }},",
                hash, dxil.size(), (shader.dxil != nullptr) ? shader.dxil->GetBufferSize() : 0, spirv.size(), shader.spirv.size(), shader.specConstantsMask);

            if (shader.dxil != nullptr)
            {
                dxil.insert(dxil.end(), reinterpret_cast<uint8_t *>(shader.dxil->GetBufferPointer()),
                    reinterpret_cast<uint8_t *>(shader.dxil->GetBufferPointer()) + shader.dxil->GetBufferSize());
            }
            
            spirv.insert(spirv.end(), shader.spirv.begin(), shader.spirv.end());
        }

        f.println("}};");

        fmt::println("Compressing DXIL cache...");

        int level = ZSTD_maxCLevel();

#ifdef XENOS_RECOMP_DXIL
        std::vector<uint8_t> dxilCompressed(ZSTD_compressBound(dxil.size()));
        dxilCompressed.resize(ZSTD_compress(dxilCompressed.data(), dxilCompressed.size(), dxil.data(), dxil.size(), level));

        f.print("const uint8_t g_compressedDxilCache[] = {{");

        for (auto data : dxilCompressed)
            f.print("{},", data);

        f.println("}};");
        f.println("const size_t g_dxilCacheCompressedSize = {};", dxilCompressed.size());
        f.println("const size_t g_dxilCacheDecompressedSize = {};", dxil.size());
#endif

        fmt::println("Compressing SPIRV cache...");

        std::vector<uint8_t> spirvCompressed(ZSTD_compressBound(spirv.size()));
        spirvCompressed.resize(ZSTD_compress(spirvCompressed.data(), spirvCompressed.size(), spirv.data(), spirv.size(), level));

        f.print("const uint8_t g_compressedSpirvCache[] = {{");

        for (auto data : spirvCompressed)
            f.print("{},", data);

        f.println("}};");

        f.println("const size_t g_spirvCacheCompressedSize = {};", spirvCompressed.size());
        f.println("const size_t g_spirvCacheDecompressedSize = {};", spirv.size());
        f.println("const size_t g_shaderCacheEntryCount = {};", shaders.size());

        if (!naga.empty())
        {
            // Sorted by hash, then by spec constants: the shaders map is ordered and each shader's variants
            // come in increasing order. Each module is NUL-terminated in the cache; size leaves the NUL out.
            fmt::println("Compressing WGSL cache...");

            std::string wgsl;
            size_t variantCount = 0;
            f.println("const WgslCacheEntry g_wgslCacheEntries[] = {{");
            for (auto& [hash, shader] : shaders)
            {
                std::vector<WgslVariant> variants = shader.wgsl;
                std::sort(variants.begin(), variants.end(),
                    [](const WgslVariant& lhs, const WgslVariant& rhs) { return lhs.specConstants < rhs.specConstants; });
                for (const auto& variant : variants)
                {
                    f.println("\t{{ 0x{:X}, {}, {}, {} }},", hash, variant.specConstants, wgsl.size(), variant.code.size());
                    wgsl += variant.code;
                    wgsl += '\0';
                    ++variantCount;
                }
            }
            f.println("}};");
            f.println("const size_t g_wgslCacheEntryCount = {};", variantCount);

            std::vector<uint8_t> wgslCompressed(ZSTD_compressBound(wgsl.size()));
            wgslCompressed.resize(ZSTD_compress(wgslCompressed.data(), wgslCompressed.size(), wgsl.data(), wgsl.size(), level));

            f.print("const uint8_t g_compressedWgslCache[] = {{");
            for (auto data : wgslCompressed)
                f.print("{},", data);
            f.println("}};");
            f.println("const size_t g_wgslCacheCompressedSize = {};", wgslCompressed.size());
            f.println("const size_t g_wgslCacheDecompressedSize = {};", wgsl.size());

            std::filesystem::remove_all(wgslWorkDir);
        }

        writeAllBytes(output, f.out.data(), f.out.size());
    }
    else
    {
        ShaderRecompiler recompiler;
        size_t fileSize;
        recompiler.recompile(readAllBytes(input, fileSize).get(), include);
        writeAllBytes(output, recompiler.out.data(), recompiler.out.size());
    }

    return 0;
}
