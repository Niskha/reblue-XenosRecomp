#pragma once

struct DxcCompiler
{
    IDxcCompiler3* dxcCompiler = nullptr;

    DxcCompiler();
    ~DxcCompiler();

    // webgpu compiles SPIR-V for the WebGPU path of shader_common.h (__WEBGPU__); webgpuSpecConstants, if not
    // null, is the "-DWEBGPU_SPEC_CONSTANTS=<n>u" define that bakes one specialization variant in.
    IDxcBlob* compile(const std::string& shaderSource, bool compilePixelShader, bool compileLibrary, bool compileSpirv,
        bool webgpu = false, const wchar_t* webgpuSpecConstants = nullptr);
};
