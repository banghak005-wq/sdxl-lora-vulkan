#include "vocab.h"
#include "clip_merges.hpp"

#include <stdexcept>

// sdxl-lora-vulkan: SDXL-only bundle. Only the CLIP BPE merges (used by SDXL's CLIP-L/CLIP-G text encoders) are
// embedded. The Qwen2, Mistral, T5, UMT5 and Gemma tokenizer data of upstream stable-diffusion.cpp are not included
// (other model licenses, ~137 MB); models that need them fail with the error below.
static std::string sd_vocab_not_included(const char* name) {
    throw std::runtime_error(std::string(name) +
                             " tokenizer data is not included in this SDXL-only sd-cli build "
                             "(sdxl-lora-vulkan). Use upstream stable-diffusion.cpp for other models.");
}

std::string load_clip_merges() {
    std::string merges_utf8_str(reinterpret_cast<const char*>(clip_merges_utf8_c_str), sizeof(clip_merges_utf8_c_str));
    return merges_utf8_str;
}

std::string load_qwen2_merges() { return sd_vocab_not_included("Qwen2"); }
std::string load_mistral_merges() { return sd_vocab_not_included("Mistral"); }
std::string load_mistral_vocab_json() { return sd_vocab_not_included("Mistral"); }
std::string load_t5_tokenizer_json() { return sd_vocab_not_included("T5"); }
std::string load_umt5_tokenizer_json() { return sd_vocab_not_included("UMT5"); }
std::string load_gemma_merges() { return sd_vocab_not_included("Gemma"); }
std::string load_gemma_vocab_json() { return sd_vocab_not_included("Gemma"); }
