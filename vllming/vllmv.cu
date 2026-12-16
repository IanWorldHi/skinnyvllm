#include <stdio.h>
#include <iostream>
#include <math.h>
#include <fstream>
#include <inttypes.h> //for uint64_t, gives PRIu64 macro for printing uint64_t

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <queue>
#define JSON_USE_IMPLICIT_CONVERSIONS 0 // this one is useful, but I don't remember why
#include "json.hpp"

using json = nlohmann::json;


//constexpr size_t B_TO_MB = 1024ull * 1024;
//constexpr size_t B_TO_GB = 1024ull * 1024 * 1024;
constexpr int NUM_LAYERS = 16;
//need a max size for prompt


//hard coded for the model rn
struct Weights{
    char *base;
    __nv_bfloat16 *embeded_tokens;
    __nv_bfloat16 *input_layernorm[NUM_LAYERS];
    __nv_bfloat16 *mlp_down_proj[NUM_LAYERS];
    __nv_bfloat16 *mlp_gate_proj[NUM_LAYERS];
    __nv_bfloat16 *mlp_up_proj[NUM_LAYERS];
    __nv_bfloat16 *post_attn_layernorm[NUM_LAYERS];
    __nv_bfloat16 *self_attn_k_proj[NUM_LAYERS];
    __nv_bfloat16 *self_attn_o_proj[NUM_LAYERS];
    __nv_bfloat16 *self_attn_q_proj[NUM_LAYERS];
    __nv_bfloat16 *self_attn_v_proj[NUM_LAYERS];
    __nv_bfloat16 *norm;
};




//int loadWeightsSafetensors(int& addr){
int loadWeightsSafetensors(Weights* weights){
    std::ifstream fileModel("../model.safetensors", std::ios::binary);
    if (!fileModel.is_open()) {
        std::cerr << "Failed to open file: model.safetensors" << std::endl;
        return 1;
    }
    //header
    uint64_t header_size;
    fileModel.read(reinterpret_cast<char*>(&header_size), sizeof(header_size));
    std::string header;
    header.resize(header_size);
    fileModel.read(&header[0], header_size); 
    json header_json = json::parse(header);

    //weights - figuring out the layers (of tensors?)
    //alt ordered_json
    //unordered map? diff?
    std::map<std::string, std::pair<uint64_t, uint64_t>> tensor_map;
    uint64_t end_offset = 0;
    for(auto &[key, value]: header_json.items()){
        if(key == "__metadata__") continue;
        tensor_map.at(key) = {value["data_offsets"].at(0).get<uint64_t>(), value["data_offsets"].at(1).get<uint64_t>()};
        //fix to ()?
        if(end_offset < value["data_offsets"].at(1).get<uint64_t>()){
            end_offset = value["data_offsets"].at(1).get<uint64_t>();
        }
    }

    char *weights_device;
    cudaMalloc(&weights_device, end_offset);
    weights->base = weights_device;
    //need to error check
    char *weights_host = (char*)malloc(end_offset);
    fileModel.read(reinterpret_cast<char*>(weights_host), end_offset);
    cudaMemcpy(weights_device, weights_host, end_offset, cudaMemcpyHostToDevice);

    weights->embeded_tokens = (__nv_bfloat16*)((char*)weights_device + tensor_map["model.embed_tokens.weight"].first);
    weights->norm = (__nv_bfloat16*)((char*)weights_device + tensor_map["model.norm.weight"].first);
    for(int i = 0; i<NUM_LAYERS; i++){
        weights->input_layernorm[i] = (__nv_bfloat16*)((char*)weights_device + tensor_map["model.layers." + std::to_string(i) + ".input_layernorm.weight"].first);
        weights->mlp_down_proj[i] = (__nv_bfloat16*)((char*)weights_device + tensor_map["model.layers." + std::to_string(i) + ".mlp.down_proj.weight"].first);
        weights->mlp_gate_proj[i] = (__nv_bfloat16*)((char*)weights_device + tensor_map["model.layers." + std::to_string(i) + ".mlp.gate_proj.weight"].first);
        weights->mlp_up_proj[i] = (__nv_bfloat16*)((char*)weights_device + tensor_map["model.layers." + std::to_string(i) + ".mlp.up_proj.weight"].first);
        weights->post_attn_layernorm[i] = (__nv_bfloat16*)((char*)weights_device + tensor_map["model.layers." + std::to_string(i) + ".post_attention_layernorm.weight"].first);
        weights->self_attn_k_proj[i] = (__nv_bfloat16*)((char*)weights_device + tensor_map["model.layers." + std::to_string(i) + ".self_attn.k_proj.weight"].first);
        weights->self_attn_o_proj[i] = (__nv_bfloat16*)((char*)weights_device + tensor_map["model.layers." + std::to_string(i) + ".self_attn.o_proj.weight"].first);
        weights->self_attn_q_proj[i] = (__nv_bfloat16*)((char*)weights_device + tensor_map["model.layers." + std::to_string(i) + ".self_attn.q_proj.weight"].first);
        weights->self_attn_v_proj[i] = (__nv_bfloat16*)((char*)weights_device + tensor_map["model.layers." + std::to_string(i) + ".self_attn.v_proj.weight"].first);
    }
    
    free(weights_host);
    return 0;
}

//max threads per block 1024
//should prob label
__global__ void embeddings(int *inputToks, __nv_bfloat16 *inputEmbeddings, __nv_bfloat16 *embeded_tokens){
    inputEmbeddings[threadIdx.x+blockIdx.x*2048] = embeded_tokens[inputToks[blockIdx.x]*2048 + threadIdx.x];
    inputEmbeddings[threadIdx.x+blockIdx.x*2048+1024] = embeded_tokens[inputToks[blockIdx.x]*2048 + threadIdx.x + 1024];
}


//run calculation for max prompt len later
constexpr int MAX_PROMPT_LEN = 1024;
//embeddings are 2048 size

//layernorm layer
//sqrt(1/n * summation(i to n)ai squared)
//parallel reduction (aka tree reduction), instead of each thread writing to global memory, use shared memory
//instead of a temp variable use a temp vector each index is a temp var
//wrong params
__global__ void rmsNorm(int *inputToks, __nv_bfloat16 *output, __nv_bfloat16 *normWeights){
    int idx = threadIdx.x + blockIdx.x*2048;
    //square
    __shared__ float temp[1024];
    temp[threadIdx.x] = (float)inputToks[threadIdx.x]*(float)inputToks[threadIdx.x]+(float)inputToks[threadIdx.x+1024]*(float)inputToks[threadIdx.x+1024];
    __syncthreads();
    for(int i = 0; i<1024; i*=2){
        if(threadIdx.x%(2*i) == 0){
            temp[threadIdx.x] += temp[threadIdx.x+i];
        }
        __syncthreads();
    }
    if(threadIdx.x == 0){
        temp[0] = sqrtf(temp[0]/2048.0f+1.0e-5);
        //prevents NaN (not a number) in later divisions (model is also trained like that)
    }
    __syncthreads();
    output[idx] = (__nv_bfloat16)((float)inputToks[idx]/temp[0]*(float)normWeights[threadIdx.x]);
    output[idx+1024] = (__nv_bfloat16)((float)inputToks[idx+1024]/temp[0]*(float)normWeights[threadIdx.x+1024]);
}

__global__ void rope(){
    
}


int main(){
    Weights* weights = new Weights;
    //Weights weights{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    if(loadWeightsSafetensors(weights) != 0){
        std::cerr << "Failed to load weights" << std::endl;
        delete weights;
        return 1;
    }
    //using pipe rn, can use popen() to run theh py script, or port the tokenizer or use file
    std::vector<int> inputToks;
    int token;
    while(std::cin >> token){
        inputToks.push_back(token);
    }
    if(inputToks.empty()){ std::cerr << "No input toks" << std::endl; return 1;}
    int *gpuInputToks;
    cudaMalloc(&gpuInputToks, MAX_PROMPT_LEN*sizeof(int));
    cudaMemcpy(gpuInputToks, inputToks.data(), inputToks.size()*sizeof(int), cudaMemcpyHostToDevice);
    
    __nv_bfloat16 *inputEmbeddings;
    cudaMalloc(&inputEmbeddings, MAX_PROMPT_LEN*sizeof(__nv_bfloat16)*2048);
    //no need for dim3 eh?
    embeddings<<<(int)inputToks.size(), 1024>>>(gpuInputToks, inputEmbeddings, weights->embeded_tokens);
    
    __nv_bfloat16 *normedEmbeddings;
    cudaMalloc(&normedEmbeddings, MAX_PROMPT_LEN*sizeof(__nv_bfloat16)*2048);
    rmsNorm<<<(int)inputToks.size(), 1024>>>(gpuInputToks, normedEmbeddings, weights->input_layernorm[0]);

    //cleanup
    cudaFree(weights->base);
    delete weights;    
}
























