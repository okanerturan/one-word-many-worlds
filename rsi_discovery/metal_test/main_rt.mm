#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cstdio>

static const char* kMSL = R"(
#include <metal_stdlib>
using namespace metal;
kernel void square_arr(device float* a [[buffer(0)]], uint id [[thread_position_in_grid]]) {
    a[id] = a[id] * a[id] + 1.0f;
}
)";

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { printf("NO METAL DEVICE\n"); return 1; }
        printf("GPU: %s | maxThreadsPerGroup: %lu | unifiedMem: %d\n",
               dev.name.UTF8String, (unsigned long)dev.maxThreadsPerThreadgroup.width, dev.hasUnifiedMemory);
        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:kMSL];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) { printf("COMPILE ERR: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"square_arr"];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        id<MTLCommandQueue> q = [dev newCommandQueue];
        const int N = 4096;
        id<MTLBuffer> buf = [dev newBufferWithLength:N*sizeof(float) options:MTLResourceStorageModeShared];
        float* ptr = (float*)buf.contents;
        for (int i = 0; i < N; i++) ptr[i] = (float)i;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:buf offset:0 atIndex:0];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        printf("RUNTIME METAL GPU CHECK: ptr[7] = %.1f (expected 50.0), ptr[100] = %.1f (expected 10001.0)\n", ptr[7], ptr[100]);
    }
    return 0;
}
