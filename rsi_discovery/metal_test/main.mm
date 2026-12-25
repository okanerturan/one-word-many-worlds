#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cstdio>

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { printf("NO METAL DEVICE\n"); return 1; }
        printf("GPU: %s | maxThreadsPerGroup: %lu | unifiedMem: %d\n",
               dev.name.UTF8String, (unsigned long)dev.maxThreadsPerThreadgroup.width, dev.hasUnifiedMemory);
        NSError* err = nil;
        NSURL* libURL = [NSURL fileURLWithPath:@"/Users/okan/code/one-word-many-worlds/rsi_discovery/metal_test/test.metallib"];
        id<MTLLibrary> lib = [dev newLibraryWithURL:libURL error:&err];
        if (!lib) { printf("LIB ERR: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"square_arr"];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        id<MTLCommandQueue> q = [dev newCommandQueue];
        const int N = 1024;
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
        printf("GPU CHECK: ptr[7] = %.1f (expected 50.0)\n", ptr[7]);
    }
    return 0;
}
