#include <metal_stdlib>
using namespace metal;
kernel void square_arr(device float* a [[buffer(0)]], uint id [[thread_position_in_grid]]) {
    a[id] = a[id] * a[id] + 1.0f;
}
