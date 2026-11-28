#include "cuda_runtime.h"
#include "curand.h"
#include "cublas_v2.h"

extern "C" {
#include "col2im.h"
#include "cuda.h"
}

// src: https://github.com/BVLC/caffe/blob/master/src/caffe/util/im2col.cu
// You may also want to read: https://github.com/BVLC/caffe/blob/master/LICENSE

__global__ void col2im_gpu_kernel(const int n, const float* data_col,
        const int height, const int width, const int ksize_h, const int ksize_w,
        const int pad_h, const int pad_w,
        const int stride_h, const int stride_w,
        const int dilation_h, const int dilation_w,
        const int height_col, const int width_col,
        float *data_im) {
    int index = blockIdx.x*blockDim.x+threadIdx.x;
    for(; index < n; index += blockDim.x*gridDim.x){
        float val = 0;
        int w_im = index % width + pad_w;
        int h_im = (index / width) % height + pad_h;
        int c_im = index / (width * height);
        // the dilated kernel covers (ksize - 1) * dilation + 1 input pixels
        int kernel_extent_h = (ksize_h - 1) * dilation_h + 1;
        int kernel_extent_w = (ksize_w - 1) * dilation_w + 1;
        // compute the start and end of the output
        int w_col_start = (w_im < kernel_extent_w) ? 0 : (w_im - kernel_extent_w) / stride_w + 1;
        int w_col_end = min(w_im / stride_w + 1, width_col);
        int h_col_start = (h_im < kernel_extent_h) ? 0 : (h_im - kernel_extent_h) / stride_h + 1;
        int h_col_end = min(h_im / stride_h + 1, height_col);
        for (int h_col = h_col_start; h_col < h_col_end; ++h_col) {
            for (int w_col = w_col_start; w_col < w_col_end; ++w_col) {
                // the kernel tap that reads pixel (h_im, w_im) from output
                // position (h_col, w_col); a tap exists only when the distance
                // is a multiple of the dilation
                int h_k = h_im - h_col * stride_h;
                int w_k = w_im - w_col * stride_w;
                if (h_k % dilation_h == 0 && w_k % dilation_w == 0) {
                    h_k /= dilation_h;
                    w_k /= dilation_w;
                    int data_col_index = (((c_im * ksize_h + h_k) * ksize_w + w_k) * height_col + h_col) * width_col + w_col;
                    val += data_col[data_col_index];
                }
            }
        }
        data_im[index] += val;
    }
}

void col2im_gpu_ext(float *data_col,
        int channels, int height, int width,
        int ksize_h, int ksize_w, int stride_h, int stride_w,
        int pad_h, int pad_w, int dilation_h, int dilation_w, float *data_im){
    // We are going to launch channels * height * width kernels, each
    // kernel responsible for adding up the taps that read a single pixel.
    int height_col = (height + 2 * pad_h - dilation_h * (ksize_h - 1) - 1) / stride_h + 1;
    int width_col = (width + 2 * pad_w - dilation_w * (ksize_w - 1) - 1) / stride_w + 1;
    int num_kernels = channels * height * width;
    col2im_gpu_kernel<<<(num_kernels+BLOCK-1)/BLOCK,
        BLOCK>>>(
                num_kernels, data_col, height, width, ksize_h, ksize_w,
                pad_h, pad_w, stride_h, stride_w, dilation_h, dilation_w,
                height_col, width_col, data_im);
}

void col2im_gpu(float *data_col,
        int channels, int height, int width,
        int ksize, int stride, int pad, float *data_im){
    col2im_gpu_ext(data_col, channels, height, width,
            ksize, ksize, stride, stride, pad, pad, 1, 1, data_im);
}
