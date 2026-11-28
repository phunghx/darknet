#ifndef IM2COL_H
#define IM2COL_H

void im2col_cpu(float* data_im,
        int channels, int height, int width,
        int ksize, int stride, int pad, float* data_col);

// Per-axis kernel size, stride, padding and dilation; im2col_cpu is the square,
// undilated case of it.
void im2col_cpu_ext(float* data_im,
        int channels, int height, int width,
        int ksize_h, int ksize_w, int stride_h, int stride_w,
        int pad_h, int pad_w, int dilation_h, int dilation_w, float* data_col);

#ifdef GPU

void im2col_gpu(float *im,
         int channels, int height, int width,
         int ksize, int stride, int pad,float *data_col);

void im2col_gpu_ext(float *im,
         int channels, int height, int width,
         int ksize_h, int ksize_w, int stride_h, int stride_w,
         int pad_h, int pad_w, int dilation_h, int dilation_w, float *data_col);

#endif
#endif
