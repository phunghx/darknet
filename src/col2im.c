#include <stdio.h>
#include <math.h>
#include "col2im.h"
void col2im_add_pixel(float *im, int height, int width, int channels,
                        int row, int col, int channel, int pad, float val)
{
    row -= pad;
    col -= pad;

    if (row < 0 || col < 0 ||
        row >= height || col >= width) return;
    im[col + width*(row + height*channel)] += val;
}
//This one might be too, can't remember.
//
// The twin of im2col_cpu_ext: every column entry is added back to the input
// pixel it was read from, (h*stride_h - pad_h + h_offset*dilation_h,
// w*stride_w - pad_w + w_offset*dilation_w).
void col2im_cpu_ext(float* data_col,
         int channels,  int height,  int width,
         int ksize_h,  int ksize_w, int stride_h, int stride_w,
         int pad_h, int pad_w, int dilation_h, int dilation_w, float* data_im)
{
    int c,h,w;
    int height_col = (height + 2*pad_h - dilation_h*(ksize_h - 1) - 1) / stride_h + 1;
    int width_col = (width + 2*pad_w - dilation_w*(ksize_w - 1) - 1) / stride_w + 1;

    int channels_col = channels * ksize_h * ksize_w;
    for (c = 0; c < channels_col; ++c) {
        int w_offset = c % ksize_w;
        int h_offset = (c / ksize_w) % ksize_h;
        int c_im = c / ksize_w / ksize_h;
        for (h = 0; h < height_col; ++h) {
            for (w = 0; w < width_col; ++w) {
                int im_row = h_offset * dilation_h + h * stride_h - pad_h;
                int im_col = w_offset * dilation_w + w * stride_w - pad_w;
                int col_index = (c * height_col + h) * width_col + w;
                double val = data_col[col_index];
                col2im_add_pixel(data_im, height, width, channels,
                        im_row, im_col, c_im, 0, val);
            }
        }
    }
}

void col2im_cpu(float* data_col,
         int channels,  int height,  int width,
         int ksize,  int stride, int pad, float* data_im) 
{
    col2im_cpu_ext(data_col, channels, height, width,
            ksize, ksize, stride, stride, pad, pad, 1, 1, data_im);
}

