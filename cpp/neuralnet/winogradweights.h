#ifndef NEURALNET_WINOGRADWEIGHTS_H_
#define NEURALNET_WINOGRADWEIGHTS_H_

#include "../core/test.h"
#include "../neuralnet/desc.h"
#include <vector>

namespace WinogradWeights {
  // Each row is transformed before the columns. Preserve the original FP32
  // subexpressions and double precision constants in the six-element transform.
  inline void transform(int kernel, int tile, float& a, float& b, float& c, float& d, float& e, float& f) {
    const float x = a, y = b, z = c;
    if(tile == 4) {
      a = x;
      b = 0.5f * (x + y + z);
      c = 0.5f * (x - y + z);
      d = z;
    }
    else if(kernel == 3) {
      a = 0.25f * x;
      b = (float)((1.0 / 6.0) * (-x - y - z));
      c = (float)((1.0 / 6.0) * (-x + y - z));
      d = (float)((1.0 / 24.0) * (x + 2.0*y + 4.0*z));
      e = (float)((1.0 / 24.0) * (x - 2.0*y + 4.0*z));
      f = 1.0f * z;
    }
    else {
      const float p = d, q = e;
      a = 0.25f * x;
      b = (float)((1.0 / 6.0) * (-x - y - z - p - q));
      c = (float)((1.0 / 6.0) * (-x + y - z + p - q));
      d = (float)((1.0 / 24.0) * (x + 2.0*y + 4.0*z + 8.0*p + 16.0*q));
      e = (float)((1.0 / 24.0) * (x - 2.0*y + 4.0*z - 8.0*p + 16.0*q));
      f = 1.0f * q;
    }
  }

  // Host-side layout [tileY, tileX, input channel, output channel].
  inline std::vector<float> pack(const ConvLayerDesc& desc, int tx, int ty, int inStride, int outStride) {
    const int k = desc.convXSize;
    testAssert(k == desc.convYSize && (k == 3 || k == 5));
    testAssert((tx == 6 || (k == 3 && tx == 4)) && (ty == 6 || (k == 3 && ty == 4)));
    testAssert(inStride >= desc.inChannels && outStride >= desc.outChannels);
    std::vector<float> result((size_t)tx * ty * inStride * outStride);
    for(int oc = 0; oc < outStride; oc++) {
      for(int ic = 0; ic < inStride; ic++) {
        float t[6][6] = {};
        if(oc < desc.outChannels && ic < desc.inChannels) {
          const size_t offset = ((size_t)oc * desc.inChannels + ic) * k * k;
          for(int y = 0; y < k; y++)
            for(int x = 0; x < k; x++)
              t[y][x] = desc.weights[offset + y*k + x];
        }
        for(int y = 0; y < k; y++)
          transform(k,tx,t[y][0],t[y][1],t[y][2],t[y][3],t[y][4],t[y][5]);
        for(int x = 0; x < tx; x++)
          transform(k,ty,t[0][x],t[1][x],t[2][x],t[3][x],t[4][x],t[5][x]);
        for(int y = 0; y < ty; y++)
          for(int x = 0; x < tx; x++)
            result[(((size_t)y*tx + x)*inStride + ic)*outStride + oc] = t[y][x];
      }
    }
    return result;
  }
}
#endif
