/*
 * Copyright 2025 Stanford University, NVIDIA Corporation
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// rectangle arithmetic for images and preimages under scale transforms
//
// A scale transform maps a source point x to the destination rectangle
//   [floor((A x + lo) / d), floor((A x + hi) / d)]
// (see ScaleTransform in realm/indexspace.h). When A is square and diagonal
// with non-negative entries, the transform acts on each dimension
// independently and images and preimages of rectangles can be computed in
// closed form, one rectangle at a time, instead of point by point.
//
// Intermediate bounds are clipped against
// rectangles of the destination (image) or source (preimage) space before
// being converted back to the coordinate type of that space.

#ifndef REALM_DEPPART_SCALE_H
#define REALM_DEPPART_SCALE_H

#include "realm/indexspace.h"

#include <climits>

namespace Realm {

  namespace ScaleDeppart {

    using ScaleTransformHelpers::add;
    using ScaleTransformHelpers::ceil_div;
    using ScaleTransformHelpers::floor_div;
    using ScaleTransformHelpers::multiply;
    using ScaleTransformHelpers::Wide;

    template <int N>
    struct WideRect {
      Wide lo[N];
      Wide hi[N];

      bool empty(void) const
      {
        for(int i = 0; i < N; i++)
          if(lo[i] > hi[i])
            return true;
        return false;
      }
    };

    template <int N, typename T>
    inline WideRect<N> widen(const Rect<N, T> &r)
    {
      WideRect<N> result;
      for(int i = 0; i < N; i++) {
        result.lo[i] = static_cast<long long>(r.lo[i]);
        result.hi[i] = static_cast<long long>(r.hi[i]);
      }
      return result;
    }

    // intersect a wide rectangle with a rectangle of the target space and
    //  return the result in the coordinate type of that space
    template <int N, typename T>
    inline Rect<N, T> clip(const WideRect<N> &r, const Rect<N, T> &bounds)
    {
      Rect<N, T> result;
      for(int i = 0; i < N; i++) {
        const long long blo = static_cast<long long>(bounds.lo[i]);
        const long long bhi = static_cast<long long>(bounds.hi[i]);
        const Wide lo = (r.lo[i] > blo) ? r.lo[i] : blo;
        const Wide hi = (r.hi[i] < bhi) ? r.hi[i] : bhi;
        if(lo > hi) {
          // empty: return the canonical empty rectangle
          return Rect<N, T>::make_empty();
        }
        result.lo[i] = static_cast<T>(lo);
        result.hi[i] = static_cast<T>(hi);
      }
      return result;
    }

    template <int N>
    inline bool overlaps(const WideRect<N> &a, const WideRect<N> &b)
    {
      for(int i = 0; i < N; i++)
        if((a.lo[i] > b.hi[i]) || (b.lo[i] > a.hi[i]))
          return false;
      return true;
    }

    // true when the transform is square and diagonal with non-negative
    //  entries, so that it acts on each dimension independently
    template <int ND, typename TD, int NS, typename TS>
    inline bool is_separable(const StructuredTransform<ND, TD, NS, TS> &t)
    {
      if constexpr(ND != NS) {
        return false;
      } else {
        for(int i = 0; i < ND; i++) {
          if(static_cast<long long>(t.divisor[i]) <= 0)
            return false;
          if(static_cast<long long>(t.transform_matrix[i][i]) < 0)
            return false;
          for(int j = 0; j < NS; j++)
            if((i != j) && (t.transform_matrix[i][j] != 0))
              return false;
        }
        return true;
      }
    }

    // true when the image of every rectangle is a rectangle: the transform
    //  is separable and, in each dimension, the per-point ranges of
    //  consecutive source points leave no gap (a <= hi - lo + d)
    template <int ND, typename TD, int NS, typename TS>
    inline bool image_preserves_rects(const StructuredTransform<ND, TD, NS, TS> &t)
    {
      if(!is_separable(t))
        return false;
      for(int i = 0; i < ND; i++) {
        const long long a = static_cast<long long>(t.transform_matrix[i][i]);
        // Compare a - divisor to the nonnegative extent width. Unsigned
        // subtraction also handles an extent spanning the full signed range.
        const long long d = static_cast<long long>(t.divisor[i]);
        const auto width = static_cast<unsigned long long>(t.extent_hi[i]) -
                           static_cast<unsigned long long>(t.offset[i]);
        if(a > d && static_cast<unsigned long long>(a - d) > width)
          return false;
      }
      return true;
    }

    // the destination rectangle for a single source point
    template <int ND, typename TD, int NS, typename TS, typename TP>
    inline WideRect<ND> point_image(const StructuredTransform<ND, TD, NS, TS> &t,
                                    const Point<NS, TP> &p)
    {
      WideRect<ND> result;
      ScaleTransformHelpers::apply(t.transform_matrix, t.offset, t.extent_hi, t.divisor,
                                   p, result.lo, result.hi);
      return result;
    }

    // the image of a source rectangle (requires image_preserves_rects)
    template <int ND, typename TD, int NS, typename TS, typename TR>
    inline WideRect<ND> rect_image(const StructuredTransform<ND, TD, NS, TS> &t,
                                   const Rect<NS, TR> &r)
    {
      WideRect<ND> result;
      if constexpr(ND == NS) {
        for(int i = 0; i < ND; i++) {
          const long long a = static_cast<long long>(t.transform_matrix[i][i]);
          const long long d = static_cast<long long>(t.divisor[i]);
          result.lo[i] = floor_div(add(multiply(a, r.lo[i]), t.offset[i]), d);
          result.hi[i] = floor_div(add(multiply(a, r.hi[i]), t.extent_hi[i]), d);
        }
      } else {
        REALM_ASSERT(false && "rect_image requires a separable transform");
      }
      return result;
    }

    inline Wide subtract_offset(Wide value, long long offset)
    {
#if !defined(__SIZEOF_INT128__)
      REALM_ASSERT(offset >= 0 ? value >= LLONG_MIN + offset
                               : value <= LLONG_MAX + offset);
#endif
      return value - offset;
    }

    // the preimage of a destination rectangle: all source points x whose
    //  destination rectangle intersects 'r' (requires is_separable)
    template <int ND, typename TD, int NS, typename TS, typename TR>
    inline WideRect<NS> rect_preimage(const StructuredTransform<ND, TD, NS, TS> &t,
                                      const Rect<ND, TR> &r)
    {
      WideRect<NS> result;
      if constexpr(ND == NS) {
        for(int i = 0; i < NS; i++) {
          const long long a = static_cast<long long>(t.transform_matrix[i][i]);
          const long long b = static_cast<long long>(t.offset[i]);
          const long long c = static_cast<long long>(t.extent_hi[i]);
          const long long d = static_cast<long long>(t.divisor[i]);
          const long long rlo = static_cast<long long>(r.lo[i]);
          const long long rhi = static_cast<long long>(r.hi[i]);
          if(a == 0) {
            // every source point maps to the same range in this dimension
            if((floor_div(b, d) <= rhi) && (floor_div(c, d) >= rlo)) {
              result.lo[i] = LLONG_MIN;
              result.hi[i] = LLONG_MAX;
            } else {
              result.lo[i] = 1;
              result.hi[i] = 0;
            }
          } else {
            // floor((a x + b) / d) <= rhi  <=>  x <= floor((d (rhi + 1) - b - 1) / a)
            // floor((a x + c) / d) >= rlo  <=>  x >= ceil((d rlo - c) / a)
            result.lo[i] = ceil_div(subtract_offset(multiply(d, rlo), c), a);
            result.hi[i] = floor_div(subtract_offset(add(multiply(d, rhi), d - 1), b), a);
          }
        }
      } else {
        REALM_ASSERT(false && "rect_preimage requires a separable transform");
      }
      return result;
    }

  }; // namespace ScaleDeppart

}; // namespace Realm

#endif // REALM_DEPPART_SCALE_H
