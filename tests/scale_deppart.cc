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

// Tests images and preimages under scale transforms against a brute-force
// point-by-point reference. Covers the per-rectangle path (separable
// transforms: refine, coarsen, dilate, shift, per-dimension mixes, constant
// dimensions) and the point-by-point path (gapped, reflected, permuted and
// dimension-changing transforms), dense and sparse spaces, negative
// coordinates, and a level dimension (4D) when available.

#include "realm.h"
#include "realm/cmdline.h"

#include <cassert>
#include <climits>
#include <cmath>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

using namespace Realm;

Logger log_app("app");

enum
{
  MAIN_TASK = Processor::TASK_ID_FIRST_AVAILABLE + 0,
};

static int num_failures = 0;
static int num_checks = 0;

// ---------------------------------------------------------------------------
// reference implementation, written independently of the code under test:
//  floor division through double precision math (exact for the small values
//  used here)

static long long ref_floor_div(long long a, long long b)
{
  return static_cast<long long>(
      std::floor(static_cast<double>(a) / static_cast<double>(b)));
}

template <int M, int N, typename T>
static void ref_image(const ScaleTransform<M, N, T> &xf, const Point<N, T> &p,
                      long long lo[M], long long hi[M])
{
  for(int i = 0; i < M; i++) {
    long long acc = 0;
    for(int j = 0; j < N; j++)
      acc += static_cast<long long>(xf.transform[i][j]) * static_cast<long long>(p[j]);
    lo[i] = ref_floor_div(acc + xf.extent.lo[i], xf.divisor[i]);
    hi[i] = ref_floor_div(acc + xf.extent.hi[i], xf.divisor[i]);
  }
}

template <int N, typename T>
static std::vector<long long> key(const Point<N, T> &p)
{
  std::vector<long long> k(N);
  for(int i = 0; i < N; i++)
    k[i] = p[i];
  return k;
}

template <int N, typename T>
static std::set<std::vector<long long>> points_of(IndexSpace<N, T> is)
{
  std::set<std::vector<long long>> result;
  for(IndexSpaceIterator<N, T> it(is); it.valid; it.step())
    for(PointInRectIterator<N, T> pir(it.rect); pir.valid; pir.step())
      result.insert(key(pir.p));
  return result;
}

// enumerate every integer point of the wide box [lo, hi] (small boxes only)
template <int N, typename T, typename F>
static void for_each_in_box(const long long lo[N], const long long hi[N], F fn)
{
  for(int i = 0; i < N; i++)
    if(lo[i] > hi[i])
      return;
  Rect<N, T> box;
  for(int i = 0; i < N; i++) {
    box.lo[i] = static_cast<T>(lo[i]);
    box.hi[i] = static_cast<T>(hi[i]);
  }
  for(PointInRectIterator<N, T> pir(box); pir.valid; pir.step())
    fn(pir.p);
}

template <int N, typename T>
static IndexSpace<N, T> make_space(const std::vector<Rect<N, T>> &rects)
{
  if(rects.empty())
    return IndexSpace<N, T>::make_empty();
  if(rects.size() == 1)
    return IndexSpace<N, T>(rects[0]);
  IndexSpace<N, T> is(rects);
  is.make_valid().wait();
  return is;
}

static void report(const std::string &what, size_t idx,
                   const std::set<std::vector<long long>> &expected,
                   const std::set<std::vector<long long>> &actual)
{
  num_checks++;
  if(expected == actual)
    return;
  num_failures++;
  size_t missing = 0, extra = 0;
  for(const auto &p : expected)
    if(!actual.count(p))
      missing++;
  for(const auto &p : actual)
    if(!expected.count(p))
      extra++;
  log_app.error() << "FAIL " << what << " [" << idx << "]: expected " << expected.size()
                  << " points, got " << actual.size() << " (" << missing << " missing, "
                  << extra << " extra)";
}

// check images of 'sources' (in the N-dim space) into 'parent' (M-dim)
template <int M, int N, typename T>
static void check_image(const std::string &name, const ScaleTransform<M, N, T> &xf,
                        IndexSpace<M, T> parent,
                        const std::vector<IndexSpace<N, T>> &sources,
                        const std::vector<IndexSpace<M, T>> &masks = {})
{
  std::vector<IndexSpace<M, T>> images;
  if(masks.empty()) {
    parent.create_subspaces_by_image(xf, sources, images, ProfilingRequestSet()).wait();
  } else {
    const DomainTransform<M, T, N, T> transform(xf);
    parent
        .create_subspaces_by_image_with_difference(transform, sources, masks, images,
                                                   ProfilingRequestSet())
        .wait();
  }
  assert(images.size() == sources.size());
  for(size_t i = 0; i < sources.size(); i++) {
    std::set<std::vector<long long>> expected;
    for(IndexSpaceIterator<N, T> it(sources[i]); it.valid; it.step()) {
      for(PointInRectIterator<N, T> pir(it.rect); pir.valid; pir.step()) {
        long long lo[M], hi[M];
        ref_image(xf, pir.p, lo, hi);
        for_each_in_box<M, T>(lo, hi, [&](const Point<M, T> &y) {
          if(parent.contains(y) && (masks.empty() || !masks[i].contains(y)))
            expected.insert(key(y));
        });
      }
    }
    images[i].make_valid().wait();
    report("image " + name, i, expected, points_of(images[i]));
    images[i].destroy();
  }
}

// check preimages of 'targets' (in the M-dim space) within 'parent' (N-dim)
template <int M, int N, typename T>
static void check_preimage(const std::string &name, const ScaleTransform<M, N, T> &xf,
                           IndexSpace<N, T> parent,
                           const std::vector<IndexSpace<M, T>> &targets)
{
  std::vector<IndexSpace<N, T>> preimages;
  parent.create_subspaces_by_preimage(xf, targets, preimages, ProfilingRequestSet())
      .wait();
  assert(preimages.size() == targets.size());
  for(size_t i = 0; i < targets.size(); i++) {
    std::set<std::vector<long long>> expected;
    for(IndexSpaceIterator<N, T> it(parent); it.valid; it.step()) {
      for(PointInRectIterator<N, T> pir(it.rect); pir.valid; pir.step()) {
        long long lo[M], hi[M];
        ref_image(xf, pir.p, lo, hi);
        bool hit = false;
        for_each_in_box<M, T>(lo, hi, [&](const Point<M, T> &y) {
          if(!hit && targets[i].contains(y))
            hit = true;
        });
        if(hit)
          expected.insert(key(pir.p));
      }
    }
    preimages[i].make_valid().wait();
    report("preimage " + name, i, expected, points_of(preimages[i]));
    preimages[i].destroy();
  }
}

// ---------------------------------------------------------------------------
// transform builders

template <int N, typename T>
static ScaleTransform<N, N, T> diag(const Point<N, T> &a, const Point<N, T> &lo,
                                    const Point<N, T> &hi, const Point<N, T> &d)
{
  Matrix<N, N, T> m;
  for(int i = 0; i < N; i++)
    for(int j = 0; j < N; j++)
      m[i][j] = (i == j) ? a[i] : 0;
  return ScaleTransform<N, N, T>(m, Rect<N, T>(lo, hi), d);
}

template <int N, typename T>
static ScaleTransform<N, N, T> uniform(T a, T lo, T hi, T d)
{
  return diag<N, T>(Point<N, T>(a), Point<N, T>(lo), Point<N, T>(hi), Point<N, T>(d));
}

// ---------------------------------------------------------------------------
// test suites

// single-point transform values, including floor division of negatives
static void test_point_transform(void)
{
  ScaleTransform<1, 1, int> coarsen = uniform<1, int>(1, 0, 0, 2);
  const int xs[] = {-5, -4, -3, -2, -1, 0, 1, 2, 3};
  const int want[] = {-3, -2, -2, -1, -1, 0, 0, 1, 1};
  for(size_t i = 0; i < sizeof(xs) / sizeof(xs[0]); i++) {
    Rect<1, int> r = coarsen[Point<1, int>(xs[i])];
    num_checks++;
    if((r.lo[0] != want[i]) || (r.hi[0] != want[i])) {
      num_failures++;
      log_app.error() << "FAIL coarsen(" << xs[i] << ") = " << r << ", want " << want[i];
    }
  }
  ScaleTransform<1, 1, int> refine = uniform<1, int>(2, 0, 1, 1);
  Rect<1, int> r = refine[Point<1, int>(-3)];
  num_checks++;
  if((r.lo[0] != -6) || (r.hi[0] != -5)) {
    num_failures++;
    log_app.error() << "FAIL refine(-3) = " << r << ", want [-6,-5]";
  }
}

template <typename T>
static void test_1d(void)
{
  typedef Rect<1, T> R;
  typedef Point<1, T> P;
  IndexSpace<1, T> coarse(R(P(-8), P(7)));
  IndexSpace<1, T> fine(R(P(-16), P(15)));
  IndexSpace<1, T> fine_sparse =
      make_space<1, T>({R(P(-16), P(-9)), R(P(-3), P(4)), R(P(10), P(15))});

  std::vector<IndexSpace<1, T>> coarse_parts = {
      IndexSpace<1, T>(R(P(-8), P(-5))),
      make_space<1, T>({R(P(-3), P(-2)), R(P(1), P(3))}), IndexSpace<1, T>(R(P(6), P(7))),
      IndexSpace<1, T>::make_empty()};
  std::vector<IndexSpace<1, T>> fine_parts = {
      IndexSpace<1, T>(R(P(-16), P(-11))),
      make_space<1, T>({R(P(-5), P(-1)), R(P(3), P(8))}),
      IndexSpace<1, T>(R(P(13), P(15)))};

  for(T r = 2; r <= 4; r += 2) {
    std::string rs = std::to_string(r);
    ScaleTransform<1, 1, T> refine = uniform<1, T>(r, 0, r - 1, 1);
    ScaleTransform<1, 1, T> coarsen = uniform<1, T>(1, 0, 0, r);
    check_image("1d refine r=" + rs, refine, fine, coarse_parts);
    check_image("1d refine sparse parent r=" + rs, refine, fine_sparse, coarse_parts);
    check_image("1d coarsen r=" + rs, coarsen, coarse, fine_parts);
    check_preimage("1d refine r=" + rs, refine, coarse, fine_parts);
    check_preimage("1d coarsen r=" + rs, coarsen, fine, coarse_parts);
    check_preimage("1d coarsen sparse parent r=" + rs, coarsen, fine_sparse,
                   coarse_parts);
  }
  for(T g = 1; g <= 2; g++) {
    ScaleTransform<1, 1, T> dilate = uniform<1, T>(1, -g, g, 1);
    check_image("1d dilate g=" + std::to_string(g), dilate, coarse, coarse_parts);
    check_preimage("1d dilate g=" + std::to_string(g), dilate, coarse, coarse_parts);
  }
  // gapped: x -> 3x (strided image, point-by-point path)
  ScaleTransform<1, 1, T> stride = uniform<1, T>(3, 0, 0, 1);
  check_image("1d stride 3", stride, fine, coarse_parts);
  check_preimage("1d stride 3", stride, coarse, fine_parts);
  // reflect: x -> -x (negative coefficient, point-by-point path)
  ScaleTransform<1, 1, T> reflect = uniform<1, T>(-1, 0, 0, 1);
  check_image("1d reflect", reflect, coarse, coarse_parts);
  check_preimage("1d reflect", reflect, coarse, coarse_parts);
  // constant: every x maps to [-2, 1]
  ScaleTransform<1, 1, T> constant = uniform<1, T>(0, -4, 2, 2);
  check_image("1d constant", constant, coarse, coarse_parts);
  check_preimage("1d constant", constant, coarse, coarse_parts);
}

// These values exceed the precision of the floating-point reference. The
// transform is the identity, so we know the exact result without enumerating it.
static void test_coordinate_limits()
{
  using P = Point<1, long long>;
  using R = Rect<1, long long>;
  using IS = IndexSpace<1, long long>;
  auto check_identity = [](long long x, long long factor) {
    const auto xf = uniform<1, long long>(factor, 0, 0, factor);
    const P p(x);
    const R bounds(p, p);
    const IS parent(bounds);
    const std::vector<IS> input{parent};
    std::vector<IS> images, preimages;
    parent.create_subspaces_by_image(xf, input, images, ProfilingRequestSet()).wait();
    parent.create_subspaces_by_preimage(xf, input, preimages, ProfilingRequestSet())
        .wait();
    images[0].make_valid().wait();
    preimages[0].make_valid().wait();
    const StructuredTransform<1, long long, 1, long long> structured(xf);
    num_checks++;
    if(xf[p] != bounds || structured.scale_rect(p) != bounds || !images[0].contains(p) ||
       !preimages[0].contains(p)) {
      num_failures++;
      log_app.error() << "FAIL identity at " << x << " with factor " << factor;
    }
    images[0].destroy();
    preimages[0].destroy();
  };
  check_identity(LLONG_MIN, 1);
  check_identity(LLONG_MAX, 1);
#if defined(__SIZEOF_INT128__)
  check_identity(1LL << 62, 2);
  check_identity(LLONG_MIN, LLONG_MAX);
  check_identity(LLONG_MAX, LLONG_MAX);
#endif
}

static void test_difference()
{
  using P = Point<1>;
  using R = Rect<1>;
  using IS = IndexSpace<1>;
  const IS parent(R(P(0), P(4)));
  const IS interior(R(P(1), P(3)));
  IS sparse = make_space<1, int>({R(P(0), P(0)), R(P(3), P(3))});
  const std::vector<IS> sources{parent, IS::make_empty(), parent, parent, parent};
  const std::vector<IS> masks{interior, parent, sparse, parent, IS::make_empty()};
  check_image("identity difference", uniform<1, int>(1, 0, 0, 1), parent, sources, masks);
  check_image("reflected difference", uniform<1, int>(-1, 4, 4, 1), parent, sources,
              masks);
  // A sparse mask may still be under construction when the image is launched.
  // Use a translation here to exercise the other structured image path too.
  const UserEvent ready = UserEvent::create_user_event();
  std::vector<IS> deferred, images;
  const std::vector<IS> mask_sources{interior};
  const Event mask_done = parent.create_subspaces_by_image(
      uniform<1, int>(1, 0, 0, 1), mask_sources, deferred, ProfilingRequestSet(), ready);
  const DomainTransform<1, int, 1, int> identity(TranslationTransform<1>(P(0)));
  const std::vector<IS> input{parent};
  const Event image_done = parent.create_subspaces_by_image_with_difference(
      identity, input, deferred, images, ProfilingRequestSet());
  ready.trigger();
  Event::merge_events(mask_done, image_done).wait();
  images[0].make_valid().wait();
  report("deferred mask", 0, {{0}, {4}}, points_of(images[0]));
  images[0].destroy();
  deferred[0].destroy();
  sparse.destroy();
}

#if REALM_MAX_DIM >= 2
static void test_2d(void)
{
  typedef Rect<2> R;
  typedef Point<2> P;
  IndexSpace<2> coarse(R(P(-4, -4), P(7, 7)));
  IndexSpace<2> fine(R(P(-8, -8), P(15, 15)));
  // fine level with a hole in the middle
  IndexSpace<2> fine_sparse =
      make_space<2, int>({R(P(-8, -8), P(15, -1)), R(P(-8, 0), P(-1, 15)),
                          R(P(8, 0), P(15, 15)), R(P(0, 8), P(7, 15))});

  std::vector<IndexSpace<2>> coarse_parts = {
      IndexSpace<2>(R(P(-4, -4), P(-1, 3))),
      make_space<2, int>({R(P(0, 0), P(2, 1)), R(P(4, 4), P(6, 7))}),
      IndexSpace<2>(R(P(5, -4), P(7, -2))), IndexSpace<2>::make_empty()};
  std::vector<IndexSpace<2>> fine_parts = {
      IndexSpace<2>(R(P(-8, -8), P(-3, 5))),
      make_space<2, int>({R(P(1, 1), P(4, 2)), R(P(9, 9), P(14, 12))}),
      IndexSpace<2>(R(P(15, 15), P(15, 15)))};

  for(int r = 2; r <= 4; r += 2) {
    std::string rs = std::to_string(r);
    ScaleTransform<2, 2, int> refine = uniform<2, int>(r, 0, r - 1, 1);
    ScaleTransform<2, 2, int> coarsen = uniform<2, int>(1, 0, 0, r);
    check_image("2d refine r=" + rs, refine, fine, coarse_parts);
    check_image("2d refine sparse parent r=" + rs, refine, fine_sparse, coarse_parts);
    check_image("2d coarsen r=" + rs, coarsen, coarse, fine_parts);
    check_preimage("2d refine r=" + rs, refine, coarse, fine_parts);
    check_preimage("2d coarsen r=" + rs, coarsen, fine, coarse_parts);
    check_preimage("2d coarsen sparse parent r=" + rs, coarsen, fine_sparse,
                   coarse_parts);
  }
  ScaleTransform<2, 2, int> dilate = uniform<2, int>(1, -1, 1, 1);
  check_image("2d dilate", dilate, coarse, coarse_parts);
  check_image("2d halo", dilate, coarse, coarse_parts, coarse_parts);
  check_preimage("2d dilate", dilate, coarse, coarse_parts);
  ScaleTransform<2, 2, int> shift = uniform<2, int>(1, 3, 3, 1);
  check_image("2d shift", shift, coarse, coarse_parts);
  check_preimage("2d shift", shift, coarse, coarse_parts);
  // per-dimension mix: refine x by 2, dilate y by 1
  ScaleTransform<2, 2, int> mixed = diag<2, int>(P(2, 1), P(0, -1), P(1, 1), P(1, 1));
  check_image("2d mixed", mixed, fine, coarse_parts);
  check_preimage("2d mixed", mixed, coarse, fine_parts);
  // gapped in one dimension: point-by-point path
  ScaleTransform<2, 2, int> gapped = diag<2, int>(P(2, 1), P(0, 0), P(0, 0), P(1, 1));
  check_image("2d gapped", gapped, fine, coarse_parts);
  check_preimage("2d gapped", gapped, coarse, fine_parts);
  // reflect: point-by-point path
  ScaleTransform<2, 2, int> reflect = uniform<2, int>(-1, 0, 1, 1);
  check_image("2d reflect", reflect, coarse, coarse_parts);
  check_preimage("2d reflect", reflect, coarse, coarse_parts);
  // transpose with a range: point-by-point path
  Matrix<2, 2, int> swap;
  swap[0][0] = 0;
  swap[0][1] = 1;
  swap[1][0] = 1;
  swap[1][1] = 0;
  ScaleTransform<2, 2, int> transpose(swap, R(P(0, 0), P(1, 0)), P(1, 1));
  check_image("2d transpose", transpose, coarse, coarse_parts);
  check_preimage("2d transpose", transpose, coarse, coarse_parts);
}

// a transform between spaces of different dimension (point-by-point path)
static void test_2d_to_1d(void)
{
  Matrix<1, 2, int> m;
  m[0][0] = 1;
  m[0][1] = 2;
  ScaleTransform<1, 2, int> proj(m, Rect<1>(Point<1>(0), Point<1>(1)), Point<1>(2));
  IndexSpace<1> line(Rect<1>(Point<1>(-10), Point<1>(10)));
  IndexSpace<2> plane(Rect<2>(Point<2>(-3, -3), Point<2>(3, 3)));
  std::vector<IndexSpace<2>> plane_parts = {
      IndexSpace<2>(Rect<2>(Point<2>(-3, -3), Point<2>(0, 3))),
      IndexSpace<2>(Rect<2>(Point<2>(1, 2), Point<2>(3, 3)))};
  std::vector<IndexSpace<1>> line_parts = {
      IndexSpace<1>(Rect<1>(Point<1>(-10), Point<1>(-1))),
      IndexSpace<1>(Rect<1>(Point<1>(2), Point<1>(4)))};
  check_image("2d->1d", proj, line, plane_parts);
  check_preimage("2d->1d", proj, plane, line_parts);
}
#endif

#if REALM_MAX_DIM >= 3
static void test_3d(void)
{
  typedef Rect<3> R;
  typedef Point<3> P;
  IndexSpace<3> coarse(R(P(-2, -2, -2), P(3, 3, 3)));
  IndexSpace<3> fine(R(P(-4, -4, -4), P(7, 7, 7)));
  std::vector<IndexSpace<3>> coarse_parts = {
      IndexSpace<3>(R(P(-2, -2, -2), P(0, 3, 1))),
      make_space<3, int>({R(P(1, 1, 1), P(2, 2, 2)), R(P(3, -2, 0), P(3, 0, 3))})};
  std::vector<IndexSpace<3>> fine_parts = {
      IndexSpace<3>(R(P(-4, -4, -4), P(-1, 2, 0))),
      make_space<3, int>({R(P(3, 3, 3), P(4, 5, 4)), R(P(6, -4, 1), P(7, 0, 7))})};
  ScaleTransform<3, 3, int> refine = uniform<3, int>(2, 0, 1, 1);
  ScaleTransform<3, 3, int> coarsen = uniform<3, int>(1, 0, 0, 2);
  ScaleTransform<3, 3, int> dilate = uniform<3, int>(1, -1, 1, 1);
  check_image("3d refine", refine, fine, coarse_parts);
  check_image("3d coarsen", coarsen, coarse, fine_parts);
  check_image("3d dilate", dilate, coarse, coarse_parts);
  check_preimage("3d refine", refine, coarse, fine_parts);
  check_preimage("3d coarsen", coarsen, fine, coarse_parts);
}
#endif

#if REALM_MAX_DIM >= 4
// level as the leading dimension: (l, x, y, z)
static void test_4d_levels(void)
{
  typedef Rect<4> R;
  typedef Point<4> P;
  // level 0 spans [0,3]^3, level 1 spans [0,7]^3 (a sub-box of it is refined)
  IndexSpace<4> hierarchy = make_space<4, int>(
      {R(P(0, 0, 0, 0), P(0, 3, 3, 3)), R(P(1, 2, 2, 2), P(1, 5, 5, 5))});
  std::vector<IndexSpace<4>> level0_parts = {
      IndexSpace<4>(R(P(0, 0, 0, 0), P(0, 1, 3, 3))),
      IndexSpace<4>(R(P(0, 2, 0, 0), P(0, 3, 3, 3)))};
  std::vector<IndexSpace<4>> level1_parts = {
      IndexSpace<4>(R(P(1, 2, 2, 2), P(1, 3, 5, 5))),
      IndexSpace<4>(R(P(1, 4, 2, 2), P(1, 5, 5, 5)))};
  // refine: level l -> l + 1, space x -> [2x, 2x + 1]
  ScaleTransform<4, 4, int> refine =
      diag<4, int>(P(1, 2, 2, 2), P(1, 0, 0, 0), P(1, 1, 1, 1), P(1, 1, 1, 1));
  // coarsen: level l -> l - 1, space x -> floor(x / 2)
  ScaleTransform<4, 4, int> coarsen =
      diag<4, int>(P(1, 1, 1, 1), P(-1, 0, 0, 0), P(-1, 0, 0, 0), P(1, 2, 2, 2));
  // ghosts on the same level
  ScaleTransform<4, 4, int> dilate =
      diag<4, int>(P(1, 1, 1, 1), P(0, -1, -1, -1), P(0, 1, 1, 1), P(1, 1, 1, 1));
  check_image("4d refine", refine, hierarchy, level0_parts);
  check_image("4d coarsen", coarsen, hierarchy, level1_parts);
  check_image("4d dilate", dilate, hierarchy, level1_parts);
  check_preimage("4d refine", refine, hierarchy, level1_parts);
  check_preimage("4d coarsen", coarsen, hierarchy, level0_parts);
}
#endif

void main_task(const void *args, size_t arglen, const void *userdata, size_t userlen,
               Processor p)
{
  test_point_transform();
  test_1d<int>();
  test_1d<long long>();
  test_coordinate_limits();
  test_difference();
#if REALM_MAX_DIM >= 2
  test_2d();
  test_2d_to_1d();
#endif
#if REALM_MAX_DIM >= 3
  test_3d();
#endif
#if REALM_MAX_DIM >= 4
  test_4d_levels();
#endif

  if(num_failures == 0)
    printf("scale_deppart: all %d checks passed\n", num_checks);
  else
    printf("scale_deppart: %d of %d checks failed\n", num_failures, num_checks);
  fflush(stdout);
  Runtime::get_runtime().shutdown(Event::NO_EVENT, (num_failures == 0) ? 0 : 1);
}

int main(int argc, char **argv)
{
  Runtime rt;
  rt.init(&argc, &argv);
  rt.register_task(MAIN_TASK, main_task);

  Processor p = Machine::ProcessorQuery(Machine::get_machine())
                    .only_kind(Processor::LOC_PROC)
                    .first();
  assert(p.exists());
  rt.collective_spawn(p, MAIN_TASK, 0, 0);
  return rt.wait_for_shutdown();
}
