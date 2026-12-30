// The jobs that a graphics card does between the matrix products of model/entity.py's networks. model/card.py starts them and says why.
//
// Everything between two products is one kernel. Values lie as [tokens, rows, size]. Weights lie as the products need them (layout in model/card.py), with
// the layers that get the same input side by side. PyTorch's own copy of NVIDIA's compiler builds this text. remote/test_card.py builds the same text for the
// processor and compares every network, its slopes and its steps with PyTorch's.

__device__ __forceinline__ float from_bf16(unsigned short v) { return __uint_as_float((unsigned)v << 16); }
__device__ __forceinline__ unsigned short to_bf16(float v) { unsigned u = __float_as_uint(v); return (u + 0x7fff + (u >> 16 & 1)) >> 16; }  // to the nearest, as PyTorch
#ifdef __CUDACC__
__device__ __forceinline__ float from_fp16(unsigned short v) { float f; asm("{ .reg .f16 h; mov.b16 h, %1; cvt.f32.f16 %0, h; }" : "=f"(f) : "h"(v)); return f; }
__device__ __forceinline__ unsigned short to_fp16(float v) { unsigned short h; asm("{ .reg .f16 h; cvt.rn.f16.f32 h, %1; mov.b16 %0, h; }" : "=h"(h) : "f"(v)); return h; }
#endif

// half: a number as it lies between two kernels. In half precision, bfloat16 or with FP16 float16, or with FULL in full
#ifdef FULL
typedef float half;
__device__ __forceinline__ float get(half v) { return v; }
__device__ __forceinline__ half put(float v) { return v; }
#else
typedef unsigned short half;
#ifdef FP16
#define get from_fp16
#define put to_fp16
#else
#define get from_bf16
#define put to_bf16
#endif
#endif

struct V { float x, y, z; };
__device__ __forceinline__ V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ __forceinline__ V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ __forceinline__ V operator*(V a, float s) { return {a.x * s, a.y * s, a.z * s}; }
__device__ __forceinline__ V by(V a, V b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
__device__ __forceinline__ float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
__device__ __forceinline__ V unit(V a) { return a * (1 / fmaxf(sqrtf(dot(a, a)), 1e-3f)); }
__device__ __forceinline__ float sign(float a) { return a > 0 ? 1.f : a < 0 ? -1.f : 0.f; }

// ---- What the five tokens see: model/sight.py, Sight.for_tokens with path "cars"

#define FAR 5120.f
#define FAST 2300.f
#define RADIUS 93.f
#define GRAVITY 650.f
#define BOUNCE .6f
#define TOP 2044.f
#define PI 3.14159265358979f

__device__ __forceinline__ float distance(V a) { return logf(sqrtf(dot(a, a)) / FAR + .01f); }

struct Fall {  // how high the ball is after t seconds
    float high, up, speed, first, hopping;
    __device__ Fall(float z, float speed) : speed(speed) {
        high = fmaxf(z - RADIUS, 0);
        float landing = sqrtf(speed * speed + 2 * GRAVITY * high);
        first = (speed + landing) / GRAVITY;
        up = BOUNCE * landing;
        hopping = fmaxf(2 * up / GRAVITY / (1 - BOUNCE), 1e-3f);
    }
    __device__ float after(float t) const {
        float left = fmaxf(t - first, 0), share = expf(-.510825624f * floorf(logf(fmaxf(1 - left / hopping, 1e-4f)) / -.510825624f));
        float since = left - hopping * (1 - share), hop = up * share > 40 ? up * share * since - GRAVITY / 2 * since * since : 0;
        float out = (t < first ? high + speed * t - GRAVITY / 2 * t * t : fmaxf(hop, 0)) + RADIUS, top = TOP - RADIUS;
        return fmaxf(out > top ? top - BOUNCE * (out - top) : out, RADIUS);
    }
};

struct Pen {  // writes one number after another, each as a column of its own
    half* to; const float *mean, *scale; int n;
    __device__ __forceinline__ void raw(float v) { *to = put(v); to += n; }
    __device__ __forceinline__ void operator()(float v) { raw((v - *mean++) * *scale++); }
    __device__ __forceinline__ void operator()(V v) { (*this)(v.x); (*this)(v.y); (*this)(v.z); }
    __device__ __forceinline__ void direction(const float* p) {
        float flat = p[0] * p[0] + p[1] * p[1] + 1e-8f;
        (*this)(atan2f(p[1], p[0]) / PI), (*this)(atan2f(p[2], sqrtf(flat)) / (PI / 2)), (*this)(logf(sqrtf(flat + p[2] * p[2]) + .01f));
    }
};

// rows [n, 234]. out: columns of n rows, own car 157, game 57, other car 57, ball 39 and 18 that stay 0, pads 510. mean, scale: of all but the pads.
// looks: counts them, or none
extern "C" __global__ void inputs(const float* rows, const float* mean, const float* scale, half* out, unsigned* looks, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    if (!row && looks) ++*looks;
    float x[64];
    const float* from = rows + 234 * row;
    for (int i = 0; i < 64; i++) x[i] = from[i];
    auto at = [&](int i) { return V{x[i], x[i + 1], x[i + 2]}; };
    V nose = at(9), roof = at(12), right = cross(roof, nose), field = {4096, 6000, 2044};
    auto on_field = [&](V v) { return nose * v.x + right * v.y + roof * v.z; };
    auto from_car = [&](V v) { return V{dot(nose, v), dot(right, v), dot(roof, v)}; };

    float here = 1 - x[46];
    V me = by(at(0), field), my_speed = on_field(at(3)) * FAST, other = me + on_field(at(26)) * FAR, its_speed = my_speed + on_field(at(29)) * FAST;
    V ball = me + on_field(at(48)) * FAR, ball_speed = my_speed + on_field(at(51)) * FAST;

    // Where the ball will be, and by how much both cars would miss it
    const float times[5] = {.25f, .5f, 1, 1.5f, 2}, side = 4096 - RADIUS, end = 5120 - RADIUS;
    Fall fall(ball.z, ball_speed.z);
    float at_end = fminf(fmaxf((end * sign(ball_speed.y) - ball.y) / (fabsf(ball_speed.y) < 1 ? 1 : ball_speed.y), 0), 9);
    bool goal = fabsf(ball.x + ball_speed.x * at_end) < 893 - RADIUS && fall.after(at_end) < 643 - RADIUS;
    V miss[5], seen[5];
    float far_[5], its_far[5];
    for (int k = 0; k < 5; k++) {
        float t = times[k], slowed = t - .015f * t * t;
        V p = {ball.x + ball_speed.x * slowed, ball.y + ball_speed.y * slowed, fall.after(t)};
        float inside = goal && fabsf(p.y) > end ? 0 : 1;
        p.x -= (1 + BOUNCE) * sign(p.x) * fmaxf(fabsf(p.x) - side, 0) * inside;
        p.y -= (1 + BOUNCE) * sign(p.y) * fmaxf(fabsf(p.y) - end, 0) * inside;
        float corner = (1 + BOUNCE) / 2 * fmaxf(fabsf(p.x) + fabsf(p.y) - (8064 - RADIUS * 1.4142f), 0) * inside;
        p.x -= sign(p.x) * corner, p.y -= sign(p.y) * corner;
        auto carried_on = [&](V place, V speed, float wheels) {
            V q = place + speed * t;
            return V{q.x, q.y, fminf(fmaxf(q.z - (wheels < .5f ? GRAVITY / 2 * t * t : 0), 17), TOP)};
        };
        V mine = p - carried_on(me, my_speed, x[16]);
        miss[k] = from_car(mine) * (1 / FAR), seen[k] = from_car(p - me) * (1 / FAR);
        far_[k] = distance(mine), its_far[k] = distance(p - carried_on(other, its_speed, x[42])) * here;
    }

    Pen say = {out + row, mean, scale, n};
    const float larger[3] = {4, 16, 64};
    // The own car
    for (int i = 0; i < 26; i++) say(x[i]);
    for (int k = 0; k < 3; k++) for (int i = 0; i < 26; i += i == 8 ? 12 : 1) say(tanhf(larger[k] * x[i]));
    say.direction(x + 20), say.direction(x + 23);
    for (int k = 0; k < 5; k++) say(miss[k]);
    for (int j = 0; j < 3; j++) for (int k = 0; k < 5; k++) say(V{tanhf(larger[j] * miss[k].x), tanhf(larger[j] * miss[k].y), tanhf(larger[j] * miss[k].z)});
    for (int k = 0; k < 5; k++) say(seen[k]);
    for (int k = 0; k < 5; k++) say(far_[k]);
    // The game, with the moment seen from the field and from a car that stands level
    for (int i = 57; i < 64; i++) say(x[i]);
    V theirs = {0, 5120, 321}, ours = {0, -5120, 321}, share = {1 / 4096.f, 1 / 6000.f, 1 / 2044.f};
    V to_ball = unit(ball - me), to_goal = unit(theirs - ball), to_home = unit(ours - ball), its_way = unit(ball - other);
    V flat = unit(V{nose.x + 1e-6f, nose.y + 1e-6f, 1e-6f});
    auto level = [&](V v) { return V{dot(v, flat), v.y * flat.x - v.x * flat.y, v.z}; };
    say(my_speed * (1 / FAST)), say(by(ball, share)), say(ball_speed * (1 / FAST)), say(by(other, share) * here), say(its_speed * (here / FAST)), say(on_field(at(35)));
    say(distance(ball - me)), say(distance(ball - other) * here), say(distance(other - me) * here), say(distance(ball - theirs));
    say(distance(ball - ours)), say(distance(me - ours)), say(distance(other - theirs) * here);
    say(to_ball), say(to_goal), say(to_home), say(dot(to_ball, to_goal)), say(dot(its_way, to_home) * here), say(dot(unit(my_speed), to_ball));
    say(dot(my_speed - ball_speed, to_ball) / FAST), say(dot(its_speed - ball_speed, its_way) / FAST * here);
    say((me.y - ball.y) / 1000), say((other.y - ball.y) / 1000 * here);
    say(level(ball - me) * (1 / FAR)), say(level(ball_speed - my_speed) * (1 / FAST)), say(level(other - me) * (here / FAR));
    // The other car and the ball
    for (int i = 26; i < 48; i++) say(x[i]);
    for (int k = 0; k < 3; k++) for (int i = 26; i < 35; i++) say(tanhf(larger[k] * x[i]));
    say.direction(x + 26);
    for (int k = 0; k < 5; k++) say(its_far[k]);
    for (int i = 48; i < 57; i++) say(x[i]);
    for (int k = 0; k < 3; k++) for (int i = 48; i < 57; i++) say(tanhf(larger[k] * x[i]));
    say.direction(x + 48);
    // The pads
    say.to += 18 * n;
    for (int k = 0; k < 34; k++) {
        const float* pad = from + 64 + 5 * k;
        float big = pad[0], back = pad[1];
        V place = {pad[2], pad[3], pad[4]};
        float length = sqrtf(dot(place, place)), s = 1 / fmaxf(length, 1e-4f);
        say.raw(big), say.raw(back), say.raw(place.x), say.raw(place.y), say.raw(place.z);
        for (int j = 0; j < 2; j++) say.raw(tanhf(larger[j] * place.x)), say.raw(tanhf(larger[j] * place.y)), say.raw(tanhf(larger[j] * place.z));
        say.raw(place.x * s), say.raw(place.y * s), say.raw(place.z * s), say.raw(logf(length + .01f));
    }
}

// ---- Between two products. Values lie as [tokens, n, size]. A bias [tokens, size] is added here, not by the product, which saves a pass over the memory.

struct __align__(4 * sizeof(half)) Four { half v[4]; };  // what a thread reads and writes at a time

__device__ __forceinline__ float all(float v) {  // the sum over a warp
    for (int k = 16; k; k >>= 1) v += __shfl_xor_sync(~0u, v, k);
    return v;
}

// out = gelu(v + bias)
extern "C" __global__ void act(const Four* v, const float* bias, Four* out, int n, int size, int tokens) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, token = i / (n * (size / 4)), first = i % (size / 4) * 4;
    if (token >= tokens) return;
    Four a = v[i];
    for (int k = 0; k < 4; k++) {
        float x = get(a.v[k]) + bias[token * size + first + k];
        a.v[k] = put(x * (.5f + .5f * erff(x * .707106781f)));
    }
    out[i] = a;
}

// The sum so far, plus what a product adds to it: sum = old + more + bias. told = LayerNorm(sum) * scale + shift. Whatever isn't there is left out.
// One warp for each token of a row
extern "C" __global__ void add_norm(const Four* old, const Four* more, const float* bias, const float* scale, const float* shift, Four* sum, Four* told, int rows, int tokens) {
    const int W = WIDTH / 128;
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32, token = row / rows;
    if (token >= tokens) return;
    float x[W][4], mean = 0, spread = 0;
    for (int w = 0; w < W; w++) {
        int at = row * (WIDTH / 4) + w * 32 + lane;
        Four a, b;
        if (old) a = old[at];
        if (more) b = more[at];
        for (int k = 0; k < 4; k++) {
            x[w][k] = (old ? get(a.v[k]) : 0) + (more ? get(b.v[k]) + bias[token * WIDTH + (w * 32 + lane) * 4 + k] : 0);
            mean += x[w][k];
        }
        if (sum) {
            for (int k = 0; k < 4; k++) a.v[k] = put(x[w][k]);
            sum[at] = a;
        }
    }
    if (!told) return;
    mean = all(mean) / WIDTH;
    for (int w = 0; w < W; w++) for (int k = 0; k < 4; k++) x[w][k] -= mean, spread += x[w][k] * x[w][k];
    spread = 1 / sqrtf(all(spread) / WIDTH + 1e-6f);
    for (int w = 0; w < W; w++) {
        Four b;
        for (int k = 0; k < 4; k++) b.v[k] = put(x[w][k] * spread * scale[(w * 32 + lane) * 4 + k] + shift[(w * 32 + lane) * 4 + k]);
        told[row * (WIDTH / 4) + w * 32 + lane] = b;
    }
}

struct __align__(2 * sizeof(half)) Two { half v[2]; };

// A tokens ask T tokens. ask, key and value lie as [tokens, n, stride], and so do their biases [tokens, stride]. heard [A, n, WIDTH].
// One warp for each head of a row, which has 64 numbers of each token.
// own: the tokens that ask are moves that are written one after another. Then all have the same biases, their own keys and values lie WIDTH and 2 * WIDTH
// numbers behind what they ask, and each also reads the moves before it.
template <int A, int T, bool own> struct Heads {
    enum { E = own ? A - 1 : 0, S = T + E };  // so many own tokens are read, and so many in all
    float q[A][2], k[S][2], v[S][2], qb[A][2], kb[S][2], vb[S][2];

    static __device__ __forceinline__ bool reads(int a, int t) { return t < T || t - T < a; }

    __device__ __forceinline__ void biases(const float* ask, const float* key, const float* value, int at, int ask_stride, int stride) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
#pragma unroll
            for (int a = 0; a < A; a++) qb[a][i] = ask[(own ? 0 : a * ask_stride) + 2 * at + i];
#pragma unroll
            for (int t = 0; t < T; t++) kb[t][i] = key[t * stride + 2 * at + i], vb[t][i] = value[t * stride + 2 * at + i];
#pragma unroll
            for (int t = T; t < S; t++) kb[t][i] = ask[WIDTH + 2 * at + i], vb[t][i] = ask[2 * WIDTH + 2 * at + i];
        }
    }

    static __device__ __forceinline__ void read(const Two* from, const float* bias, float* to) {
        Two x = *from;
        to[0] = get(x.v[0]) + bias[0], to[1] = get(x.v[1]) + bias[1];
    }

    // share[a][t]: how much of what a hears comes from t
    __device__ __forceinline__ void listen(const Two* ask, const Two* key, const Two* value, int row, int at, int n, int ask_stride, int stride, float share[A][S]) {
#pragma unroll
        for (int a = 0; a < A; a++) read(ask + (a * n + row) * (ask_stride / 2) + at, qb[a], q[a]);
#pragma unroll
        for (int t = 0; t < T; t++) read(key + (t * n + row) * (stride / 2) + at, kb[t], k[t]), read(value + (t * n + row) * (stride / 2) + at, vb[t], v[t]);
#pragma unroll
        for (int t = T; t < S; t++) read(ask + ((t - T) * n + row) * (ask_stride / 2) + WIDTH / 2 + at, kb[t], k[t]), read(ask + ((t - T) * n + row) * (ask_stride / 2) + WIDTH + at, vb[t], v[t]);
#pragma unroll
        for (int a = 0; a < A; a++) {
            float most = -1e30f, total = 0;
#pragma unroll
            for (int t = 0; t < S; t++) if (reads(a, t)) share[a][t] = all(q[a][0] * k[t][0] + q[a][1] * k[t][1]) / 8, most = fmaxf(most, share[a][t]);
#pragma unroll
            for (int t = 0; t < S; t++) if (reads(a, t)) share[a][t] = expf(share[a][t] - most), total += share[a][t];
#pragma unroll
            for (int t = 0; t < S; t++) if (reads(a, t)) share[a][t] /= total;
        }
    }
};

template <int A, int T, bool own> __device__ __forceinline__ void attend(const Two* ask, const Two* key, const Two* value, const float* ask_bias, const float* key_bias, const float* value_bias,
                                                                        Two* heard, int n, int ask_stride, int stride) {
    int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, row = warp / (WIDTH / 64), at = warp % (WIDTH / 64) * 32 + threadIdx.x % 32;
    if (row >= n) return;
    typedef Heads<A, T, own> H;
    H h;
    float share[A][H::S];
    h.biases(ask_bias, key_bias, value_bias, at, ask_stride, stride);
    h.listen(ask, key, value, row, at, n, ask_stride, stride, share);
#pragma unroll
    for (int a = 0; a < A; a++) {
        float x = 0, y = 0;
#pragma unroll
        for (int t = 0; t < H::S; t++) if (H::reads(a, t)) x += share[a][t] * h.v[t][0], y += share[a][t] * h.v[t][1];
        heard[(a * n + row) * (WIDTH / 2) + at] = {put(x), put(y)};
    }
}

extern "C" __global__ void attend_all(const Two* ask, const Two* key, const Two* value, const float* ask_bias, const float* key_bias, const float* value_bias, Two* heard, int n, int ask_stride, int stride) {
    attend<5, 5, false>(ask, key, value, ask_bias, key_bias, value_bias, heard, n, ask_stride, stride);
}

extern "C" __global__ void attend_one(const Two* ask, const Two* key, const Two* value, const float* ask_bias, const float* key_bias, const float* value_bias, Two* heard, int n, int ask_stride, int stride) {
    attend<1, 5, false>(ask, key, value, ask_bias, key_bias, value_bias, heard, n, ask_stride, stride);
}

#ifndef WRITES
#define WRITES 4  // moves in a row
#endif

extern "C" __global__ void attend_moves(const Two* ask, const Two* key, const Two* value, const float* ask_bias, const float* key_bias, const float* value_bias, Two* heard, int n, int ask_stride, int stride) {
    attend<WRITES, 5, true>(ask, key, value, ask_bias, key_bias, value_bias, heard, n, ask_stride, stride);
}

// A token for each move: out [1 + moves, n, WIDTH] = old, and for each later move old + more + bias + a turn of its own
extern "C" __global__ void spread(const Four* old, const Four* more, const float* bias, const float* turn, Four* out, int n, int moves) {
    const int quads = WIDTH / 4;
    int i = blockIdx.x * blockDim.x + threadIdx.x, quad = i % quads, row = i / quads % n, move = i / quads / n;
    if (move > moves) return;
    Four a = old[row * quads + quad];
    if (move) {
        Four b = more[((move - 1) * n + row) * quads + quad];
        for (int k = 0; k < 4; k++) a.v[k] = put(get(a.v[k]) + get(b.v[k]) + bias[4 * quad + k] + turn[(move - 1) * WIDTH + 4 * quad + k]);
    }
    out[i] = a;
}

// ---- The move. The largest of the log odds, each with luck of its own (Gumbel), is as likely as its odds say

struct Dice { unsigned a, b, c, d; };

__device__ __forceinline__ Dice roll(unsigned a, unsigned b, unsigned c, unsigned key, unsigned lock) {  // Philox 4x32-10
    unsigned d = 0;
    for (int i = 0; i < 10; i++, key += 0x9E3779B9, lock += 0xBB67AE85) {
        unsigned long long p = 0xD2511F53ull * a, q = 0xCD9E8D57ull * c;
        a = (unsigned)(q >> 32) ^ b ^ key, b = (unsigned)q, c = (unsigned)(p >> 32) ^ d ^ lock, d = (unsigned)p;
    }
    return {a, b, c, d};
}

#define WIDE ((MOVES + 7) / 8 * 8)  // log odds of a row, the last ones of no move, because the card multiplies such matrices faster

// Draws a move for each row from softmax(heat * (logits + bias)). luck: how many looks there were, and a seed. odds [n, MOVES]: or none
extern "C" __global__ void pick(const half* logits, const float* bias, const unsigned* luck, int* move, float* odds, int n, float heat) {
    const int R = (MOVES + 31) / 32;
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32, best = -1;
    if (row >= n) return;
    float x[R], most = -1e30f, top = -1e30f, total = 0;
    Dice dice;
    for (int r = 0; r < R; r++) {
        int i = 32 * r + lane;
        if (r % 4 == 0) dice = roll(row, i, luck[0], luck[1], 0x5bd1e995);
        x[r] = i < MOVES ? heat * (get(logits[row * WIDE + i]) + bias[i]) : -1e30f;
        most = fmaxf(most, x[r]);
        unsigned bits = r % 4 == 0 ? dice.a : r % 4 == 1 ? dice.b : r % 4 == 2 ? dice.c : dice.d;
        float drawn = x[r] - logf(-logf(((bits >> 9) + .5f) * 1.1920929e-7f));
        if (drawn > top) top = drawn, best = i;
    }
    for (int k = 16; k; k >>= 1) {
        float other = __shfl_xor_sync(~0u, top, k);
        int its = __shfl_xor_sync(~0u, best, k);
        if (other > top || other == top && its < best) top = other, best = its;
    }
    if (!lane) move[row] = best;
    if (!odds) return;
    for (int k = 16; k; k >>= 1) most = fmaxf(most, __shfl_xor_sync(~0u, most, k));
    for (int r = 0; r < R; r++) total += x[r] = expf(x[r] - most);
    total = all(total);
    for (int r = 0; r < R; r++) if (32 * r + lane < MOVES) odds[row * MOVES + 32 * r + lane] = x[r] / total;
}

// ---- The way back. What a kernel gets from behind are the slopes of the loss, and so is what it gives. Slopes of biases, scales and shifts are sums over all
// rows. Each warp or thread writes those of a few rows into a line of `parts`, which has a column for each number of all vectors. Then `gather` adds up the
// lines, always in the same order.

#define SOME 16  // rows that go into one line

__device__ __forceinline__ int lines_of(int n) { return (n + SOME - 1) / SOME; }

// back through act, from what went into it. parts: of the biases, at the first number of this one. all: columns of parts
extern "C" __global__ void act_back(const Four* back, const Four* v, const float* bias, Four* out, float* parts, int n, int size, int tokens, int all) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, quads = size / 4, quad = i % quads, token = i / quads % tokens, line = i / quads / tokens;
    if (line >= lines_of(n)) return;
    float sum[4] = {0, 0, 0, 0}, more[4];
    for (int k = 0; k < 4; k++) more[k] = bias[token * size + 4 * quad + k];
    for (int row = line * SOME; row < line * SOME + SOME && row < n; row++) {
        int at = (token * n + row) * quads + quad;
        Four a = back[at], b = v[at];
        for (int k = 0; k < 4; k++) {
            float x = get(b.v[k]) + more[k], slope = get(a.v[k]) * (.5f + .5f * erff(x * .707106781f) + x * .39894228f * expf(-.5f * x * x));
            sum[k] += slope, a.v[k] = put(slope);
        }
        out[at] = a;
    }
    for (int k = 0; k < 4; k++) parts[line * all + token * size + 4 * quad + k] = sum[k];
}

// back through add_norm: out = behind + the way back through LayerNorm(sum) * scale + shift from told. behind: of the first `through` tokens only. Whatever
// isn't there is left out. levels: parts of scale and shift, a line for each token. parts: of the bias that went into the sum
extern "C" __global__ void norm_back(const Four* sum, const Four* told, const Four* behind, const float* scale, Four* out, float* levels, float* parts, int n, int tokens, int through,
                                     int all_levels, int all_parts) {
    const int W = WIDTH / 128;
    int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32, token = warp % tokens, line = warp / tokens;
    if (line >= lines_of(n)) return;
    float scales[W][4] = {}, shifts[W][4] = {}, biases[W][4] = {}, factor[W][4];
    if (told) for (int w = 0; w < W; w++) for (int k = 0; k < 4; k++) factor[w][k] = scale[(w * 32 + lane) * 4 + k];
    for (int row = line * SOME; row < line * SOME + SOME && row < n; row++) {
        int at = (token * n + row) * (WIDTH / 4) + lane;
        float x[W][4], g[W][4] = {}, mean = 0, spread = 0, one = 0, two = 0;
        if (told) {
            for (int w = 0; w < W; w++) {
                Four a = sum[at + 32 * w], b = told[at + 32 * w];
                for (int k = 0; k < 4; k++) mean += x[w][k] = get(a.v[k]), g[w][k] = get(b.v[k]);
            }
            mean = all(mean) / WIDTH;
            for (int w = 0; w < W; w++) for (int k = 0; k < 4; k++) x[w][k] -= mean, spread += x[w][k] * x[w][k];
            spread = 1 / sqrtf(all(spread) / WIDTH + 1e-6f);
            for (int w = 0; w < W; w++) for (int k = 0; k < 4; k++) {
                x[w][k] *= spread;
                scales[w][k] += g[w][k] * x[w][k], shifts[w][k] += g[w][k];
                g[w][k] *= factor[w][k] * spread;
                one += g[w][k], two += g[w][k] * x[w][k];
            }
            one = all(one) / WIDTH, two = all(two) / WIDTH;
            for (int w = 0; w < W; w++) for (int k = 0; k < 4; k++) g[w][k] -= one + x[w][k] * two;
        }
        for (int w = 0; w < W; w++) {
            Four b;
            if (behind && token < through) b = behind[at + 32 * w];
            for (int k = 0; k < 4; k++) {
                if (behind && token < through) g[w][k] += get(b.v[k]);
                biases[w][k] += g[w][k], b.v[k] = put(g[w][k]);
            }
            if (out) out[at + 32 * w] = b;
        }
    }
    for (int w = 0; w < W; w++) for (int k = 0; k < 4; k++) {
        int at = (w * 32 + lane) * 4 + k;
        if (told) levels[warp * all_levels + at] = scales[w][k], levels[warp * all_levels + WIDTH + at] = shifts[w][k];
        if (parts) parts[line * all_parts + token * WIDTH + at] = biases[w][k];
    }
}

// back through attend. back: slopes of what was heard. What it writes lies as what attend read. ask_parts and so on: the biases' parts.
// more: add to what key_back, value_back and their parts already hold, from another block with the same keys and values
template <int A, int T, bool own> __device__ __forceinline__ void unattend(const Two* ask, const Two* key, const Two* value, const float* ask_bias, const float* key_bias, const float* value_bias,
                                                                          const Two* back, Two* ask_back, Two* key_back, Two* value_back, float* ask_parts, float* key_parts, float* value_parts,
                                                                          int n, int ask_stride, int stride, int all_parts, int more) {
    int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, line = warp / (WIDTH / 64), at = warp % (WIDTH / 64) * 32 + threadIdx.x % 32;
    if (line >= lines_of(n)) return;
    typedef Heads<A, T, own> H;
    enum { S = H::S };
    H h;
    float qs[A][2] = {}, ks[S][2] = {}, vs[S][2] = {};
    h.biases(ask_bias, key_bias, value_bias, at, ask_stride, stride);
    for (int row = line * SOME; row < line * SOME + SOME && row < n; row++) {
        float share[A][S], slope[A][S], o[A][2];
        h.listen(ask, key, value, row, at, n, ask_stride, stride, share);
        auto write = [&](Two* place, float x, float y, float* sum, bool more) {
            sum[0] += x, sum[1] += y;
            if (more) x += get(place->v[0]), y += get(place->v[1]);
            *place = {put(x), put(y)};
        };
#pragma unroll
        for (int a = 0; a < A; a++) {
            const float none[2] = {0, 0};
            H::read(back + (a * n + row) * (WIDTH / 2) + at, none, o[a]);
            float mean = 0, x = 0, y = 0;
#pragma unroll
            for (int t = 0; t < S; t++) if (H::reads(a, t)) slope[a][t] = all(o[a][0] * h.v[t][0] + o[a][1] * h.v[t][1]), mean += share[a][t] * slope[a][t];
#pragma unroll
            for (int t = 0; t < S; t++) if (H::reads(a, t)) slope[a][t] = share[a][t] * (slope[a][t] - mean) / 8, x += slope[a][t] * h.k[t][0], y += slope[a][t] * h.k[t][1];
            write(ask_back + (a * n + row) * (ask_stride / 2) + at, x, y, qs[a], false);
        }
#pragma unroll
        for (int t = 0; t < S; t++) {
            float kx = 0, ky = 0, vx = 0, vy = 0;
#pragma unroll
            for (int a = 0; a < A; a++) if (H::reads(a, t)) kx += slope[a][t] * h.q[a][0], ky += slope[a][t] * h.q[a][1], vx += share[a][t] * o[a][0], vy += share[a][t] * o[a][1];
            Two *k = t < T ? key_back + (t * n + row) * (stride / 2) + at : ask_back + ((t - T) * n + row) * (ask_stride / 2) + WIDTH / 2 + at;
            write(k, kx, ky, ks[t], more && t < T), write(t < T ? value_back + (k - key_back) : k + WIDTH / 2, vx, vy, vs[t], more && t < T);
        }
    }
    ask_parts += line * all_parts + 2 * at, key_parts += line * all_parts + 2 * at, value_parts += line * all_parts + 2 * at;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        float ours[3] = {0, 0, 0};  // moves have the same biases
#pragma unroll
        for (int a = 0; a < A; a++) if (own) ours[0] += qs[a][i]; else ask_parts[a * ask_stride + i] = qs[a][i];
#pragma unroll
        for (int t = 0; t < T; t++) {
            float *k = key_parts + t * stride + i, *v = value_parts + t * stride + i;
            *k = ks[t][i] + (more ? *k : 0), *v = vs[t][i] + (more ? *v : 0);
        }
#pragma unroll
        for (int t = T; t < S; t++) ours[1] += ks[t][i], ours[2] += vs[t][i];
        if (own) for (int k = 0; k < 3; k++) ask_parts[k * WIDTH + i] = ours[k];
    }
}

extern "C" __global__ void unattend_all(const Two* ask, const Two* key, const Two* value, const float* ask_bias, const float* key_bias, const float* value_bias, const Two* back, Two* ask_back,
                                       Two* key_back, Two* value_back, float* ask_parts, float* key_parts, float* value_parts, int n, int ask_stride, int stride, int all_parts, int more) {
    unattend<5, 5, false>(ask, key, value, ask_bias, key_bias, value_bias, back, ask_back, key_back, value_back, ask_parts, key_parts, value_parts, n, ask_stride, stride, all_parts, more);
}

extern "C" __global__ void unattend_one(const Two* ask, const Two* key, const Two* value, const float* ask_bias, const float* key_bias, const float* value_bias, const Two* back, Two* ask_back,
                                       Two* key_back, Two* value_back, float* ask_parts, float* key_parts, float* value_parts, int n, int ask_stride, int stride, int all_parts, int more) {
    unattend<1, 5, false>(ask, key, value, ask_bias, key_bias, value_bias, back, ask_back, key_back, value_back, ask_parts, key_parts, value_parts, n, ask_stride, stride, all_parts, more);
}

extern "C" __global__ void unattend_moves(const Two* ask, const Two* key, const Two* value, const float* ask_bias, const float* key_bias, const float* value_bias, const Two* back, Two* ask_back,
                                         Two* key_back, Two* value_back, float* ask_parts, float* key_parts, float* value_parts, int n, int ask_stride, int stride, int all_parts, int more) {
    unattend<WRITES, 5, true>(ask, key, value, ask_bias, key_bias, value_bias, back, ask_back, key_back, value_back, ask_parts, key_parts, value_parts, n, ask_stride, stride, all_parts, more);
}

// back through spread: out = the slopes of all moves together. The later ones' are also those of what was added to them
extern "C" __global__ void unspread(const Four* back, Four* out, float* parts, float* turns, int n, int moves, int all_parts) {
    const int quads = WIDTH / 4;
    int i = blockIdx.x * blockDim.x + threadIdx.x, quad = i % quads, line = i / quads;
    if (line >= lines_of(n)) return;
    float bias[4] = {0, 0, 0, 0}, turn[WRITES][4] = {};
    for (int row = line * SOME; row < line * SOME + SOME && row < n; row++) {
        float sum[4] = {0, 0, 0, 0};
        for (int move = 0; move <= moves; move++) {
            Four a = back[(move * n + row) * quads + quad];
            for (int k = 0; k < 4; k++) {
                float v = get(a.v[k]);
                sum[k] += v;
                if (move) bias[k] += v, turn[move - 1][k] += v;
            }
        }
        out[row * quads + quad] = {put(sum[0]), put(sum[1]), put(sum[2]), put(sum[3])};
    }
    for (int k = 0; k < 4; k++) {
        parts[line * all_parts + 4 * quad + k] = bias[k];
        for (int move = 0; move < moves; move++) turns[line * all_parts + move * WIDTH + 4 * quad + k] = turn[move][k];
    }
}

#define CHOICES 12  // moves that a label has

// The loss of the odds against the labels, soft cross-entropy, and the way back from there. ids, odds [n, 12]. back: slopes of its sum over all rows,
// `part` times. parts: of the bias. sums [lines, 2]: the losses of the first `counted` rows, and in how many of these the likeliest move is the label's
extern "C" __global__ void judge(const half* logits, const float* bias, const long long* ids, const float* odds, half* back, float* parts, float* sums, int n, int counted, int all_parts,
                                 float part) {
    const int R = (MOVES + 31) / 32;
    int line = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (line >= lines_of(n)) return;
    float sum[R] = {}, loss = 0, right = 0;
    for (int row = line * SOME; row < line * SOME + SOME && row < n; row++) {
        float x[R], most = -1e30f, total = 0, share = 0, said = 0, top = -1, its_odds[CHOICES];
        int best = -1, label = 0, id[CHOICES];
        for (int r = 0; r < R; r++) {
            int i = 32 * r + lane;
            x[r] = i < MOVES ? get(logits[row * WIDE + i]) + bias[i] : -1e30f;
            if (x[r] > most) most = x[r], best = i;
        }
#pragma unroll
        for (int k = 0; k < CHOICES; k++) {
            id[k] = ids[row * CHOICES + k], its_odds[k] = odds[row * CHOICES + k], share += its_odds[k];
            if (its_odds[k] > top) top = its_odds[k], label = id[k];
        }
        for (int k = 16; k; k >>= 1) {
            float other = __shfl_xor_sync(~0u, most, k);
            int its = __shfl_xor_sync(~0u, best, k);
            if (other > most || other == most && its < best) most = other, best = its;
        }
        for (int r = 0; r < R; r++) {
            float wanted = 0, its = expf(x[r] - most);
#pragma unroll
            for (int k = 0; k < CHOICES; k++) if (id[k] == 32 * r + lane) wanted += its_odds[k];
            if (wanted) said += wanted * (x[r] - most);
            total += its, x[r] = wanted, sum[r] -= part * wanted;  // the rest of the slope needs the total
        }
        total = all(total);
        for (int r = 0; r < R; r++) {
            int i = 32 * r + lane;
            if (i >= MOVES) break;
            float its = share * expf(get(logits[row * WIDE + i]) + bias[i] - most) / total;
            sum[r] += part * its, back[row * WIDE + i] = put(part * (its - x[r]));
        }
        if (row < counted) loss += share * logf(total) - all(said), right += share > 0 && best == label;  // a row without odds isn't there
    }
    for (int r = 0; r < R; r++) if (32 * r + lane < MOVES) parts[line * all_parts + 32 * r + lane] = sum[r];
    if (!lane) sums[2 * line] = loss, sums[2 * line + 1] = right;
}

// out = the sum of all lines of parts [lines, all]
extern "C" __global__ void gather(const float* parts, float* out, int lines, int all) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= all) return;
    float sum = 0;
    for (int line = 0; line < lines; line++) sum += parts[line * all + i];
    out[i] = sum;
}

// ---- The optimiser of model/muon.py with the running mean of the weights, all of them in a few kernels. weights and slopes of all matrices lie one after
// another as the products need them. Muon turns them in groups of one size, filled up with zeros. A tile is 8 x 128 numbers of one of these, 128 being side by
// side in the memory.

// turned: a number of these, in half precision of the same or the other kind
#if defined(TURN_FP16) && !defined(FULL)
typedef unsigned short turned;
#define turn_get from_fp16
#define turn_put to_fp16
#else
typedef half turned;
#define turn_get get
#define turn_put put
#endif
struct __align__(4 * sizeof(turned)) Turned { turned v[4]; };
struct __align__(16) Quad { float v[4]; };

struct Matrix { int at, down, rows, columns, to, stride, longer; };  // element (r, c) of it: at + r * down + c, and in its group: to + r * stride + c
struct Tile { int matrix, row, column; };
struct Now {  // of this step: see model/card.py
    float clip, rate, keep, one, two, blend, a, b;
    __device__ __forceinline__ float cut(float slope) const { return clip > 0 ? slope * clip : 0; }
};

// squares of the slopes, added up in `lines` parts, those of the vectors in one more each
extern "C" __global__ void squares(const Four* slopes, const float* more, float* sums, int count, int more_count, int lines) {
    int line = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (line >= 2 * lines) return;
    float sum = 0;
    if (line < lines) for (int i = line * 32 + lane; i < count / 4; i += 32 * lines) {
        Four a = slopes[i];
        for (int k = 0; k < 4; k++) sum += get(a.v[k]) * get(a.v[k]);
    }
    else for (int i = (line - lines) * 32 + lane; i < more_count; i += 32 * lines) sum += more[i] * more[i];
    sum = all(sum);
    if (!lane) sums[line] = sum;
}

// how much of the slopes stays, so that all together are no longer than 1. `larger`: they are that many times too large. One block
extern "C" __global__ void clip(const float* sums, Now* now, int count, float larger) {
    __shared__ float some[32];
    float sum = 0;
    for (int i = threadIdx.x; i < count; i += blockDim.x) sum += sums[i];
    sum = all(sum);
    if (threadIdx.x % 32 == 0) some[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x) return;
    sum = 0;
    for (int i = 0; i < blockDim.x / 32; i++) sum += some[i];
    float share = 1 / (sqrtf(sum) / larger + 1e-6f);
    now->clip = (share < 1 ? share : sum == sum ? 1 : 0) / larger;  // 0 if one of them is infinite or no number: then this step has no slopes
}

// One block for each tile. mean = .95 mean + slope, and the way to go is slope + .95 mean. sums: its squares in each tile
extern "C" __global__ void momentum(const Four* slopes, Quad* mean, const Matrix* matrices, const Tile* tiles, const Now* now, float* sums) {
    __shared__ float some[8];
    Tile tile = tiles[blockIdx.x];
    Matrix m = matrices[tile.matrix];
    int r = tile.row + threadIdx.x / 32, c = tile.column + threadIdx.x % 32 * 4;
    float sum = 0;
    if (r < m.rows && c < m.columns) {
        int i = (m.at + r * m.down + c) / 4;
        Four a = slopes[i];
        Quad b = mean[i];
        for (int k = 0; k < 4; k++) {
            float slope = now->cut(get(a.v[k])), x = .95f * b.v[k] + slope;
            b.v[k] = x, x = slope + .95f * x, sum += x * x;
        }
        mean[i] = b;
    }
    sum = all(sum);
    if (threadIdx.x % 32 == 0) some[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x) return;
    sum = 0;
    for (int i = 0; i < 8; i++) sum += some[i];
    sums[blockIdx.x] = sum;
}

// One warp for each matrix. lengths: 1 / the length of its way to go. ends: where its tiles end
extern "C" __global__ void length(const float* sums, const int* ends, float* lengths, int count) {
    int m = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (m >= count) return;
    float sum = 0;
    for (int i = (m ? ends[m - 1] : 0) + lane; i < ends[m]; i += 32) sum += sums[i];
    sum = all(sum);
    if (!lane) lengths[m] = 1 / (sqrtf(sum) + 1e-7f);
}

// The way to go with length 1, as Muon's first matrices
extern "C" __global__ void ways(const Four* slopes, const Quad* mean, const Matrix* matrices, const Tile* tiles, const Now* now, const float* lengths, Turned* out) {
    Tile tile = tiles[blockIdx.x];
    Matrix m = matrices[tile.matrix];
    int r = tile.row + threadIdx.x / 32, c = tile.column + threadIdx.x % 32 * 4;
    if (r >= m.rows || c >= m.columns) return;
    int i = (m.at + r * m.down + c) / 4;
    Four a = slopes[i];
    Quad b = mean[i];
    Turned way;
    for (int k = 0; k < 4; k++) way.v[k] = turn_put((now->cut(get(a.v[k])) + .95f * b.v[k]) * lengths[tile.matrix]);
    out[(m.to + r * m.stride + c) / 4] = way;
}

// Adds `more` to the numbers at these places, the diagonals of all squares
extern "C" __global__ void shift(turned* squares, const int* places, int count, float more) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) squares[places[i]] = turn_put(turn_get(squares[places[i]]) + more);
}

// The step along the turned matrices, the weights in half precision for the next products, and their running mean
extern "C" __global__ void descend(const Turned* ways, Quad* weights, Four* halves, Quad* average, const Matrix* matrices, const Tile* tiles, const Now* now) {
    Tile tile = tiles[blockIdx.x];
    Matrix m = matrices[tile.matrix];
    int r = tile.row + threadIdx.x / 32, c = tile.column + threadIdx.x % 32 * 4;
    if (r >= m.rows || c >= m.columns) return;
    int i = (m.at + r * m.down + c) / 4;
    Turned way = ways[(m.to + r * m.stride + c) / 4];
    Quad w = weights[i], mean = average[i];
    Four short_;
    float step = now->rate * .2f * sqrtf(m.longer);
    for (int k = 0; k < 4; k++) {
        w.v[k] = w.v[k] * now->keep - step * turn_get(way.v[k]);
        short_.v[k] = put(w.v[k]), mean.v[k] += (w.v[k] - mean.v[k]) * now->blend;
    }
    weights[i] = w, halves[i] = short_, average[i] = mean;
}

// AdamW without decay for the vectors, and their running mean
extern "C" __global__ void adam(const float* slopes, float* weights, float* mean, float* square, float* average, const Now* now, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float slope = now->cut(slopes[i]), a = mean[i] + (slope - mean[i]) * .1f, b = .999f * square[i] + .001f * slope * slope;
    float w = weights[i] - now->rate * now->one * a / (sqrtf(b * now->two) + 1e-8f);
    mean[i] = a, square[i] = b, weights[i] = w, average[i] += (w - average[i]) * now->blend;
}
