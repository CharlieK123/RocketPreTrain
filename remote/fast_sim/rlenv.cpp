// Batched 1v1 Rocket League environment on RocketSim, C ABI for ctypes.
// Observations equal RocketPreTrain's ObservationBuilder.from_sim (234 floats per player).
#include "RocketSim.h"
#include <cstdint>
#include <cstring>
#include <cmath>
using namespace RocketSim;

static constexpr int NCAR = 26, NOBS = 234, NPAD = 34, NSTATE = 2 * NCAR + 9 + NPAD + 6;   // 101
static constexpr float GOAL_Y = 5215.5f;
static float PADX[NPAD], PADY[NPAD], PADCD[NPAD], PADBIG[NPAD];

struct Rng {                                   // splitmix64
    uint64_t s; uint64_t next() { uint64_t z = (s += 0x9E3779B97F4A7C15ULL); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }
    float u() { return (next() >> 40) * (1.0f / 16777216.0f); }
    int below(int n) { return (int)(next() % (uint64_t)n); }
};

struct Weights { float goal, concede, touch, accel, height, b2g, b2gvel, p2b, align, boost, demo, zero_sum, gamma, save_boost, air, facing; };

struct Env {
    Arena* arena = nullptr; Car* car[2]; int order[NPAD]; Rng rng;
    int touch[2] = {0, 0}; float remaining = 300; bool ot = false, hit = false; int score[2] = {0, 0};
    int steps = 0, ep = 0, since_touch = 0, last_touch = -1; int kind = 0;                 // kind: 0 kickoff start, 1 pool start
    float c[2][NCAR], b[9], pad[NPAD]; float pot[2]; float prev_ballv[3]; float prev[2][8];     // prev: controls of the last decision, zero after a restart
    int games = 0;
};

static void on_touch(Arena*, Car* car, void* u) { Env* e = (Env*)u; e->touch[car == e->car[1]]++; }

static void read_car(Car* k, float* o) {
    CarState s = k->GetState();
    o[0] = s.pos.x; o[1] = s.pos.y; o[2] = s.pos.z; o[3] = s.vel.x; o[4] = s.vel.y; o[5] = s.vel.z; o[6] = s.angVel.x; o[7] = s.angVel.y; o[8] = s.angVel.z;
    const Vec* r[3] = {&s.rotMat.forward, &s.rotMat.right, &s.rotMat.up};
    for (int i = 0; i < 3; i++) { o[9 + 3 * i] = r[i]->x; o[10 + 3 * i] = r[i]->y; o[11 + 3 * i] = r[i]->z; }
    o[18] = s.boost; int w = 0; for (int i = 0; i < 4; i++) w += s.wheelsWithContact[i];
    o[19] = w >= 3; o[20] = !s.hasDoubleJumped && !s.hasFlipped && s.airTimeSinceJump < 1.25f; o[21] = s.isJumping;
    o[22] = s.hasFlipped && s.flipTime < RLConst::FLIP_TORQUE_TIME; o[23] = s.isDemoed; o[24] = s.demoRespawnTimer; o[25] = s.hasDoubleJumped;
}
static void read_all(Env& e) {
    for (int i = 0; i < 2; i++) read_car(e.car[i], e.c[i]);
    BallState s = e.arena->ball->GetState();
    e.b[0] = s.pos.x; e.b[1] = s.pos.y; e.b[2] = s.pos.z; e.b[3] = s.vel.x; e.b[4] = s.vel.y; e.b[5] = s.vel.z; e.b[6] = s.angVel.x; e.b[7] = s.angVel.y; e.b[8] = s.angVel.z;
    for (int i = 0; i < NPAD; i++) e.pad[i] = e.arena->_boostPads[e.order[i]]->_internalState.cooldown;
}
static inline bool kick_flag(const Env& e) { return !e.hit && std::sqrt(e.b[0] * e.b[0] + e.b[1] * e.b[1]) < 20.f; }

struct Batch {
    int n; std::vector<Env> env; std::vector<float> table; int A = 0; int tick_skip = 8;
    std::vector<float> pool; int npool = 0; float ppool = 0; std::vector<float> table_pool_w;
    Weights w{}; bool match = false; int max_ep = 0, max_idle = 0;
    // per-step outputs
    std::vector<uint8_t> done, trunc; std::vector<float> rew; std::vector<int8_t> scorer; std::vector<float> tobs; std::vector<int> tidx; float *tq = nullptr, *tkv = nullptr;
    double st[2][16]; double glob[16];
};

static void set_pool_state(Batch& B, Env& e, const float* s, bool swap) {
    // swap: give each side the other's place (180 degree turn), so the pool is side-balanced
    float sg = swap ? -1.f : 1.f;
    for (int i = 0; i < 2; i++) {
        const float* c = s + NCAR * (swap ? 1 - i : i); CarState t;
        t.pos = Vec(c[0] * sg, c[1] * sg, c[2]); t.vel = Vec(c[3] * sg, c[4] * sg, c[5]); t.angVel = Vec(c[6] * sg, c[7] * sg, c[8]);
        t.rotMat.forward = Vec(c[9] * sg, c[10] * sg, c[11]); t.rotMat.right = Vec(c[12] * sg, c[13] * sg, c[14]); t.rotMat.up = Vec(c[15] * sg, c[16] * sg, c[17]);
        t.boost = RS_CLAMP(c[18], 0.f, 100.f); bool ground = c[19] > .5f; t.isOnGround = ground; for (int k = 0; k < 4; k++) t.wheelsWithContact[k] = ground;
        if (!ground) { t.hasJumped = true; if (c[20] < .5f) t.hasDoubleJumped = true; else t.airTimeSinceJump = 0.2f + 0.6f * e.rng.u(); t.airTime = .5f; }
        e.car[i]->SetState(t); e.car[i]->controls = CarControls();
    }
    const float* b = s + 2 * NCAR; BallState q; q.pos = Vec(b[0] * sg, b[1] * sg, b[2]); q.vel = Vec(b[3] * sg, b[4] * sg, b[5]); q.angVel = Vec(b[6] * sg, b[7] * sg, b[8]);
    e.arena->ball->SetState(q);
    const float* p = b + 9; for (int i = 0; i < NPAD; i++) { float cd = p[swap ? NPAD - 1 - i : i]; BoostPadState z; z.isActive = cd <= 0; z.cooldown = std::max(cd, 0.f); e.arena->_boostPads[e.order[i]]->SetState(z); }
}

static void potentials(const Batch& B, const Env& e, float* pot) {
    const Weights& w = B.w; float x = e.b[0], y = e.b[1], z = e.b[2];
    float dO = std::sqrt(x * x + (y - 5120 - 150) * (y - 5120 - 150) + (z - 321) * (z - 321)), dB = std::sqrt(x * x + (y + 5120 + 150) * (y + 5120 + 150) + (z - 321) * (z - 321));
    float q = std::exp(-dO / 2300.f) - std::exp(-dB / 2300.f);        // + when the ball is near orange's goal
    for (int i = 0; i < 2; i++) {
        float s = i ? -1.f : 1.f; const float* c = e.c[i]; float v = w.b2g * s * q; bool dead = c[23] > .5f;
        v += w.boost * std::sqrt(std::max(c[18], 0.f) / 100.f) * (dead ? 0.f : 1.f);
        if (w.align != 0 && !dead) {      // between own goal and ball, facing the attack: cos(car->ball, car->opp goal) and cos(ball->car, car->own goal)
            float bx = x - c[0], by = y - c[1], bz = z - c[2], bn = std::sqrt(bx * bx + by * by + bz * bz) + 1e-3f;
            float gx = -c[0], gy = s * 5120 - c[1], gz = 321 - c[2], gn = std::sqrt(gx * gx + gy * gy + gz * gz) + 1e-3f;
            float hx = -c[0], hy = -s * 5120 - c[1], hz = 321 - c[2], hn = std::sqrt(hx * hx + hy * hy + hz * hz) + 1e-3f;
            v += w.align * .5f * ((bx * gx + by * gy + bz * gz) / (bn * gn) - (bx * hx + by * hy + bz * hz) / (bn * hn));
        }
        pot[i] = v;
    }
}

static void start(Batch& B, Env& e, bool new_game) {
    std::memset(e.prev, 0, sizeof e.prev);
    bool pool = !B.match && B.npool > 0 && e.rng.u() < B.ppool; e.kind = pool;
    if (new_game) { e.score[0] = e.score[1] = 0; e.remaining = 300; e.ot = false; e.steps = 0; e.games++; }
    if (!B.match) {                            // training: random clock and score, so that nothing is tied to them
        e.remaining = 300 * e.rng.u(); e.ot = e.rng.u() < .08f; for (int i = 0; i < 2; i++) e.score[i] = (int)(-1.6f * std::log(1 - .999f * e.rng.u())); if (e.ot) { e.score[1] = e.score[0]; e.remaining = 0; }
    }
    e.touch[0] = e.touch[1] = 0; e.ep = 0; e.since_touch = 0; e.last_touch = -1;
    if (pool) {
        const float* s = &B.pool[(size_t)e.rng.below(B.npool) * NSTATE]; set_pool_state(B, e, s, e.rng.next() & 1); e.hit = true;
        e.arena->Step(1);                      // wheel contacts settle
        e.touch[0] = e.touch[1] = 0;
    } else { e.arena->ResetToRandomKickoff((int)(e.rng.next() >> 34)); for (int i = 0; i < 2; i++) e.car[i]->controls = CarControls(); e.hit = false; }
    read_all(e); potentials(B, e, e.pot); for (int k = 0; k < 3; k++) e.prev_ballv[k] = e.b[3 + k];
}

static inline float dot3(const float* a, const float* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

static void observe(const Env& e, int me, float* o) {
    const float s = me ? -1.f : 1.f; auto cn = [&](const float* v, float* r) { r[0] = v[0] * s; r[1] = v[1] * s; r[2] = v[2]; };
    const float *C = e.c[me], *D = e.c[1 - me]; float p[3], R[3][3]; cn(C, p); for (int i = 0; i < 3; i++) cn(C + 9 + 3 * i, R[i]);
    auto loc = [&](const float* v, float* r, float k) { for (int i = 0; i < 3; i++) r[i] = dot3(R[i], v) * k; };
    float t[3], v[3]; const float PS = 1.f / 5120, VS = 1.f / 2300, AS = 1.f / 5.5f;
    o[0] = p[0] / 4096; o[1] = p[1] / 6000; o[2] = p[2] / 2044; cn(C + 3, v); loc(v, o + 3, VS); cn(C + 6, t); loc(t, o + 6, AS);
    for (int k = 0; k < 3; k++) { o[9 + k] = R[0][k]; o[12 + k] = R[2][k]; } o[15] = C[18] / 100;
    auto mech = [&](const float* c, float* r) { bool g = c[19] > .5f; r[0] = g; r[1] = c[20] > .5f && !g; r[2] = c[21] > .5f; r[3] = c[22] > .5f; };
    mech(C, o + 16); t[0] = -p[0]; t[1] = -5120 - p[1]; t[2] = 321.3875f - p[2]; loc(t, o + 20, PS); t[1] = 5120 - p[1]; loc(t, o + 23, PS);
    float* q = o + 26; if (D[23] < .5f) {
        float dp[3], dv[3]; cn(D, dp); cn(D + 3, dv); for (int k = 0; k < 3; k++) { dp[k] -= p[k]; dv[k] -= v[k]; } loc(dp, q, PS); loc(dv, q + 3, VS); cn(D + 6, t); loc(t, q + 6, AS);
        cn(D + 9, t); loc(t, q + 9, 1); cn(D + 15, t); loc(t, q + 12, 1); q[15] = D[18] / 100; mech(D, q + 16);
    } else std::memset(q, 0, 20 * sizeof(float));
    q[20] = D[23]; q[21] = RS_CLAMP(D[24] / 3, 0.f, 1.f);
    q = o + 48; float bp[3], bv[3]; cn(e.b, bp); cn(e.b + 3, bv); for (int k = 0; k < 3; k++) { bp[k] -= p[k]; bv[k] -= v[k]; } loc(bp, q, PS); loc(bv, q + 3, VS); cn(e.b + 6, t); loc(t, q + 6, AS);
    q = o + 57; q[0] = e.remaining / 300; q[1] = e.ot; q[2] = e.hit; q[3] = e.score[me] / 10.f; q[4] = e.score[1 - me] / 10.f; q[5] = (e.score[me] - e.score[1 - me]) / 10.f; q[6] = kick_flag(e);
    q = o + 64; for (int i = 0; i < NPAD; i++, q += 5) { q[0] = PADBIG[i]; q[1] = RS_CLAMP(e.pad[me ? NPAD - 1 - i : i] / PADCD[i], 0.f, 1.f); t[0] = PADX[i] - p[0]; t[1] = PADY[i] - p[1]; t[2] = -p[2]; loc(t, q + 2, PS); }
}

// Nexto's own inputs: query 32 (own car + previous controls), 37 entities x 24 (cars, ball, pads), same numbers as nexto_obs.py
static constexpr int KVN = 37 * 24;
static void nexto_view(const Env& e, int me, float* q, float* kv) {
    std::memset(kv, 0, KVN * sizeof(float)); const float s = me ? -1.f : 1.f;
    auto phys = [&](float* o, const float* pos, const float* vel, const float* fw, const float* up, const float* ang) {
        for (int k = 0; k < 3; k++) { float g = k < 2 ? s : 1.f; o[5 + k] = pos[k] * g / 2300; if (vel) o[8 + k] = vel[k] * g / 2300; if (fw) { o[11 + k] = fw[k] * g; o[14 + k] = up[k] * g; } if (ang) o[17 + k] = ang[k] * g / 5.5f; } };
    for (int i = 0; i < 2; i++) { float* o = kv + 24 * i; const float* c = e.c[i]; o[i == me ? 1 : 2] = 1; if (i == me) o[0] = 1; phys(o, c, c + 3, c + 9, c + 15, c + 6); o[20] = c[18] / 100; o[21] = c[23] > .5f; o[22] = c[19]; o[23] = c[20]; }
    { float* o = kv + 48; o[3] = 1; phys(o, e.b, e.b + 3, nullptr, nullptr, e.b + 6); }
    for (int i = 0; i < NPAD; i++) { float* o = kv + 24 * (3 + i); o[4] = 1; float p[3] = {PADX[i], PADY[i], PADBIG[i] > .5f ? 73.f : 70.f}; phys(o, p, nullptr, nullptr, nullptr, nullptr); o[20] = .12f + .88f * PADBIG[i]; o[21] = e.pad[i] == 0; }
    std::memcpy(q, kv + 24 * me, 24 * sizeof(float)); std::memcpy(q + 24, e.prev[me], 32);
    float n = std::sqrt(q[11] * q[11] + q[12] * q[12]), st = n > 0 ? q[11] / n : 0.f, ct = n > 0 ? q[12] / n : 1.f;      // theta = atan2(fx, fy)
    for (int i = 0; i < 37; i++) { float* o = kv + 24 * i; for (int k = 0; k < 3; k++) o[5 + k] -= q[5 + k]; for (int k = 5; k < 20; k += 3) { float x = o[k], y = o[k + 1]; o[k] = ct * x - st * y; o[k + 1] = st * x + ct * y; } }
}

extern "C" {
void re_nexto(void* h, float* q, float* kv) { Batch* B = (Batch*)h; for (int i = 0; i < B->n; i++) for (int k = 0; k < 2; k++) nexto_view(B->env[i], k, q + (size_t)(2 * i + k) * 32, kv + (size_t)(2 * i + k) * KVN); }
// same, for one car per env (side[i])
void re_nexto_side(void* h, const int32_t* side, float* q, float* kv) { Batch* B = (Batch*)h; for (int i = 0; i < B->n; i++) nexto_view(B->env[i], side[i], q + (size_t)i * 32, kv + (size_t)i * KVN); }
int re_init(const char* meshes, const float* px, const float* py, const float* cd, const float* big) {
    for (int i = 0; i < NPAD; i++) { PADX[i] = px[i]; PADY[i] = py[i]; PADCD[i] = cd[i]; PADBIG[i] = big[i]; }
    if (GetStage() == RocketSimStage::UNINITIALIZED) Init(std::filesystem::path(meshes)); return (int)GetArenaCollisionShapes(GameMode::SOCCAR).size();
}
void* re_create(int n, uint64_t seed, int match) {
    Batch* B = new Batch(); B->n = n; B->match = match; B->env.resize(n); B->done.assign(n, 0); B->trunc.assign(n, 0); B->rew.assign(2 * n, 0); B->scorer.assign(n, -1); std::memset(B->st, 0, sizeof B->st); std::memset(B->glob, 0, sizeof B->glob);
    Rng r{seed * 7919 + 13};
    for (int i = 0; i < n; i++) {
        Env& e = B->env[i]; e.rng.s = r.next(); e.arena = Arena::Create(GameMode::SOCCAR); e.car[0] = e.arena->AddCar(Team::BLUE); e.car[1] = e.arena->AddCar(Team::ORANGE); e.arena->SetBallTouchCallback(on_touch, &e);
        for (int k = 0; k < NPAD; k++) { float best = 1e9; for (int j = 0; j < NPAD; j++) { Vec p = e.arena->_boostPads[j]->config.pos; float d = std::hypot(p.x - PADX[k], p.y - PADY[k]); if (d < best) { best = d; e.order[k] = j; } } if (best > 2.01f) return nullptr; }
    }
    return B;
}
void re_free(void* h) { Batch* B = (Batch*)h; for (auto& e : B->env) delete e.arena; delete B; }
void re_table(void* h, const float* t, int A) { Batch* B = (Batch*)h; B->A = A; B->table.assign(t, t + 8 * A); }
void re_weights(void* h, const float* w) { std::memcpy(&((Batch*)h)->w, w, sizeof(Weights)); }
void re_pool(void* h, const float* s, int m, float p) { Batch* B = (Batch*)h; if (m > 0) { B->pool.assign(s, s + (size_t)m * NSTATE); B->npool = m; } B->ppool = p; }
void re_limits(void* h, int max_ep, int max_idle) { Batch* B = (Batch*)h; B->max_ep = max_ep; B->max_idle = max_idle; }
void re_trunc_nexto(void* h, float* q, float* kv) { Batch* B = (Batch*)h; B->tq = q; B->tkv = kv; }
void re_reset(void* h) { Batch* B = (Batch*)h; for (auto& e : B->env) start(*B, e, true); }
void re_obs(void* h, float* o) { Batch* B = (Batch*)h; for (int i = 0; i < B->n; i++) for (int k = 0; k < 2; k++) observe(B->env[i], k, o + (size_t)(2 * i + k) * NOBS); }
void re_arrays(void* h, float* car, float* ball, float* pad, float* ctx) {
    Batch* B = (Batch*)h; for (int i = 0; i < B->n; i++) { Env& e = B->env[i]; std::memcpy(car + (size_t)i * 2 * NCAR, e.c, sizeof e.c); std::memcpy(ball + i * 9, e.b, sizeof e.b); std::memcpy(pad + i * NPAD, e.pad, sizeof e.pad);
        float* x = ctx + i * 6; x[0] = e.remaining; x[1] = e.ot; x[2] = e.hit; x[3] = e.score[0]; x[4] = e.score[1]; x[5] = kick_flag(e); }
}
// one decision for every env. act: 2n ids. Outputs: rew 2n, done n (1 goal, 2 cut off, 3 game over without a goal), scorer n. Returns the number of cut-off envs, whose last observations are in tobs/tidx.
int re_step(void* h, const int32_t* act, float* rew, uint8_t* done, int8_t* scorer, float* tobs, int32_t* tidx) {
    Batch* B = (Batch*)h; const Weights& w = B->w; int nt = 0;
    for (int i = 0; i < B->n; i++) {
        Env& e = B->env[i]; e.touch[0] = e.touch[1] = 0; float bv0[3] = {e.b[3], e.b[4], e.b[5]}; bool demo0[2] = {e.c[0][23] > .5f, e.c[1][23] > .5f}; float boost0[2] = {e.c[0][18], e.c[1][18]};
        for (int k = 0; k < 2; k++) { const float* t = &B->table[8 * act[2 * i + k]]; CarControls u; u.throttle = t[0]; u.steer = t[1]; u.pitch = t[2]; u.yaw = t[3]; u.roll = t[4]; u.jump = t[5] > .5f; u.boost = t[6] > .5f; u.handbrake = t[7] > .5f; e.car[k]->controls = u; std::memcpy(e.prev[k], t, 32); }
        e.arena->Step(B->tick_skip); read_all(e);
        bool any = e.touch[0] || e.touch[1]; e.hit |= any; e.steps++; e.ep++; e.since_touch = any ? 0 : e.since_touch + 1; if (any) e.last_touch = e.touch[0] && e.touch[1] ? 2 : e.touch[1] > 0;
        if (e.hit && !e.ot) e.remaining = std::max(0.f, e.remaining - 1.f / 15);
        bool goal = std::fabs(e.b[1]) > GOAL_Y; int sc = goal ? (e.b[1] > 0 ? 0 : 1) : -1; bool was_ot = e.ot, over = false; if (goal) e.score[sc]++;
        if (B->match) { if (e.remaining <= 0 && !e.ot) { over = e.score[0] != e.score[1]; e.ot = !over; } if (goal && was_ot) over = true; over |= e.steps >= 9000; }
        // reward
        float pot[2], r[2] = {0, 0}; potentials(*B, e, pot); float dv[3] = {e.b[3] - bv0[0], e.b[4] - bv0[1], e.b[5] - bv0[2]}; float acc = std::sqrt(dot3(dv, dv));
        for (int k = 0; k < 2; k++) {
            float s = k ? -1.f : 1.f; const float* c = e.c[k]; bool dead = c[23] > .5f; float x = 0;
            x += w.gamma * (goal ? 0.f : pot[k]) - e.pot[k];
            if (goal) x += (sc == k) ? w.goal : -w.concede;
            if (e.touch[k]) { x += w.touch + w.accel * std::min(acc / 2300.f, 1.5f) + w.height * std::max(0.f, (e.b[2] - 150) / 2044); }
            if (!dead) {
                float d[3] = {e.b[0] - c[0], e.b[1] - c[1], e.b[2] - c[2]}; float n = std::sqrt(dot3(d, d)) + 1e-3f; x += w.p2b * dot3(d, c + 3) / (n * 2300.f) + w.facing * dot3(d, c + 9) / n;
                if (c[19] < .5f) x += w.air;
            }
            if (w.b2gvel != 0) { float g[3] = {-e.b[0], s * 5270 - e.b[1], 321 - e.b[2]}; float n = std::sqrt(dot3(g, g)) + 1e-3f; x += w.b2gvel * dot3(g, e.b + 3) / (n * 6000.f); }
            if (dead && !demo0[k]) x -= w.demo; if (e.c[1 - k][23] > .5f && !demo0[1 - k]) x += w.demo;
            r[k] = x;
            double* q = B->st[k]; q[0] += e.touch[k] > 0; float sp = std::sqrt(dot3(c + 3, c + 3)); q[1] += sp; q[2] += c[19] < .5f; q[3] += c[18]; q[4] += sp > 2200; q[5] += sc == k; q[6] += dead && !demo0[k]; q[7] += e.touch[k] ? acc : 0; q[8] += e.touch[k] && e.b[2] > 300; q[9] += c[18] > boost0[k] + 1; q[10] += e.touch[k] && c[19] < .5f && c[2] > 250;
        }
        rew[2 * i] = r[0] - w.zero_sum * r[1]; rew[2 * i + 1] = r[1] - w.zero_sum * r[0]; for (int k = 0; k < 2; k++) e.pot[k] = pot[k];
        scorer[i] = sc; done[i] = goal ? 1 : 0; B->glob[0]++; B->glob[1] += goal; B->glob[2] += e.kind;
        if (B->match) { if (over) { B->glob[3]++; B->glob[4] += e.score[0] > e.score[1]; B->glob[5] += e.score[0] < e.score[1]; done[i] = goal ? 1 : 3; start(*B, e, true); } else if (goal) start(*B, e, false); continue; }
        if (goal) { start(*B, e, true); continue; }
        if ((B->max_ep && e.ep >= B->max_ep) || (B->max_idle && e.since_touch >= B->max_idle)) {
            done[i] = 2; if (tobs) { observe(e, 0, tobs + (size_t)2 * nt * NOBS); observe(e, 1, tobs + (size_t)(2 * nt + 1) * NOBS); tidx[nt] = i; if (B->tq) for (int k = 0; k < 2; k++) nexto_view(e, k, B->tq + (size_t)(2 * nt + k) * 32, B->tkv + (size_t)(2 * nt + k) * KVN); } nt++; start(*B, e, true);
        }
    }
    return nt;
}
void re_stats(void* h, double* out) { Batch* B = (Batch*)h; std::memcpy(out, B->st, sizeof B->st); std::memcpy(out + 32, B->glob, sizeof B->glob); std::memset(B->st, 0, sizeof B->st); std::memset(B->glob, 0, sizeof B->glob); }
// raw access for tests: put every env in a given state (101 floats each)
void re_set_states(void* h, const float* s) { Batch* B = (Batch*)h; for (int i = 0; i < B->n; i++) { Env& e = B->env[i]; set_pool_state(*B, e, s + (size_t)i * NSTATE, false); e.hit = s[(size_t)i * NSTATE + 97] > .5f; read_all(e); potentials(*B, e, e.pot); } }
}
