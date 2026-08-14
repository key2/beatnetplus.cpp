// stage-by-stage comparison of the ggml graph path vs the scalar CPU path
#include "common.h"
#include "compute.h"
#include "model.h"

#include <cmath>
#include <cstdio>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.gguf feats.npy\n", argv[0]); return 1; }

    beatnet_model m;
    if (!m.load(argv[1])) return 1;
    m.init_compute(4, true);

    npy_array feats;
    if (!npy_load(argv[2], feats)) return 1;
    const int64_t T = std::min<int64_t>(8, feats.shape[0]);
    const int D = m.dim_in, H = m.num_cells;

    // ---- CPU reference for stage 1: conv+pool+linear0+W_ih0 proj ----
    const int CONV_OUT = D - 10 + 1, POOL_OUT = CONV_OUT / 2, FLAT = 2 * POOL_OUT;
    std::vector<float> ref_gates((size_t) T * 4 * H);
    for (int64_t t = 0; t < T; t++) {
        const float * f = feats.data.data() + (size_t) t * D;
        std::vector<float> conv(2 * CONV_OUT), flat(FLAT), x(H);
        for (int ch = 0; ch < 2; ch++)
            for (int p = 0; p < CONV_OUT; p++) {
                float acc = m.conv1_b[ch];
                for (int k = 0; k < 10; k++) acc += m.conv1_w[ch * 10 + k] * f[p + k];
                conv[ch * CONV_OUT + p] = acc > 0 ? acc : 0;
            }
        for (int ch = 0; ch < 2; ch++)
            for (int p = 0; p < POOL_OUT; p++)
                flat[ch * POOL_OUT + p] = std::max(conv[ch * CONV_OUT + 2 * p], conv[ch * CONV_OUT + 2 * p + 1]);
        for (int o = 0; o < H; o++) {
            float acc = m.linear0_b[o];
            for (int i = 0; i < FLAT; i++) acc += m.linear0_w[(size_t) o * FLAT + i] * flat[i];
            x[o] = acc;
        }
        for (int r = 0; r < 4 * H; r++) {
            float acc = m.lstm[0].b_ih[r] + m.lstm[0].b_hh[r];
            for (int i = 0; i < H; i++) acc += m.lstm[0].w_ih[(size_t) r * H + i] * x[i];
            ref_gates[(size_t) t * 4 * H + r] = acc;
        }
    }

    // ---- graph stage 1 (mirrors infer_graph's graph A) ----
    const size_t ctx_size = ggml_tensor_overhead() * 64 + ggml_graph_overhead();
    struct ggml_init_params ip = {ctx_size, nullptr, true};
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, T);
    ggml_set_input(in);
    struct ggml_tensor * im = ggml_im2col(ctx, m.t_conv_w, in, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F32);
    struct ggml_tensor * conv0 = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, m.t_conv_w, 10, 2), im); // (2,279,T)
    struct ggml_tensor * conv = ggml_cont(ctx, ggml_permute(ctx, conv0, 1, 0, 2, 3));           // (279,2,T)
    struct ggml_tensor * biased = ggml_add(ctx, conv0, m.t_conv_b);
    struct ggml_tensor * rel = ggml_cont(ctx, ggml_permute(ctx, ggml_relu(ctx, biased), 1, 0, 2, 3));
    struct ggml_tensor * pool = ggml_pool_1d(ctx, rel, GGML_OP_POOL_MAX, 2, 2, 0);
    struct ggml_tensor * flat = ggml_reshape_2d(ctx, ggml_cont(ctx, pool), FLAT, T);
    struct ggml_tensor * lin0 = ggml_add(ctx, ggml_mul_mat(ctx, m.t_lin0_w, flat), m.t_lin0_b);
    struct ggml_tensor * g = ggml_add(ctx, ggml_mul_mat(ctx, m.t_w_ih[0], lin0), m.t_bias[0]);
    ggml_set_output(conv); ggml_set_output(pool); ggml_set_output(lin0); ggml_set_output(g);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, g);
    ggml_build_forward_expand(gf, conv);
    ggml_build_forward_expand(gf, pool);
    ggml_build_forward_expand(gf, lin0);

    graph_runner runner(GGML_DEFAULT_GRAPH_SIZE, 4);
    if (!runner.alloc(gf)) return 1;
    ggml_backend_tensor_set(in, feats.data.data(), 0, (size_t) T * D * sizeof(float));
    if (!runner.compute(gf)) return 1;

    // conv output check (before bias/relu): CPU version without bias
    {
        std::vector<float> gc((size_t) ggml_nelements(conv));
        ggml_backend_tensor_get(conv, gc.data(), 0, ggml_nbytes(conv));
        printf("conv  ne = %lld %lld %lld\n", (long long) conv->ne[0], (long long) conv->ne[1], (long long) conv->ne[2]);
        float md = 0;
        for (int64_t t = 0; t < T; t++)
            for (int ch = 0; ch < 2; ch++)
                for (int p = 0; p < CONV_OUT; p++) {
                    float ref = 0;
                    const float * f = feats.data.data() + (size_t) t * D;
                    for (int k = 0; k < 10; k++) ref += m.conv1_w[ch * 10 + k] * f[p + k];
                    const float got = gc[((size_t) t * 2 + ch) * CONV_OUT + p];
                    md = std::max(md, std::fabs(ref - got));
                }
        printf("conv (no bias) max|d| = %.3e\n", md);
        // dump a few values for frame 0, both channels, and candidate formulas
        const float * f = feats.data.data();
        for (int ch = 0; ch < 2; ch++) {
            printf("ch%d p0..3 graph : ", ch);
            for (int p = 0; p < 4; p++) printf("% .5f ", gc[(size_t) ch * CONV_OUT + p]);
            printf("\n        xcorr  : ");
            for (int p = 0; p < 4; p++) {
                float r = 0;
                for (int k = 0; k < 10; k++) r += m.conv1_w[ch * 10 + k] * f[p + k];
                printf("% .5f ", r);
            }
            printf("\n        flipped: ");
            for (int p = 0; p < 4; p++) {
                float r = 0;
                for (int k = 0; k < 10; k++) r += m.conv1_w[ch * 10 + 9 - k] * f[p + k];
                printf("% .5f ", r);
            }
            printf("\n");
        }
    }
    {
        std::vector<float> gp((size_t) ggml_nelements(pool));
        ggml_backend_tensor_get(pool, gp.data(), 0, ggml_nbytes(pool));
        printf("pool  ne = %lld %lld %lld\n", (long long) pool->ne[0], (long long) pool->ne[1], (long long) pool->ne[2]);
    }
    {
        std::vector<float> gl((size_t) T * H);
        ggml_backend_tensor_get(lin0, gl.data(), 0, (size_t) T * H * sizeof(float));
        // CPU lin0 reference is embedded in ref_gates path; recompute quickly for frame 0
        printf("lin0[0][:4]  graph: %.5f %.5f %.5f %.5f\n", gl[0], gl[1], gl[2], gl[3]);
    }
    {
        std::vector<float> gg((size_t) T * 4 * H);
        ggml_backend_tensor_get(g, gg.data(), 0, gg.size() * sizeof(float));
        printf("gates max|d| = %.3e\n", max_abs_diff(gg.data(), ref_gates.data(), gg.size()));
    }
    ggml_free(ctx);
    return 0;
}
