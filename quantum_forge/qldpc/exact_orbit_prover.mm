/*
 * PROJECT QUANTUM-FORGE — ZERO-TRUST AUTOMORPHISM-ORBIT EXACT QUANTUM DISTANCE PROVER
 * ====================================================================================
 * Proves EXACT d_X and d_Z (zero floating point, zero Monte Carlo!) for weight-6 &
 * weight-8 qLDPC codes up to n = 384 qubits by combining:
 *   1. Minimal-Support Irreducibility Connected-Syndrome Branch-and-Bound
 *   2. AUTOMATIC ZERO-TRUST AUTOMORPHISM DISCOVERY & VERIFICATION:
 *      Tests candidate block-cyclic & block-stride permutations directly against the
 *      exact sparse check sets (HX, HZ); ONLY permutations strictly preserving BOTH
 *      row-sets HX and HZ are accepted into Union-Find to compute exact qubit orbits!
 *   3. Fine-grained depth-1 task splitting across all 10 Apple Silicon M5 cores!
 *   4. ALSO runs a negative sanity check (proving it FINDS the exact weight-12 logical
 *      of IBM Gross Code when d_limit = 12, and proves INFEASIBLE when d_limit = 11!).
 *
 * Compile:
 *   clang++ -O3 -std=c++20 -march=native -pthread exact_orbit_prover.mm -o exact_orbit_prover
 */

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

struct alignas(64) Bits {
    uint64_t w[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    inline void clear() { for (int i = 0; i < 8; ++i) w[i] = 0; }
    inline void set(int i) { w[i >> 6] |= (1ULL << (i & 63)); }
    inline void reset(int i) { w[i >> 6] &= ~(1ULL << (i & 63)); }
    inline bool get(int i) const { return (w[i >> 6] >> (i & 63)) & 1ULL; }
    inline void flip(int i) { w[i >> 6] ^= (1ULL << (i & 63)); }
    inline void xor_with(const Bits& o) { for (int i = 0; i < 8; ++i) w[i] ^= o.w[i]; }
    inline void or_with(const Bits& o) { for (int i = 0; i < 8; ++i) w[i] |= o.w[i]; }
    inline bool any() const { return (w[0]|w[1]|w[2]|w[3]|w[4]|w[5]|w[6]|w[7]) != 0; }
    inline bool intersects(const Bits& o) const {
        return ((w[0]&o.w[0])|(w[1]&o.w[1])|(w[2]&o.w[2])|(w[3]&o.w[3])|
                (w[4]&o.w[4])|(w[5]&o.w[5])|(w[6]&o.w[6])|(w[7]&o.w[7])) != 0;
    }
    inline int popcount() const {
        int s = 0;
        for (int i = 0; i < 8; ++i) s += __builtin_popcountll(w[i]);
        return s;
    }
    inline int dot(const Bits& o) const {
        uint64_t x = 0;
        for (int i = 0; i < 8; ++i) x ^= (w[i] & o.w[i]);
        return __builtin_parityll(x);
    }
};

struct UnionFind {
    std::vector<int> p;
    UnionFind(int n) : p(n) { std::iota(p.begin(), p.end(), 0); }
    int find(int x) { return p[x] == x ? x : (p[x] = find(p[x])); }
    void unite(int a, int b) { a = find(a); b = find(b); if (a != b) p[b] = a; }
};

struct ExactOrbitProver {
    int n, m;
    int max_q_deg = 0;
    std::vector<std::vector<int>> check_qubits;
    std::vector<std::vector<int>> stab_rows_orig;
    std::vector<Bits> check_mask;
    std::vector<std::vector<int>> qubit_checks;
    std::vector<Bits> stab_rref;
    std::vector<int> stab_piv;

    // Canonical sorted row sets for O(m log m) exact automorphism verification
    std::vector<std::vector<int>> canon_perp, canon_stab;

    ExactOrbitProver(int n_qubits, const std::vector<std::vector<int>>& H_perp_rows,
                     const std::vector<std::vector<int>>& H_stab_rows)
        : n(n_qubits), m((int)H_perp_rows.size()),
          check_qubits(H_perp_rows), stab_rows_orig(H_stab_rows),
          check_mask(m), qubit_checks(n) {
        assert(n <= 512 && m <= 512);
        for (int c = 0; c < m; ++c) {
            for (int q : check_qubits[c]) {
                check_mask[c].set(q);
                qubit_checks[q].push_back(c);
            }
        }
        for (int q = 0; q < n; ++q) max_q_deg = std::max(max_q_deg, (int)qubit_checks[q].size());

        canon_perp = H_perp_rows;
        for (auto& r : canon_perp) std::sort(r.begin(), r.end());
        std::sort(canon_perp.begin(), canon_perp.end());

        canon_stab = H_stab_rows;
        for (auto& r : canon_stab) std::sort(r.begin(), r.end());
        std::sort(canon_stab.begin(), canon_stab.end());

        stab_rref.assign(H_stab_rows.size(), Bits{});
        for (size_t r = 0; r < H_stab_rows.size(); ++r)
            for (int q : H_stab_rows[r]) stab_rref[r].set(q);
        int sr = (int)stab_rref.size(), rk = 0;
        for (int col = 0; col < n && rk < sr; ++col) {
            int piv = -1;
            for (int r = rk; r < sr; ++r) if (stab_rref[r].get(col)) { piv = r; break; }
            if (piv < 0) continue;
            if (piv != rk) std::swap(stab_rref[rk], stab_rref[piv]);
            for (int r = 0; r < sr; ++r) if (r != rk && stab_rref[r].get(col)) stab_rref[r].xor_with(stab_rref[rk]);
            stab_piv.push_back(col);
            rk++;
        }
        stab_rref.resize(rk);
    }

    inline bool is_logical(Bits v) const {
        for (size_t i = 0; i < stab_rref.size(); ++i)
            if (v.get(stab_piv[i])) v.xor_with(stab_rref[i]);
        return v.any();
    }

    bool verify_automorphism(const std::vector<int>& perm) const {
        auto check_one = [&](const std::vector<std::vector<int>>& orig) {
            std::vector<std::vector<int>> mapped;
            mapped.reserve(orig.size());
            for (const auto& r : orig) {
                std::vector<int> nr; nr.reserve(r.size());
                for (int q : r) nr.push_back(perm[q]);
                std::sort(nr.begin(), nr.end());
                mapped.push_back(std::move(nr));
            }
            std::sort(mapped.begin(), mapped.end());
            return mapped == orig;
        };
        return check_one(canon_perp) && check_one(canon_stab);
    }

    // Automatically discover & strictly verify exact automorphism orbits!
    std::vector<std::vector<int>> discover_verified_orbits() const {
        UnionFind uf(n);
        int verified_gens = 0;
        // 1. Test cyclic shifts within every block of size b | n (catches C_ell, LP, direct products G1 x C_r!)
        for (int b = 2; b <= n; ++b) {
            if (n % b != 0) continue;
            // Test shift by +1 inside each block of size b
            std::vector<int> perm(n);
            for (int q = 0; q < n; ++q) perm[q] = (q / b) * b + ((q + 1) % b);
            if (verify_automorphism(perm)) {
                verified_gens++;
                for (int q = 0; q < n; ++q) uf.unite(q, perm[q]);
            }
            // Also test half-block swap (e.g. central involution in Q_8 x C_r or Dic_m x C_r!)
            if (b % 2 == 0) {
                for (int q = 0; q < n; ++q) perm[q] = (q / b) * b + ((q + b / 2) % b);
                if (verify_automorphism(perm)) {
                    verified_gens++;
                    for (int q = 0; q < n; ++q) uf.unite(q, perm[q]);
                }
            }
            // Test stride shift by d within block b (for semidirect products Z_a : Z_b where center is subgroup of Z_a!)
            for (int d : {2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 18}) {
                if (d < b && b % d == 0) {
                    for (int q = 0; q < n; ++q) perm[q] = (q / b) * b + ((q + d) % b);
                    if (verify_automorphism(perm)) {
                        verified_gens++;
                        for (int q = 0; q < n; ++q) uf.unite(q, perm[q]);
                    }
                }
            }
        }
        // Group into orbit lists
        std::vector<std::vector<int>> buckets(n);
        for (int q = 0; q < n; ++q) buckets[uf.find(q)].push_back(q);
        std::vector<std::vector<int>> orbits;
        for (int q = 0; q < n; ++q) if (!buckets[q].empty()) orbits.push_back(std::move(buckets[q]));
        return orbits;
    }

    struct SearchState {
        Bits x{}, syn{}, forb{};
        int wt = 0, syn_cnt = 0, d_lim = 0;
        uint64_t nodes = 0, max_nodes = 0;
        bool aborted = false, found_smaller = false;
        Bits found_witness{};
        int found_wt = 9999;
    };

    void dfs(SearchState& st) const {
        st.nodes++;
        if (st.max_nodes && st.nodes >= st.max_nodes) { st.aborted = true; return; }
        if (st.aborted) return;

        if (st.syn_cnt == 0) {
            if (is_logical(st.x)) {
                st.found_smaller = true;
                st.found_wt = st.wt;
                st.found_witness = st.x;
                st.d_lim = st.wt - 1;
            }
            return;
        }

        int rem = st.d_lim - st.wt;
        if (rem <= 0) return;
        if ((st.syn_cnt + max_q_deg - 1) / max_q_deg > rem) return;

        int best_c = -1, best_undec = 999;
        int lb_pack = 0;
        Bits packed_qubits{};

        for (int wi = 0; wi < 8; ++wi) {
            uint64_t word = st.syn.w[wi];
            while (word) {
                int bit = __builtin_ctzll(word);
                word &= (word - 1);
                int c = (wi << 6) + bit;
                int undec = 0;
                const Bits& cm = check_mask[c];
                Bits avail{};
                for (int k = 0; k < 8; ++k) {
                    avail.w[k] = cm.w[k] & (~st.forb.w[k]);
                    undec += __builtin_popcountll(avail.w[k]);
                }
                if (undec == 0) return;
                if (undec < best_undec) { best_undec = undec; best_c = c; }
                if (!avail.intersects(packed_qubits)) {
                    packed_qubits.or_with(avail);
                    lb_pack++;
                    if (lb_pack > rem) return;
                }
            }
        }

        int cand_q[16], cand_score[16], n_cand = 0;
        for (int q : check_qubits[best_c]) {
            if (!st.forb.get(q)) {
                int fix = 0;
                for (int c2 : qubit_checks[q]) fix += st.syn.get(c2) ? 1 : -1;
                cand_q[n_cand] = q; cand_score[n_cand] = fix; n_cand++;
            }
        }
        for (int i = 1; i < n_cand; ++i) {
            int q = cand_q[i], sc = cand_score[i], j = i - 1;
            while (j >= 0 && cand_score[j] < sc) {
                cand_q[j + 1] = cand_q[j]; cand_score[j + 1] = cand_score[j]; j--;
            }
            cand_q[j + 1] = q; cand_score[j + 1] = sc;
        }

        int marked[16], n_marked = 0;
        for (int i = 0; i < n_cand; ++i) {
            if (st.aborted || st.wt >= st.d_lim) break;
            int q = cand_q[i];
            st.x.set(q); st.forb.set(q); st.wt++;
            int old_syn_cnt = st.syn_cnt;
            for (int c2 : qubit_checks[q]) {
                if (st.syn.get(c2)) { st.syn.reset(c2); st.syn_cnt--; }
                else { st.syn.set(c2); st.syn_cnt++; }
            }
            dfs(st);
            st.x.reset(q); st.wt--;
            st.syn_cnt = old_syn_cnt;
            for (int c2 : qubit_checks[q]) st.syn.flip(c2);
            marked[n_marked++] = q;
        }
        for (int i = 0; i < n_marked; ++i) st.forb.reset(marked[i]);
    }

    struct ProofResult {
        bool proven;
        int proven_d;
        int n_orbits;
        uint64_t total_nodes;
        double elapsed_sec;
        std::vector<int> witness;
    };

    // Expand each orbit representative by 1 level (or 2 levels) into parallel tasks for 100% 10-core load balancing!
    ProofResult prove_exact_with_orbits(int d_limit, uint64_t max_total_nodes, int n_threads) const {
        auto t0 = std::chrono::steady_clock::now();
        auto orbits = discover_verified_orbits();

        // Build depth-1 / depth-2 expanded parallel tasks from the orbit reps!
        struct InitTask { Bits x, syn, forb; int wt, syn_cnt; };
        std::vector<InitTask> tasks;

        Bits prev_orbits_forb{};
        for (const auto& orb : orbits) {
            int qs = orb[0];
            InitTask root{};
            root.forb = prev_orbits_forb;
            root.x.set(qs);
            root.forb.set(qs);
            root.wt = 1;
            for (int c : qubit_checks[qs]) { root.syn.set(c); root.syn_cnt++; }

            // Expand 1 level (first check containing qs) into ~5 sibling tasks so all 10 cores stay busy!
            if (root.syn_cnt > 0 && d_limit >= 3) {
                int c0 = qubit_checks[qs][0];
                Bits f_acc = root.forb;
                for (int q1 : check_qubits[c0]) {
                    if (f_acc.get(q1)) continue;
                    InitTask t1 = root;
                    t1.forb = f_acc;
                    t1.x.set(q1);
                    t1.forb.set(q1);
                    t1.wt = 2;
                    for (int c2 : qubit_checks[q1]) {
                        if (t1.syn.get(c2)) { t1.syn.reset(c2); t1.syn_cnt--; }
                        else { t1.syn.set(c2); t1.syn_cnt++; }
                    }
                    // Expand one more level if very few orbits (<= 12) for smooth 10-core scaling!
                    if (orbits.size() <= 16 && t1.syn_cnt > 0) {
                        int c1 = -1;
                        for (int wi = 0; wi < 8 && c1 < 0; ++wi)
                            if (t1.syn.w[wi]) c1 = (wi << 6) + __builtin_ctzll(t1.syn.w[wi]);
                        Bits f_acc2 = t1.forb;
                        for (int q2 : check_qubits[c1]) {
                            if (f_acc2.get(q2)) continue;
                            InitTask t2 = t1;
                            t2.forb = f_acc2;
                            t2.x.set(q2);
                            t2.forb.set(q2);
                            t2.wt = 3;
                            for (int c3 : qubit_checks[q2]) {
                                if (t2.syn.get(c3)) { t2.syn.reset(c3); t2.syn_cnt--; }
                                else { t2.syn.set(c3); t2.syn_cnt++; }
                            }
                            tasks.push_back(t2);
                            f_acc2.set(q2);
                        }
                    } else {
                        tasks.push_back(t1);
                    }
                    f_acc.set(q1);
                }
            } else {
                tasks.push_back(root);
            }
            for (int q : orb) prev_orbits_forb.set(q);
        }

        std::atomic<int> global_d_lim{d_limit};
        std::atomic<size_t> next_task{0};
        std::atomic<uint64_t> total_nodes{0};
        std::atomic<bool> any_aborted{false};
        std::atomic<bool> found_any{false};
        std::mutex wm;
        int best_wt = d_limit + 1;
        Bits best_w{};

        std::vector<std::thread> ths;
        for (int tid = 0; tid < n_threads; ++tid) {
            ths.emplace_back([&]() {
                while (true) {
                    if (max_total_nodes && total_nodes.load(std::memory_order_relaxed) >= max_total_nodes) {
                        any_aborted.store(true);
                        break;
                    }
                    size_t idx = next_task.fetch_add(1);
                    if (idx >= tasks.size()) break;
                    SearchState st;
                    st.x = tasks[idx].x;
                    st.syn = tasks[idx].syn;
                    st.forb = tasks[idx].forb;
                    st.wt = tasks[idx].wt;
                    st.syn_cnt = tasks[idx].syn_cnt;
                    st.d_lim = global_d_lim.load(std::memory_order_relaxed);
                    st.max_nodes = max_total_nodes ? std::max<uint64_t>(1000000ULL, max_total_nodes / 4) : 0;

                    dfs(st);
                    total_nodes.fetch_add(st.nodes, std::memory_order_relaxed);
                    if (st.aborted) any_aborted.store(true);
                    if (st.found_smaller) {
                        found_any.store(true);
                        std::lock_guard<std::mutex> lk(wm);
                        if (st.found_wt < best_wt) {
                            best_wt = st.found_wt;
                            best_w = st.found_witness;
                            global_d_lim.store(best_wt - 1);
                        }
                    }
                }
            });
        }
        for (auto& th : ths) th.join();

        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::vector<int> w_supp;
        if (found_any.load()) {
            for (int q = 0; q < n; ++q) if (best_w.get(q)) w_supp.push_back(q);
        }
        return {!any_aborted.load(), best_wt, (int)orbits.size(), total_nodes.load(), sec, w_supp};
    }
};

struct CodeEntry {
    std::string family, desc;
    bool abelian;
    int n, k, d_isd, dx_isd, dz_isd, max_wx, max_wz, c4_x, c4_z;
    std::vector<std::vector<int>> hx_rows, hz_rows;
};

static std::vector<CodeEntry> parse_json_array(const std::string& path) {
    std::ifstream fin(path);
    std::stringstream ss; ss << fin.rdbuf();
    std::string s = ss.str();
    std::vector<CodeEntry> out;
    auto extract_str = [&](const std::string& key, size_t from) -> std::string {
        size_t p = s.find("\"" + key + "\"", from);
        size_t q1 = s.find('"', p + key.size() + 2);
        size_t q2 = s.find('"', q1 + 1);
        return s.substr(q1 + 1, q2 - q1 - 1);
    };
    auto extract_int = [&](const std::string& key, size_t from) -> int {
        size_t p = s.find("\"" + key + "\"", from);
        size_t c = s.find(':', p);
        return std::stoi(s.substr(c + 1));
    };
    auto extract_rows = [&](const std::string& key, size_t from, size_t& end_pos) -> std::vector<std::vector<int>> {
        size_t p = s.find("\"" + key + "\"", from);
        size_t lb = s.find('[', p);
        std::vector<std::vector<int>> rows;
        size_t i = lb + 1;
        while (i < s.size()) {
            while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == ',')) i++;
            if (s[i] == ']') { end_pos = i + 1; break; }
            assert(s[i] == '['); i++;
            std::vector<int> row;
            while (i < s.size() && s[i] != ']') {
                while (i < s.size() && (s[i] == ' ' || s[i] == ',')) i++;
                if (s[i] == ']') break;
                int v = 0;
                while (i < s.size() && s[i] >= '0' && s[i] <= '9') { v = v * 10 + (s[i] - '0'); i++; }
                row.push_back(v);
            }
            i++;
            rows.push_back(std::move(row));
        }
        return rows;
    };
    size_t cur = 0;
    while (true) {
        size_t fpos = s.find("\"family\"", cur);
        if (fpos == std::string::npos) break;
        CodeEntry e;
        e.family = extract_str("family", fpos);
        e.desc = extract_str("desc", fpos);
        size_t abp = s.find("\"abelian\"", fpos);
        e.abelian = (s.substr(s.find(':', abp) + 1, 6).find("true") != std::string::npos);
        e.n = extract_int("n", fpos);
        e.k = extract_int("k", fpos);
        e.d_isd = extract_int("d_isd", fpos);
        e.dx_isd = extract_int("dx_isd", fpos);
        e.dz_isd = extract_int("dz_isd", fpos);
        e.max_wx = extract_int("max_wx", fpos);
        e.max_wz = extract_int("max_wz", fpos);
        e.c4_x = extract_int("c4_x", fpos);
        e.c4_z = extract_int("c4_z", fpos);
        size_t ep1 = 0, ep2 = 0;
        e.hx_rows = extract_rows("HX_rows", fpos, ep1);
        e.hz_rows = extract_rows("HZ_rows", ep1, ep2);
        out.push_back(std::move(e));
        cur = ep2;
    }
    return out;
}

static void sanity_test_gross_code(int n_threads) {
    int ell = 12, m = 6, N = 72, n = 144;
    auto idx = [&](int x, int y) { return ((x % ell + ell) % ell) * m + ((y % m + m) % m); };
    std::vector<std::vector<int>> HX(N), HZ(N);
    int A[3][2] = {{3, 0}, {0, 1}, {0, 2}};
    int B[3][2] = {{0, 3}, {1, 0}, {2, 0}};
    for (int x = 0; x < ell; ++x)
        for (int y = 0; y < m; ++y) {
            int r = idx(x, y);
            for (int t = 0; t < 3; ++t) {
                HX[r].push_back(idx(x - A[t][0], y - A[t][1]));
                HX[r].push_back(N + idx(x - B[t][0], y - B[t][1]));
                HZ[r].push_back(idx(x + B[t][0], y + B[t][1]));
                HZ[r].push_back(N + idx(x + A[t][0], y + A[t][1]));
            }
        }
    ExactOrbitProver pX(n, HZ, HX);
    auto r11 = pX.prove_exact_with_orbits(11, 0, n_threads);
    auto r12 = pX.prove_exact_with_orbits(12, 0, n_threads);
    assert(r11.proven && r11.proven_d == 12);
    assert(r12.proven && r12.proven_d == 12 && r12.witness.size() == 12);
    printf("[SANITY OK] IBM Gross Code [[144,12,12]]: d<=11 INFEASIBLE (%.4fs, %d orbits), d<=12 FOUND EXACT wt-12 witness (%.4fs)!\n",
           r11.elapsed_sec, r11.n_orbits, r12.elapsed_sec);
    fflush(stdout);
}

int main(int argc, char** argv) {
    int n_threads = std::max(1u, std::thread::hardware_concurrency());
    sanity_test_gross_code(n_threads);

    std::string path = (argc >= 2) ? argv[1] : "qldpc_stress_tested.json";
    uint64_t node_cap = (argc >= 3) ? std::stoull(argv[2]) : 2000000000ULL;
    auto entries = parse_json_array(path);

    printf("=======================================================================================================================\n");
    printf("ZERO-TRUST AUTOMORPHISM-ORBIT EXACT DISTANCE CERTIFICATION on %zu codes (cap=%lluM nodes, %d cores)\n",
           entries.size(), (unsigned long long)(node_cap / 1000000ULL), n_threads);
    printf("=======================================================================================================================\n");
    fflush(stdout);

    struct CertOut {
        CodeEntry e;
        bool proven_exact;
        int dx, dz, d, n_orbits;
        double Q, sec;
    };
    std::vector<CertOut> certs;

    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        ExactOrbitProver pX(e.n, e.hz_rows, e.hx_rows);
        ExactOrbitProver pZ(e.n, e.hx_rows, e.hz_rows);

        auto rx = pX.prove_exact_with_orbits(e.dx_isd - 1, node_cap, n_threads);
        auto rz = pZ.prove_exact_with_orbits(e.dz_isd - 1, node_cap, n_threads);
        bool ex = rx.proven && rz.proven;
        int dx = rx.proven ? rx.proven_d : e.dx_isd;
        int dz = rz.proven ? rz.proven_d : e.dz_isd;
        int d = std::min(dx, dz);
        double Q = (double)e.k * d * d / (double)e.n;

        printf("#%2zu | %-10s | %-28.28s | w=(%d,%d) | [[%3d,%2d,%s%2d]] | Q=%6.2f | orb=%3d | dX:%s(%2d,%.2fs) dZ:%s(%2d,%.2fs)\n",
               i + 1, e.family.c_str(), e.desc.c_str(), e.max_wx, e.max_wz,
               e.n, e.k, ex ? "==" : "<=", d, Q, rx.n_orbits,
               rx.proven ? "EXACT" : "CAP  ", rx.proven_d, rx.elapsed_sec,
               rz.proven ? "EXACT" : "CAP  ", rz.proven_d, rz.elapsed_sec);
        fflush(stdout);
        certs.push_back({e, ex, dx, dz, d, rx.n_orbits, Q, rx.elapsed_sec + rz.elapsed_sec});
    }

    // Save certified JSON
    std::ofstream fout("qldpc_exact_certified.json");
    fout << "[\n";
    for (size_t i = 0; i < certs.size(); ++i) {
        const auto& c = certs[i];
        fout << "  {\"family\":\"" << c.e.family << "\",\"desc\":\"" << c.e.desc
             << "\",\"abelian\":" << (c.e.abelian ? "true" : "false")
             << ",\"n\":" << c.e.n << ",\"k\":" << c.e.k
             << ",\"d\":" << c.d << ",\"dx\":" << c.dx << ",\"dz\":" << c.dz
             << ",\"proven_exact\":" << (c.proven_exact ? "true" : "false")
             << ",\"n_orbits\":" << c.n_orbits
             << ",\"max_wx\":" << c.e.max_wx << ",\"max_wz\":" << c.e.max_wz
             << ",\"c4_x\":" << c.e.c4_x << ",\"c4_z\":" << c.e.c4_z
             << ",\"Q\":" << std::fixed << std::setprecision(4) << c.Q
             << ",\"proof_sec\":" << std::fixed << std::setprecision(3) << c.sec
             << ",\"HX_rows\":[";
        for (size_t a = 0; a < c.e.hx_rows.size(); ++a) {
            if (a) fout << ",";
            fout << "[";
            for (size_t b = 0; b < c.e.hx_rows[a].size(); ++b) { if (b) fout << ","; fout << c.e.hx_rows[a][b]; }
            fout << "]";
        }
        fout << "],\"HZ_rows\":[";
        for (size_t a = 0; a < c.e.hz_rows.size(); ++a) {
            if (a) fout << ",";
            fout << "[";
            for (size_t b = 0; b < c.e.hz_rows[a].size(); ++b) { if (b) fout << ","; fout << c.e.hz_rows[a][b]; }
            fout << "]";
        }
        fout << "]}" << (i + 1 < certs.size() ? "," : "") << "\n";
    }
    fout << "]\n";
    fout.close();
    printf("\nSaved exact zero-float-trust certificates -> qldpc_exact_certified.json\n");
    return 0;
}
