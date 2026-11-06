import java.nio.file.*;
import java.util.*;

/**
 * Diagnostic : sur une population finale, existe-t-il des chaînes d'éjection de degré 6 (trois échanges de paires
 * dont les écarts sur les tables s'annulent) qui font monter H(X), alors que les échanges valides (degré 2) et les
 * doubles échanges compensés (degré 4) n'en trouvent plus ?
 *
 * Comme Deg4Diag : une paire cassante (p, q, A) échange A entre les personas p et q ; son écart sur les tables est haché
 * linéairement (Zobrist additif). Un mouvement exact de degré 4 vérifie h1 + h2 = 0, de degré 6 h1 + h2 + h3 = 0 (les
 * paires peuvent échanger des ensembles différents). Chaque table cassée par la première paire doit être réparée par
 * l'une des deux autres : on prend pour g2 les paires qui touchent une table du support de g1, puis g3 par la table de
 * hachage. Chaque mouvement trouvé est revérifié table par table (Deg4Diag.exact).
 *
 * Score : N·ΔH(X) = -Δ Σ_c n_c ln n_c (objectif entropie).
 *
 * Usage : java -cp out Deg6Diag <contraintes.csv> <fmax> <budget g1 x g2 (millions)> <population.csv>...
 */
public final class Deg6Diag {
    static Instance in;
    static int K, N, T;
    static HashMap<Long, Integer> cnt;

    public static void main(String[] args) throws Exception {
        in = Instance.load(Paths.get(args[0]));
        int fmax = Integer.parseInt(args[1]);
        long budget = (long) (Double.parseDouble(args[2]) * 1e6);
        K = in.K; N = in.N; T = in.T;
        Deg4Diag.in = in; Deg4Diag.K = K; Deg4Diag.N = N;
        Deg4Diag.radix = new long[K];
        long r = 1;
        for (int a = K - 1; a >= 0; a--) { Deg4Diag.radix[a] = r; r *= in.dom[a]; }
        for (int f = 3; f < args.length; f++) {
            long t0 = System.nanoTime();
            System.out.println(args[f]);
            diag(CheckPopulation.read(in, Paths.get(args[f])), fmax, budget);
            System.out.printf(Locale.ROOT, "  (%.1f s)%n", (System.nanoTime() - t0) / 1e9);
        }
    }

    static double dl(int n) { return n == 0 ? 0 : n * Math.log(n); }

    /** N·ΔH(X) si les personas o deviennent n ; NaN si une persona ancienne est indisponible. */
    static double gainH(long[] o, long[] n) {
        HashMap<Long, Integer> dv = new HashMap<>();
        for (long k : o) dv.merge(k, -1, Integer::sum);
        for (long k : n) dv.merge(k, 1, Integer::sum);
        double g = 0;
        for (Map.Entry<Long, Integer> e : dv.entrySet()) {
            int c = cnt.getOrDefault(e.getKey(), 0), c2 = c + e.getValue();
            if (c2 < 0) return Double.NaN;
            g -= dl(c2) - dl(c);
        }
        return g;
    }

    /** Comptes d'un mouvement : total, exacts, gain H > 0, meilleur gain. */
    static final class Tally {
        long found, bad, unavailable, up; double best = Double.NEGATIVE_INFINITY;
        final HashSet<Long> seen = new HashSet<>();
        void add(long[] o, long[] n) {
            long[] so = o.clone(), sn = n.clone(); Arrays.sort(so); Arrays.sort(sn);
            if (Arrays.equals(so, sn)) return;              // simple permutation
            long hk = 0;
            for (long k : so) hk = hk * 0x9E3779B97F4A7C15L + k;
            for (long k : sn) hk = hk * 0x9E3779B97F4A7C15L + k;
            if (!seen.add(hk)) return;
            if (!Deg4Diag.exact(o, n)) { bad++; return; }
            double g = gainH(o, n);
            if (Double.isNaN(g)) { unavailable++; return; }
            found++;
            if (g > 1e-9) up++;
            best = Math.max(best, g);
        }
        String line() {
            return String.format(Locale.ROOT, "mouvements exacts=%d, gain H > 0 : %d, meilleur N·ΔH=%.3f (faux positifs=%d, personas indisponibles=%d)",
                    found, up, found == 0 ? 0 : best, bad, unavailable);
        }
    }

    static void diag(int[][] pop, int fmax, long budget) {
        cnt = new HashMap<>();
        for (int[] x : pop) cnt.merge(Deg4Diag.key(x), 1, Integer::sum);
        double h = 0;
        for (int c : cnt.values()) h -= c / (double) N * Math.log(c / (double) N);
        long[] ps = cnt.keySet().stream().mapToLong(Long::longValue).sorted().toArray();
        int P = ps.length;
        System.out.printf(Locale.ROOT, "  personas=%d, H=%.4f%n", P, h);
        int[][] px = new int[P][];
        for (int p = 0; p < P; p++) px[p] = Deg4Diag.decode(ps[p]);
        int[] nb = new int[K];
        for (int t = 0; t < T; t++) { int m = 0; for (int b : in.scope[t]) m |= 1 << b; for (int b : in.scope[t]) nb[b] |= m; }
        int[] tmask = new int[T];
        for (int t = 0; t < T; t++) for (int b : in.scope[t]) tmask[t] |= 1 << b;
        Random rz = new Random(12345);
        long[][] z = new long[T][];
        for (int t = 0; t < T; t++) { z[t] = new long[in.target[t].length]; for (int c = 0; c < z[t].length; c++) z[t][c] = rz.nextLong(); }

        // paires cassantes canoniques (p, q, A), comme Deg4Diag ; support = tables dont l'écart n'est pas nul
        Tally sw2 = new Tally();
        long[] gh = new long[1 << 16], gsup = new long[1 << 16]; int[] gp = new int[1 << 16], gq = new int[1 << 16], gA = new int[1 << 16];
        int gn = 0;
        for (int p = 0; p < P; p++) for (int q = p + 1; q < P; q++) {
            int d = 0;
            for (int b = 0; b < K; b++) if (px[p][b] != px[q][b]) d |= 1 << b;
            int low = d & -d, rest = d & ~low;
            for (int sub = rest; ; sub = (sub - 1) & rest) {
                int A = low | sub;
                if (A != d) {
                    int A2 = d & ~A;
                    int F = Math.min(Integer.bitCount(d & Deg4Diag.nbOf(nb, A) & ~A), Integer.bitCount(d & Deg4Diag.nbOf(nb, A2) & ~A2));
                    long ni = Deg4Diag.swapS(ps[p], ps[q], A), nj = Deg4Diag.swapS(ps[q], ps[p], A);
                    if (F == 0) sw2.add(new long[] { ps[p], ps[q] }, new long[] { ni, nj });
                    else if (F <= fmax) {
                        int[] yi = Deg4Diag.decode(ni), yj = Deg4Diag.decode(nj);
                        long hs = 0, sup = 0;
                        for (int t = 0; t < T; t++) {
                            if ((tmask[t] & A) == 0 || (tmask[t] & A2) == 0) continue;
                            long ht = z[t][in.cellOf(t, yi)] + z[t][in.cellOf(t, yj)] - z[t][in.cellOf(t, px[p])] - z[t][in.cellOf(t, px[q])];
                            if (ht != 0) { hs += ht; sup |= 1L << t; }
                        }
                        if (sup != 0) {
                            if (gn == gh.length) {
                                gh = Arrays.copyOf(gh, 2 * gn); gsup = Arrays.copyOf(gsup, 2 * gn);
                                gp = Arrays.copyOf(gp, 2 * gn); gq = Arrays.copyOf(gq, 2 * gn); gA = Arrays.copyOf(gA, 2 * gn);
                            }
                            gh[gn] = hs; gsup[gn] = sup; gp[gn] = p; gq[gn] = q; gA[gn] = A; gn++;
                        }
                    }
                }
                if (sub == 0) break;
            }
        }
        System.out.println("  degré 2 (échanges valides) : " + sw2.line());

        HashMap<Long, List<Integer>> byH = new HashMap<>();
        for (int g = 0; g < gn; g++) byH.computeIfAbsent(gh[g], k -> new ArrayList<>()).add(g);
        List<List<Integer>> byT = new ArrayList<>();
        for (int t = 0; t < T; t++) byT.add(new ArrayList<>());
        for (int g = 0; g < gn; g++) for (int t = 0; t < T; t++) if ((gsup[g] >> t & 1) != 0) byT.get(t).add(g);
        System.out.printf(Locale.ROOT, "  paires cassantes (|F| ≤ %d) : %d%n", fmax, gn);

        Tally m4 = new Tally();
        long up4same = 0;
        for (int g = 0; g < gn; g++) {
            List<Integer> opp = byH.get(-gh[g]);
            if (opp == null) continue;
            for (int g2 : opp) {
                if (g2 <= g) continue;
                // même S possible (forme cherchée par Declone) si A1 et A2 (ou son complément) coïncident sur d1 ∩ d2
                int d1 = diffOf(px[gp[g]], px[gq[g]]), d2 = diffOf(px[gp[g2]], px[gq[g2]]), m = d1 & d2;
                boolean same = (gA[g] & m) == (gA[g2] & m) || (gA[g] & m) == (~gA[g2] & m);
                long up = m4.up;
                m4.add(moveOld(ps, gp, gq, g, g2), moveNew(ps, gp, gq, gA, g, g2));
                if (same && m4.up > up) up4same++;
            }
        }
        System.out.println("  degré 4 : " + m4.line() + ", dont gain H > 0 avec le même S : " + up4same);

        // degré 6 : g2 touche une table du support de g1, g3 = -(h1 + h2) ; g1 parcouru dans un ordre aléatoire
        Tally m6 = new Tally();
        int[] order = new int[gn];
        for (int g = 0; g < gn; g++) order[g] = g;
        Random ro = new Random(7);
        for (int g = gn - 1; g > 0; g--) { int x = ro.nextInt(g + 1), y = order[g]; order[g] = order[x]; order[x] = y; }
        long work = 0; int g1done = 0;
        for (int g1 : order) {
            if (work >= budget) break;
            g1done++;
            HashSet<Integer> g2s = new HashSet<>();
            for (int t = 0; t < T; t++) if ((gsup[g1] >> t & 1) != 0) g2s.addAll(byT.get(t));
            for (int g2 : g2s) {
                work++;
                if (g2 == g1 || gh[g1] + gh[g2] == 0) continue;
                List<Integer> g3s = byH.get(-(gh[g1] + gh[g2]));
                if (g3s == null) continue;
                for (int g3 : g3s) {
                    if (g3 == g1 || g3 == g2) continue;
                    long[] o = { ps[gp[g1]], ps[gq[g1]], ps[gp[g2]], ps[gq[g2]], ps[gp[g3]], ps[gq[g3]] };
                    long[] n = new long[6];
                    int[] gs = { g1, g2, g3 };
                    for (int s = 0; s < 3; s++) {
                        n[2 * s] = Deg4Diag.swapS(o[2 * s], o[2 * s + 1], gA[gs[s]]);
                        n[2 * s + 1] = Deg4Diag.swapS(o[2 * s + 1], o[2 * s], gA[gs[s]]);
                    }
                    m6.add(o, n);
                }
            }
        }
        System.out.printf(Locale.ROOT, "  degré 6 : %s%n    (premières paires explorées : %d/%d, couples (g1, g2) : %d)%n", m6.line(), g1done, gn, work);
    }

    static int diffOf(int[] x, int[] y) { int d = 0; for (int b = 0; b < K; b++) if (x[b] != y[b]) d |= 1 << b; return d; }

    static long[] moveOld(long[] ps, int[] gp, int[] gq, int a, int b) {
        return new long[] { ps[gp[a]], ps[gq[a]], ps[gp[b]], ps[gq[b]] };
    }

    static long[] moveNew(long[] ps, int[] gp, int[] gq, int[] gA, int a, int b) {
        return new long[] {
                Deg4Diag.swapS(ps[gp[a]], ps[gq[a]], gA[a]), Deg4Diag.swapS(ps[gq[a]], ps[gp[a]], gA[a]),
                Deg4Diag.swapS(ps[gp[b]], ps[gq[b]], gA[b]), Deg4Diag.swapS(ps[gq[b]], ps[gp[b]], gA[b]) };
    }
}
