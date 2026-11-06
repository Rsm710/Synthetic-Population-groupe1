import java.nio.file.*;
import java.util.*;

/**
 * Polissage exhaustif (outil de mesure, non utilisé par GreedyMain) : sur une population exacte, applique les
 * mouvements qui font monter H(X), d'abord de degré 4 jusqu'à épuisement, puis de degré 6 ; relève H après chaque passe.
 *
 * Les mouvements sont ceux de Deg6Diag : des échanges de paires de personas dont les écarts sur les tables (hachés,
 * Zobrist additif) s'annulent, revérifiés table par table. Un mouvement exact (personas o -> n) le reste dans toute
 * population qui contient les personas o : chaque passe énumère les mouvements améliorants, puis les applique du
 * meilleur au moins bon en recalculant le gain et la disponibilité sur la population courante. La population est
 * revérifiée par Evaluation après chaque passe.
 *
 * Degré 6 : g1 parmi les paires qui touchent une persona en doublon (un mouvement qui fait monter H retire un individu
 * d'un paquet), g2 parmi les paires qui touchent une table du support de g1, g3 = -(h1 + h2) ; au plus budget couples
 * (g1, g2) par passe, g1 dans un ordre aléatoire ; arrêt après deux passes vides de suite. Budget 0 : degré 4 seul.
 *
 * Usage : java -cp out Polish <contraintes.csv> <fmax> <budget degré 6 par passe (millions)> <entrée.csv> <sortie.csv>
 */
public final class Polish {
    static Instance in;
    static int K, N, T;
    static int[] nb, tmask;
    static long[][] z;

    record Move(long[] o, long[] n, double gain) {}

    public static void main(String[] args) throws Exception {
        in = Instance.load(Paths.get(args[0]));
        int fmax = Integer.parseInt(args[1]);
        long budget = (long) (Double.parseDouble(args[2]) * 1e6);
        K = in.K; N = in.N; T = in.T;
        Deg4Diag.in = in; Deg4Diag.K = K; Deg4Diag.N = N;
        Deg4Diag.radix = new long[K];
        long r = 1;
        for (int a = K - 1; a >= 0; a--) { Deg4Diag.radix[a] = r; r *= in.dom[a]; }
        nb = new int[K];
        for (int t = 0; t < T; t++) { int m = 0; for (int b : in.scope[t]) m |= 1 << b; for (int b : in.scope[t]) nb[b] |= m; }
        tmask = new int[T];
        for (int t = 0; t < T; t++) for (int b : in.scope[t]) tmask[t] |= 1 << b;
        Random rz = new Random(12345);
        z = new long[T][];
        for (int t = 0; t < T; t++) { z[t] = new long[in.target[t].length]; for (int c = 0; c < z[t].length; c++) z[t][c] = rz.nextLong(); }

        int[][] pop = CheckPopulation.read(in, Paths.get(args[3]));
        long t0 = System.nanoTime();
        report(pop, "départ", t0);
        Random ro = new Random(7);
        for (int deg : budget > 0 ? new int[] { 4, 6 } : new int[] { 4 }) {
            // degré 4 : énumération complète, une passe vide suffit ; degré 6 échantillonné : deux passes vides de suite
            for (int pass = 1, empty = 0; empty < (deg == 4 ? 1 : 2); pass++) {
                Pairs ps = new Pairs(pop, fmax);
                List<Move> moves = deg == 4 ? ps.moves4() : ps.moves6(budget, ro);
                int applied = apply(pop, moves);
                report(pop, String.format(Locale.ROOT, "degré %d, passe %d : %d améliorants trouvés, %d appliqués", deg, pass, moves.size(), applied), t0);
                empty = applied == 0 ? empty + 1 : 0;
            }
        }
        Main.write(in, pop, Paths.get(args[4]));
    }

    static void report(int[][] pop, String what, long t0) {
        Evaluation.Report rep = Evaluation.evaluate(in, pop);
        if (rep.error != 0) throw new IllegalStateException("population inexacte après : " + what);
        System.out.printf(Locale.ROOT, "%-60s H=%.4f  distinctes=%d  (%.0f s)%n", what, rep.entropy, rep.distinct, (System.nanoTime() - t0) / 1e9);
    }

    static double dl(int n) { return n == 0 ? 0 : n * Math.log(n); }

    /** N·ΔH(X) si les personas o deviennent n ; NaN si une persona de o n'a pas assez d'individus. */
    static double gainH(HashMap<Long, Integer> cnt, long[] o, long[] n) {
        HashMap<Long, Integer> use = new HashMap<>(), dv = new HashMap<>();
        for (long k : o) { use.merge(k, 1, Integer::sum); dv.merge(k, -1, Integer::sum); }
        for (Map.Entry<Long, Integer> e : use.entrySet()) if (cnt.getOrDefault(e.getKey(), 0) < e.getValue()) return Double.NaN;
        for (long k : n) dv.merge(k, 1, Integer::sum);
        double g = 0;
        for (Map.Entry<Long, Integer> e : dv.entrySet()) {
            int c = cnt.getOrDefault(e.getKey(), 0);
            g -= dl(c + e.getValue()) - dl(c);
        }
        return g;
    }

    /** Applique les mouvements du meilleur au moins bon, s'ils sont encore disponibles et améliorants ; renvoie leur nombre. */
    static int apply(int[][] pop, List<Move> moves) {
        moves.sort((a, b) -> Double.compare(b.gain, a.gain));
        long[] keys = new long[N];
        HashMap<Long, Integer> cnt = new HashMap<>();
        for (int i = 0; i < N; i++) { keys[i] = Deg4Diag.key(pop[i]); cnt.merge(keys[i], 1, Integer::sum); }
        int applied = 0;
        for (Move m : moves) {
            double g = gainH(cnt, m.o, m.n);
            if (Double.isNaN(g) || g <= 1e-9) continue;
            boolean[] used = new boolean[N];
            int[] idx = new int[m.o.length];
            for (int s = 0; s < m.o.length; s++) {
                int i = 0;
                while (keys[i] != m.o[s] || used[i]) i++;          // disponible : gainH l'a vérifié
                used[i] = true; idx[s] = i;
            }
            for (int s = 0; s < idx.length; s++) {
                cnt.merge(keys[idx[s]], -1, Integer::sum);
                keys[idx[s]] = m.n[s];
                pop[idx[s]] = Deg4Diag.decode(m.n[s]);
                cnt.merge(m.n[s], 1, Integer::sum);
            }
            applied++;
        }
        return applied;
    }

    /** Paires cassantes canoniques (p, q, A) de la population courante, comme Deg6Diag. */
    static final class Pairs {
        final HashMap<Long, Integer> cnt = new HashMap<>();
        final long[] ps; final int[][] px;
        long[] gh = new long[1 << 16], gsup = new long[1 << 16]; int[] gp = new int[1 << 16], gq = new int[1 << 16], gA = new int[1 << 16];
        int gn = 0;
        final HashMap<Long, List<Integer>> byH = new HashMap<>();
        final List<List<Integer>> byT = new ArrayList<>();

        Pairs(int[][] pop, int fmax) {
            for (int[] x : pop) cnt.merge(Deg4Diag.key(x), 1, Integer::sum);
            ps = cnt.keySet().stream().mapToLong(Long::longValue).sorted().toArray();
            int P = ps.length;
            px = new int[P][];
            for (int p = 0; p < P; p++) px[p] = Deg4Diag.decode(ps[p]);
            for (int p = 0; p < P; p++) for (int q = p + 1; q < P; q++) {
                int d = 0;
                for (int b = 0; b < K; b++) if (px[p][b] != px[q][b]) d |= 1 << b;
                int low = d & -d, rest = d & ~low;
                for (int sub = rest; ; sub = (sub - 1) & rest) {
                    int A = low | sub;
                    if (A != d) {
                        int A2 = d & ~A;
                        int F = Math.min(Integer.bitCount(d & Deg4Diag.nbOf(nb, A) & ~A), Integer.bitCount(d & Deg4Diag.nbOf(nb, A2) & ~A2));
                        if (F > 0 && F <= fmax) {
                            int[] yi = Deg4Diag.decode(Deg4Diag.swapS(ps[p], ps[q], A)), yj = Deg4Diag.decode(Deg4Diag.swapS(ps[q], ps[p], A));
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
            for (int g = 0; g < gn; g++) byH.computeIfAbsent(gh[g], k -> new ArrayList<>()).add(g);
            for (int t = 0; t < T; t++) byT.add(new ArrayList<>());
            for (int g = 0; g < gn; g++) for (int t = 0; t < T; t++) if ((gsup[g] >> t & 1) != 0) byT.get(t).add(g);
        }

        /** Ajoute le mouvement des paires gs s'il fait monter H et s'il est exact (le gain, moins cher, d'abord). */
        void consider(int[] gs, List<Move> out) {
            long[] o = new long[2 * gs.length], n = new long[2 * gs.length];
            for (int s = 0; s < gs.length; s++) {
                int g = gs[s];
                o[2 * s] = ps[gp[g]]; o[2 * s + 1] = ps[gq[g]];
                n[2 * s] = Deg4Diag.swapS(o[2 * s], o[2 * s + 1], gA[g]);
                n[2 * s + 1] = Deg4Diag.swapS(o[2 * s + 1], o[2 * s], gA[g]);
            }
            double g = gainH(cnt, o, n);
            if (Double.isNaN(g) || g <= 1e-9 || !Deg4Diag.exact(o, n)) return;
            out.add(new Move(o, n, g));
        }

        List<Move> moves4() {
            List<Move> out = new ArrayList<>();
            for (int g = 0; g < gn; g++) {
                List<Integer> opp = byH.get(-gh[g]);
                if (opp != null) for (int g2 : opp) if (g2 > g) consider(new int[] { g, g2 }, out);
            }
            return out;
        }

        List<Move> moves6(long budget, Random ro) {
            List<Integer> g1s = new ArrayList<>();
            for (int g = 0; g < gn; g++) if (cnt.get(ps[gp[g]]) >= 2 || cnt.get(ps[gq[g]]) >= 2) g1s.add(g);
            Collections.shuffle(g1s, ro);
            List<Move> out = new ArrayList<>();
            long work = 0;
            for (int g1 : g1s) {
                if (work >= budget) break;
                HashSet<Integer> g2s = new HashSet<>();
                for (int t = 0; t < T; t++) if ((gsup[g1] >> t & 1) != 0) g2s.addAll(byT.get(t));
                for (int g2 : g2s) {
                    work++;
                    if (g2 == g1 || gh[g1] + gh[g2] == 0) continue;
                    List<Integer> g3s = byH.get(-(gh[g1] + gh[g2]));
                    if (g3s != null) for (int g3 : g3s) if (g3 != g1 && g3 != g2) consider(new int[] { g1, g2, g3 }, out);
                }
            }
            return out;
        }
    }
}
