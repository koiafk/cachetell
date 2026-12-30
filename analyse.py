"""
analyse.py - reproduces every result and chart in the README from the recordings in data/.

  python -m pip install -r requirements.txt
  python analyse.py            all numbers, a few minutes
  python analyse.py --quick    skips the topic guessing
"""
import json, sys
import numpy as np

N = 249                                    # gaps used per reply: the first ~250 tokens


def load(name, skip=2):
    """question -> gaps in ms. skip=2 drops the opening records of the padded stream."""
    out = {}
    for line in open(f"data/{name}.jsonl", encoding="utf-8"):
        r = json.loads(line); g = np.array(r["gaps"][skip:skip + N])
        if len(g) == N and np.median(g) > 5:         # too short, or one reply that Wi-Fi delivered in a single clump
            out[(r["topic"], r["subject"], r.get("ask", 0))] = g
    return out


def relative(G):
    return G / np.maximum(np.median(G, 1), 1e-3)[:, None]


def remove_wifi_noise(G):
    """A packet cannot have left later than any later arrival minus the shortest time the model needs in between."""
    out = []
    for x in G:
        t, i, step = np.r_[0, np.cumsum(x)], np.arange(len(x) + 1), .93 * np.median(x)
        out.append(np.diff(np.minimum.accumulate((t - i * step)[::-1])[::-1] + i * step))
    return np.array(out)


def plain(G):
    return np.minimum(relative(G), 2.5)


def without_other_leaks(G):
    """Drops held-back characters (gaps of 2-3 tokens) and the pause near context position 256."""
    R = relative(G)
    return np.delete(np.where(R > 1.6, 1, R), np.s_[195:235], 1)


def identify(known, heard, view=plain, wifi=False, tokens=None):
    """For each heard reply, is the most similar known recording the right one?"""
    keys = sorted(set(known) & set(heard)); lib = sorted(known)
    A, B = np.array([known[k] for k in lib]), np.array([heard[k] for k in keys])
    if tokens:                                       # cut first, so nothing after this point is used
        A, B = A[:, :tokens], B[:, :tokens]
    A, B = view(A), view(remove_wifi_noise(B) if wifi else B)
    z = lambda R: (R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + 1e-9)
    M = z(B) @ z(A).T / A.shape[1]; pos = [lib.index(k) for k in keys]
    true = M[np.arange(len(keys)), pos].copy()
    M[np.arange(len(keys)), pos] = -9
    return true > M.max(1), true, M.max(1)


def show(label, res):
    h = res[0]; print(f"  {label:<46}{h.sum():>4} of {len(h)}   {h.mean():6.1%}", flush=True)
    return h.mean()


def topics():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def features(G):
        out = []
        for g in relative(G):
            c, m = g - g.mean(), np.median(g); v = (c * c).mean() + 1e-12
            out.append([g.mean(), g.std(), *np.percentile(g, [5, 10, 25, 50, 75, 90, 95, 99]),
                        *[(c[:-k] * c[k:]).mean() / v for k in (1, 2, 3, 5, 8)],
                        *[w.mean() for w in np.array_split(g, 10)], *[(g > m * r).mean() for r in (1.1, 1.25, 1.5, 2)]])
        return np.array(out)

    linear = lambda s: make_pipeline(StandardScaler(), LogisticRegression(C=.05, max_iter=3000, class_weight="balanced"))
    forest = lambda s: RandomForestClassifier(400, random_state=s, n_jobs=-1, min_samples_leaf=3)
    print("\nGuess the topic of a reply it has never seen (7 topics, chance 14.3%; code left out because it is easy)")
    for label, name, skip in (("cache on, 2,080 questions", "topic_cache_on_2080", 0), ("cache off, 200 questions", "topic_cache_off_200", 0),
                              ("no experts, 200 questions", "topic_no_experts_200", 0), ("cache on, encrypted and padded, no Wi-Fi", "known_replies", 2),
                              ("cache on, encrypted and padded, over Wi-Fi", "heard_wifi_same_order", 2), ("metronome", "metronome_a", 2)):
        d = {k: g for k, g in load(name, skip).items() if k[0] != "code"}
        X, y, sub = features(np.array(list(d.values()))), np.array([k[0] for k in d]), np.array([k[1] for k in d])
        acc = []
        for make in (linear, forest):
            P = np.zeros((len(y), 7))
            for i in range(3):
                for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=i).split(X, y, sub):
                    P[te] += make(i).fit(X[tr], y[tr]).predict_proba(X[te])
            acc.append((np.unique(y)[P.argmax(1)] == y).mean())
        print(f"  {label:<46}linear {acc[0]:6.1%}   forest {acc[1]:6.1%}   n {len(y)}", flush=True)


def start_unknown(known, heard, a=75, n=100):
    """The listener joins mid-reply: n tokens from the middle, tried at every position of every known reply."""
    lib = sorted(known); W = np.lib.stride_tricks.sliding_window_view(np.array([known[k] for k in lib]), n, axis=1)
    W = np.minimum(W / np.median(W, 2, keepdims=True), 2.5)
    W = (W - W.mean(2, keepdims=True)) / W.std(2, keepdims=True); hit = []
    for k in sorted(set(known) & set(heard)):
        q = plain(remove_wifi_noise(heard[k][None, a:a + n]))[0]
        q = (q - q.mean()) / (q.std() + 1e-9)
        hit.append(lib[int((W @ q).max(1).argmax())] == k)
    return (np.array(hit),)


def charts(d, hits):
    """Two figures, each for light and dark pages. Helvetica, or its free twin TeX Gyre Heros."""
    import logging
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    plt.rcParams["font.family"] = ["Helvetica", "Helvetica Neue", "TeX Gyre Heros", "Arial", "Liberation Sans"]
    themes = {"light": ("#ffffff", "#111111", "#6b6b6b", "#dcdcdc", "#e0301e"), "dark": ("#0d1117", "#f0f0f0", "#9198a1", "#2b313a", "#ff5a47")}

    def rule(fig, y, color, lw):
        fig.add_artist(plt.Line2D([.04, .96], [y, y], color=color, lw=lw))

    for theme, (BG, INK, DIM, OFF, RED) in themes.items():
        plt.rcParams.update({"figure.facecolor": BG, "savefig.facecolor": BG, "text.color": INK})

        # 1. mirror plot, the way a spectrum is compared with a library: known reply up, heard reply down
        fig = plt.figure(figsize=(12, 8.1)); rule(fig, .965, INK, 1.6)
        fig.text(.04, .925, "The same reply, recorded twice", fontsize=21, fontweight="bold", va="center")
        fig.text(.96, .937, "Up: known recording", fontsize=11.5, ha="right", va="center")
        fig.text(.96, .912, "Down: heard later", fontsize=11.5, ha="right", va="center", color=RED)
        rows = (("Cache on", "Heard over Wi-Fi,\nnetwork noise removed", "known_replies", "heard_wifi_mixed_order", True),
                ("Cache off", "Same model,\nno Wi-Fi", "cache_off_a", "cache_off_b", False),
                ("Cache on, metronome", "One packet every 20 ms,\nno Wi-Fi", "metronome_a", "metronome_b", False))
        x = np.arange(20, 200)
        for r, (title, note, a, b, wifi) in enumerate(rows):
            keys = sorted(set(d[a]) & set(d[b])); A, B = (np.array([d[n][k] for k in keys]) for n in (a, b))
            B = remove_wifi_noise(B) if wifi else B
            c = [np.corrcoef(p, q)[0, 1] for p, q in zip(plain(A), plain(B))]; i = int(np.argsort(c)[len(c) // 2])      # median pair
            top = .865 - r * .262; rule(fig, top, OFF, .8)
            fig.text(.04, top - .035, title, fontsize=14, fontweight="bold", va="center")
            fig.text(.04, top - .062, note, fontsize=11, color=DIM, va="top", linespacing=1.45)
            ax = fig.add_axes([.27, top - .245, .69, .225]); ax.set_facecolor(BG)
            up, down = (np.clip(relative(G)[i][20:200] - 1, 0, .8) * 100 for G in (A, B))
            ax.bar(x, up, width=.62, color=INK, lw=0); ax.bar(x, -down, width=.62, color=RED, lw=0)
            ax.axhline(0, color=DIM, lw=.7); ax.set_xlim(19, 200.5); ax.set_ylim(-78, 78); ax.set_yticks([-50, 50], ["+50%", "+50%"], fontsize=10, color=DIM)
            ax.set_xticks([20, 65, 110, 155, 199] if r == 2 else [], ["20", "65", "110", "155", "199"] if r == 2 else [], fontsize=10, color=DIM)
            ax.tick_params(length=0, pad=6); [q.set_visible(False) for q in ax.spines.values()]
        fig.text(.27, .035, "Token number", fontsize=11, color=DIM, va="center")
        fig.text(.96, .035, "Bar length: how much later than usual the token arrived", fontsize=11, color=DIM, va="center", ha="right")
        fig.savefig(f"figures/mirror_{theme}.png", dpi=170); plt.close(fig)

        # 2. one mark per reply
        fig = plt.figure(figsize=(12, 7.0)); rule(fig, .96, INK, 1.6)
        fig.text(.04, .912, "Every mark is one reply. Filled means the listener named it.", fontsize=21, fontweight="bold", va="center")
        fig.text(.27, .855, "As recorded", fontsize=11.5, color=DIM, va="center"); fig.text(.63, .855, "Two other leaks removed", fontsize=11.5, color=DIM, va="center")
        y = .83
        for title, note, one, two, tall in (("Cache on", "Over Wi-Fi", *hits[0], 2), ("No experts", "Qwen3-8B, no Wi-Fi", *hits[1], 1),
                                            ("Cache off", "No Wi-Fi", *hits[2], 1), ("Cache on, metronome", "No Wi-Fi", *hits[3], 1)):
            H = .105 + .105 * tall; rule(fig, y, OFF, .8)
            fig.text(.04, y - .035, title, fontsize=14, fontweight="bold", va="center"); fig.text(.04, y - .066, note, fontsize=11, color=DIM, va="center")
            for left, h in ((.27, one), (.63, two)):
                if h is None:
                    fig.text(left, y - .035, "Not applied", fontsize=11, color=DIM, va="center"); continue
                n, k, cols = len(h), int(h.sum()), 45
                fig.text(left, y - .035, f"{k}", fontsize=14, fontweight="bold", va="center")
                fig.text(left + .006 + .0088 * len(str(k)), y - .0355, f"of {n}", fontsize=12, color=DIM, va="center")
                nr = int(np.ceil(n / cols)); w = .33 * 12 / cols / 7.0
                ax = fig.add_axes([left, y - .058 - nr * w, .33, nr * w]); ax.set_xlim(0, cols); ax.set_ylim(nr, 0); ax.axis("off")
                ax.add_collection(PatchCollection([Rectangle((q % cols + .13, q // cols + .13), .74, .74) for q in range(n)],
                                                  facecolors=[INK if q < k else OFF for q in range(n)], linewidths=0))
            y -= .063 + int(np.ceil(len(one) / 45)) * (.33 * 12 / 45 / 7.0) + .022
        fig.savefig(f"figures/named_{theme}.png", dpi=170); plt.close(fig)


def main():
    d = {n: load(n) for n in ("known_replies", "heard_wifi_same_order", "heard_wifi_mixed_order", "cache_off_a", "cache_off_b",
                              "no_experts_a", "no_experts_b", "metronome_a", "metronome_b")}
    K, W = d["known_replies"], d["heard_wifi_mixed_order"]
    print("Name the exact reply")
    show("cache on, Wi-Fi, same question order", identify(K, d["heard_wifi_same_order"], wifi=True))
    main_ = identify(K, W, wifi=True); show("cache on, Wi-Fi, mixed order  (headline)", main_)
    show("  same, Wi-Fi noise left in", identify(K, W))
    off = identify(d["cache_off_a"], d["cache_off_b"]); show("cache off", off)
    none = identify(d["no_experts_a"], d["no_experts_b"]); show("no experts", none)
    fix = identify(d["metronome_a"], d["metronome_b"]); show("cache on, metronome", fix)
    print("\nWith the two unrelated leaks removed")
    main2 = identify(K, W, without_other_leaks, True); show("cache on, Wi-Fi, mixed order", main2)
    off2 = identify(d["cache_off_a"], d["cache_off_b"], without_other_leaks); show("cache off", off2)
    none2 = identify(d["no_experts_a"], d["no_experts_b"], without_other_leaks); show("no experts", none2)
    print("\nTokens needed (cache on, Wi-Fi)")
    curve = [(n, identify(K, W, wifi=True, tokens=n)[0].mean()) for n in (25, 50, 75, 100, 150, 200, 249)]
    print("  " + "   ".join(f"{n}: {v:.1%}" for n, v in curve))
    show("joined mid-reply, 100 tokens, start unknown", start_unknown(K, W))
    hit, true, wrong = main_
    print("\nReplies it does not know (cache on, Wi-Fi)")
    for f in (.05, .01):
        print(f"  {f:.0%} false alarms: still catches {(hit & (true > np.quantile(wrong, 1 - f))).mean():.1%} of the known ones")
    R = {k: (g / np.median(g) > 1.6).any() for k, g in d["no_experts_b"].items()}
    keys = sorted(set(d["no_experts_a"]) & set(d["no_experts_b"])); h = identify(d["no_experts_a"], d["no_experts_b"])[0]; has = np.array([R[k] for k in keys])
    big = [x for x in json.load(open("data/held_characters.json", encoding="utf-8")) if x["gap"] > 1.6]
    print("\nHeld-back characters (no experts, no cache)")
    print(f"  replies with a pause of 2-3 tokens: {h[has].sum()} of {has.sum()} named.   without: {h[~has].sum()} of {(~has).sum()}")
    print(f"  what came after the pause in 50 replies: {sum(x['chars'] != 'plain text' for x in big)} of {len(big)} were emoji or other non-ASCII characters")
    total = lambda n: np.median([sum(json.loads(l)["gaps"]) for l in open(f"data/{n}.jsonl", encoding="utf-8")]) / 1000
    tok = lambda n: np.median(np.array(list(d[n].values())))
    print(f"\nMedian ms per token: cache on {tok('known_replies'):.1f}, cache off {tok('cache_off_a'):.1f}, metronome {tok('metronome_a'):.1f}")
    print(f"Whole stream: {total('known_replies'):.1f} s without the metronome, {total('metronome_a'):.1f} s with it ({total('metronome_a') / total('known_replies') - 1:.0%} longer)")
    charts(d, [(main_[0], main2[0]), (none[0], none2[0]), (off[0], off2[0]), (fix[0], None)])
    print("Charts written to figures/")
    if "--quick" not in sys.argv:
        topics()


if __name__ == "__main__":
    main()
