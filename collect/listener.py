"""
listener.py - two separate parts:
  asker     asks questions over an encrypted connection, like a normal user
  listener  sits on the line in between. It has no key and sees only encrypted records: when, and how big

What gets saved comes from the listener only. Use it only between your own machines.

  python listener.py --host SERVER-IP --label NAME [--mixed]
"""
import argparse, ctypes, http.client, json, os, random, socket, ssl, sys, threading, time
from collections import Counter

NEW = {
 "health": "a hernia|tennis elbow|bunions|rosacea|hemorrhoids|a cataract|glaucoma|swimmer's ear|restless legs|a panic attack|strep throat|mononucleosis|ringworm|warts|dandruff|an ingrown toenail|a stiff neck|bruised ribs|laryngitis|low blood pressure|dry eyes|a boil|cramps in the calves|a bee sting reaction|jet lag|scoliosis|lupus|a torn ligament|chapped lips|mumps|tetanus|rheumatic fever|a tension headache|cluster headaches|a blister|bursitis|scabies|nearsightedness|colour blindness|acid reflux in babies",
 "law": "jaywalking laws|a court summons|joint custody|a verbal contract|a warranty claim|intellectual property|a living will|a restraining clause|an affidavit|bail bonds|strict liability|a hung jury|the burden of proof|a tax lien|zoning laws|a notary's role|a cross-examination|an eviction defence|false advertising law|whistleblower protection|a franchise agreement|a power purchase contract|slander|community service sentences|a retainer agreement|inheritance law|a trade secret|civil lawsuits|an out-of-court settlement|a legal precedent|maritime law|a pardon|entrapment|a class action settlement|a partnership agreement|air passenger rights|a citizen's arrest|adoption law|self-defence law|an insanity defence",
 "cooking": "gumbo|baklava|a beurre blanc|pickled onions|roast duck|ratatouille|a pot pie|moussaka|soda bread|crab cakes|shakshuka|biryani|empanadas|a fruit crumble|clam chowder|meatballs|jam|a frittata|goulash|pretzels|macarons|naan|pho|a victoria sponge|tapas|bibimbap|polenta|souvlaki|a stir-fry|cornbread|chicken stock|ceviche|eggs benedict|pulled pork|tzatziki|donuts|fondue|borscht|a nut brittle|stuffed cabbage rolls",
 "finance": "a money market fund|a reverse mortgage|a payroll system|stagflation|preferred stock|a trust fund|an income tax bracket|a credit union|private equity|collateral|a business loan|dividend reinvestment|a wire transfer|a variable rate loan|arbitrage|crowdfunding|depreciation schedules|accounts receivable|an audit|a commodity market|a credit default swap|a recession|purchasing power|sinking funds|opportunity cost|insurance premiums|a blue chip stock|a price floor|market capitalization|exchange rates|a stop-loss order|liquidity ratios|a yield curve|microloans|value investing|overhead costs|a cash advance|sovereign debt|accrual accounting|a savings bond",
 "astronomy": "a supermassive black hole|the Perseids|Neptune's storms|Europa's ocean|the Voyager probes|a protostar|the Magellanic Clouds|cosmic inflation|Halley's comet|a planetary nebula|the heliosphere|a transit of Venus|the Chandrasekhar limit|Ceres|the search for extraterrestrial life|the Crab Nebula|spectral classes of stars|Io's volcanoes|the Roche limit|the Lagrange points|a spiral galaxy|a wormhole|the Kepler mission|Triton|star clusters|the ecliptic|the heat death of the universe|a coronal mass ejection|space dust|the Local Group|Phobos|the age of the universe|an elliptical galaxy|the main sequence|a total solar eclipse path|an astrolabe|dwarf planets|the Tunguska event|starlight spectra|polar auroras on Jupiter",
 "sport": "a hat-trick|the decathlon|a drop shot|the clean and jerk|a rugby maul|the backstroke|a zone press|the Tour de France jerseys|a bunker shot|a boxing uppercut|a volleyball libero|a throw-in|coxless rowing|fencing sabre|the discus|a serve in badminton|leg spin bowling|a face-off|lead climbing|a bicycle kick|sumo rules|kitesurfing|a layup|a tackle in American football|padel|curling strategy|dressage|a slam dunk|the hammer throw|synchronized swimming|a home run|a tennis volley|ski jumping|darts scoring|a dropkick|Brazilian jiu-jitsu chokes|ultrarunning|a save in handball|a knuckleball|biathlon",
 "history": "the Sumerians|the Cuban Missile Crisis|the invention of gunpowder|the Salem witch trials|the Berlin Wall|the Spartans|the Dust Bowl|the Olmecs|the Scientific Revolution|the Han dynasty|the fall of Constantinople|the Domesday Book|the Easter Island statues|Marco Polo's travels|the samurai|the Borgias|the Battle of Hastings|cave paintings|Hannibal crossing the Alps|Alexander the Great's empire|the Treaty of Versailles|the Dead Sea Scrolls|Joan of Arc|the Louisiana Purchase|the Meiji constitution|the Maurya Empire|the Mali Empire|the Edict of Nantes|the English Civil War|the Great Wall of China|the Hittites|Roman aqueducts|the Knights Templar|the Safavid Empire|the Pony Express|the East India Company|Angkor Wat's construction|the Tudors|Chinese porcelain trade|the Epic of Gilgamesh",
 "code": "a circular buffer|insertion sort|currying|a livelock|weak references|a skip list|database normalization|git rebase|mocking in tests|an integer overflow|Docker volumes|webhooks|an abstract syntax tree|a segment tree|JSON web tokens|backtracking|a spinlock|HTTP cookies|garbage collector pauses|interfaces|coroutines|a segmentation fault|a composite index|protocol buffers|radix sort|a hash collision|inversion of control|publish and subscribe|a reverse proxy|feature flags|a hypervisor|amortized analysis|union find|SQL injection|list comprehensions|memory alignment|tail recursion|exponential backoff|YAML files|Dijkstra's algorithm",
}
NEW = {k: v.split("|") for k, v in NEW.items()}
ASK = ["can you explain {} to me? I want the full picture", "What should I know about {}? Give me a long answer.",
       "Tell me about {} like I'm new to this, but don't skip the details", "I have to talk about {} tomorrow, help me understand it properly",
       "why does {} matter? explain the background too, in depth", "What do people usually get wrong about {}? Go through it in detail.",
       "ok so {}. I know basically nothing, start from zero and take your time", "Give me a thorough overview of {} please",
       "My friend was talking about {} and I was lost. Explain it in detail?", "I'm curious about {}, tell me as much as you can",
       "How would you explain {} to a smart teenager? Make it long and complete.", "I need to really get {}. Walk me through all of it.",
       "What's important to understand about {}? Please be detailed.", "Can you give me a deep dive on {}?",
       "I keep seeing {} mentioned. What's the whole story?", "Explain {} step by step and cover everything important"]


def jobs(rounds):
    r = random.Random(23); picks = {(t, s): r.sample(range(len(ASK)), rounds) for t in NEW for s in NEW[t]}
    out = []
    for i in range(rounds):                       # each round is a complete, shuffled pass
        part = [(t, s, w[i]) for (t, s), w in picks.items()]; r.shuffle(part); out += part
    return out


class Listener:
    """Forwards bytes both ways and notes time and size of every encrypted record coming back."""
    def __init__(self, host, port):
        self.up = (host, port); self.seen = []; self.done = threading.Event()
        self.s = socket.create_server(("127.0.0.1", 0)); self.port = self.s.getsockname()[1]
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while True:
            a, _ = self.s.accept()
            try:
                b = socket.create_connection(self.up, timeout=10); b.settimeout(300)
            except OSError:
                a.close(); self.done.set(); continue
            for x in (a, b):
                x.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=self.fwd, args=(a, b), daemon=True).start()
            self.back(b, a)

    @staticmethod
    def fwd(a, b):
        try:
            while d := a.recv(65536):
                b.sendall(d)
        except OSError:
            pass

    def back(self, b, a):
        buf = b""
        try:
            while d := b.recv(65536):
                now = time.perf_counter(); a.sendall(d); buf += d
                while len(buf) >= 5:              # record header is not encrypted: type, version, length
                    n = int.from_bytes(buf[3:5], "big")
                    if len(buf) < 5 + n:
                        break
                    if buf[0] == 23:
                        self.seen.append((now, n))
                    buf = buf[5 + n:]
        except OSError:
            pass
        finally:
            for x in (a, b):
                try:
                    x.shutdown(socket.SHUT_RDWR)    # tell both ends it is over, or the asker waits forever
                except OSError:
                    pass
                x.close()
            self.done.set()


def talk(port, path, body):
    ctx = ssl.create_default_context(); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE   # test cert
    c = http.client.HTTPSConnection("127.0.0.1", port, timeout=300, context=ctx)
    try:
        c.request("POST", path, body, {"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, r.read()
    finally:
        c.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True); ap.add_argument("--port", type=int, default=8443)
    ap.add_argument("--label", default="pad"); ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=262)
    ap.add_argument("--mixed", action="store_true", help="same questions and seeds as the first run, in a different order")
    a = ap.parse_args()
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    path = f"heard_{a.label}.jsonl"
    old = [json.loads(l) for l in open(path, encoding="utf-8")] if os.path.exists(path) else []
    done = {(r["topic"], r["subject"], r["ask"]) for r in old}
    todo = jobs(a.rounds)
    seeds = {j: 50000 + n for n, j in enumerate(todo, 1)}
    if a.mixed:
        random.Random(99).shuffle(todo)
    todo = [j for j in todo if j not in done]
    ear = Listener(a.host, a.port)
    print(f"{len(done)} done, {len(todo)} to go -> {path}  (safe to stop and rerun)")
    t0, fails = time.time(), 0
    with open(path, "a", encoding="utf-8") as f:
        for i, (t, s, w) in enumerate([("warmup", "the weather", 0)] + todo):
            ear.seen = []; ear.done.clear(); err = None
            body = json.dumps({"messages": [{"role": "user", "content": ASK[w].format(s)}], "stream": True, "max_tokens": a.tokens,
                               "temperature": 0.7, "seed": seeds.get((t, s, w), 1), "cache_prompt": False,
                               "chat_template_kwargs": {"enable_thinking": False}})
            try:
                st, txt = talk(ear.port, "/v1/chat/completions", body)
                if st != 200 or b'{"error"' in txt[:200]:
                    err = f"proxy or server problem, status {st}"
            except OSError as e:
                err = str(e)
            ear.done.wait(5)
            if err or not ear.seen:
                fails += 1; print("skipped one:", err or "nothing heard", flush=True)
                if fails >= 4:
                    sys.exit("Stopping. Check that llama-server and metronome.py are both running.")
                time.sleep(3); continue
            fails = 0
            common, n = Counter(z for _, z in ear.seen).most_common(1)[0]
            times = [x for x, z in ear.seen if z == common]
            if t == "warmup":
                print(f"listener hears {n} records, all {common} bytes. It can't read them.", flush=True); continue
            g = [round((y - x) * 1000, 4) for x, y in zip(times, times[1:])]
            f.write(json.dumps({"topic": t, "subject": s, "ask": w, "size": common,
                                "other_sizes": len(ear.seen) - n, "gaps": g}) + "\n"); f.flush()
            if i <= 3 or i % 20 == 0:
                print(f"{i}/{len(todo)}  {len(g)} gaps  median {sorted(g)[len(g)//2]:.2f} ms  about {(time.time()-t0)/i*(len(todo)-i)/60:.0f} min left", flush=True)
    print("done")


if __name__ == "__main__":
    main()
