# llama.cpp's MoE cache makes known replies recognisable from packet timing

llama.cpp has an optional cache that lets big mixture-of-experts models run on small graphics cards. On my laptop, it also lets a listener recognise a reply it has already recorded, from timing alone, through encryption and equal-size padding.

Out of 630 known replies, the listener named the right one **628 times**. By luck it would get one.

With the cache off, the same model drops to 45 of 313, and to 0 once two smaller leaks are removed. `metronome.py`, a small proxy in this repo, brings it to 0 of 314 with the cache on.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/mirror_dark.png">
  <img src="figures/mirror_light.png" alt="Mirror plot of token delays for the same reply recorded twice. With the cache on, the two halves match. With it off they do not. Behind the metronome both are flat.">
</picture>

Each row shows the pair with the median match, not the best one.

## When it matters

All of these have to be true:

- you run a mixture-of-experts model in llama.cpp with `--moe-cache-mib` or `--moe-cache-fit` (**off by default**)
- you stream replies over a network someone else can watch
- the listener could have recorded the same text beforehand

It works like Shazam. It recognises a song it already has and cannot write down one it has never heard. Normal chat replies vary, so the realistic risk is output that repeats: fixed prompts, temperature 0, agents that produce the same text again and again. I only tested exact repeats.

Nothing was weakened to make this work. The traffic was encrypted, padding was added on top, and the listener had no key. The part that is a lab condition is the repetition: I fixed the random seeds so the same text would come out twice.

## How it leaks

A mixture-of-experts model uses only a few of its "experts" for each token. When they do not all fit on the graphics card, llama.cpp keeps recently used ones there. If a token needs one that is missing, it has to be copied over, and that token comes out late.

Which experts are needed depends on the text. So the pattern of late tokens depends on the text too, and it is nearly the same every time that text is generated.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/named_dark.png">
  <img src="figures/named_light.png" alt="One mark per reply, filled if the listener named it, for each setup. The same numbers are in the table below.">
</picture>

| Name the exact reply | As recorded | Two other leaks removed |
| --- | --- | --- |
| Cache on, over Wi-Fi, first run, same question order | 602 of 629 (95.7%) | |
| Cache on, over Wi-Fi, mixed question order | **628 of 630 (99.7%)** | 624 of 630 (99.0%) |
| Cache off, no Wi-Fi | 45 of 313 (14.4%) | 0 of 313 |
| No experts (Qwen3-8B), no Wi-Fi | 213 of 314 (67.8%) | 9 of 314 (2.9%) |
| Cache on, metronome, no Wi-Fi | 0 of 314 | |

- **It can join late.** With 100 tokens from the middle of a reply, and no idea where they start, it still names 591 of 630.
- **It needs little.** From the start of a reply, 50 tokens are enough for 79.7% and 100 tokens for 95.9%.
- **It knows when it does not know.** Allowing 1% false alarms on replies that are not in the collection, it still catches 96.3% of those that are.
- **Wi-Fi noise.** The Wi-Fi rows use a step that removes network delays. I chose it on the first run and used it unchanged on the second. Without it, the second run gives 611 of 630.

The controls had the easier job: no Wi-Fi, and half as many replies to choose from.

### Two other leaks

I expected both controls to land under 10%. They did not, so I went looking for the reason. I chose both corrections after seeing the data, which is why the table shows the numbers with and without them.

**Held-back characters.** Many emoji take two or three tokens. The server waits until the character is complete, so the listener sees a gap of exactly two or three tokens. This needs no experts and no cache. On Qwen3-8B, all 199 replies with such a gap were named, against 14 of 115 without one. In a separate check of 50 replies, all 77 long gaps came right before an emoji or another non-ASCII character. vLLM and others hold characters back too, but I have only tested llama.cpp.

**A pause near position 256** of the context. Where it falls in the reply depends on how long the question was.

### Guessing the topic of a new reply

There is a weaker leak for text the listener has never seen. With 7 topics, luck gives 14.3%:

| | Guessed |
| --- | --- |
| Cache on, 2,080 questions | 28 to 29% |
| Cache on, encrypted and padded, no Wi-Fi | 26 to 29% |
| Cache on, encrypted and padded, over Wi-Fi | 18 to 20% |
| Cache off, or no experts | 13 to 14% |

The ranges are two different classifiers. An eighth topic, code, is left out because it is easy to spot. Over real Wi-Fi this is weak, and I would not call it a practical attack.

## The fix

`metronome.py` sits in front of llama-server and sends one packet of the same size on a fixed tick, whether or not a token is ready.

```
python -m pip install cryptography
python metronome.py --tick 20
```

Set `--tick` a little above your usual milliseconds per token.

- **Cost:** each packet slot is about 12% slower than my usual token. In my test the whole stream lasted 36% longer (6.4 s against 4.7 s), partly because it is padded to a multiple of 64 packets. It also uses more bandwidth.
- **Still visible:** that you are using it, the size of your question, and roughly how long the reply is. Without Wi-Fi, tiny timing changes also hint at where the real reply ends. I did not test whether that survives Wi-Fi.
- **Status:** a research prototype. Streaming chat only, throwaway certificate, no login. Do not put it on the internet.

Turning the cache off also works, but here that takes a token from 17.5 ms to 30.4 ms.

## What I did not show

- **Other setups.** One laptop, two models, one cache size (1,886 MiB, 18% of the expert weights). I do not know if a recording made on other hardware would match.
- **A stranger's device.** The listener was a relay on the laptop that received the reply, and it saw only encrypted records. A router would see much the same, but I did not capture anything from the air.
- **Proof, token by token, that cache misses are the delays.** I compared cache on with cache off. With it off, the CPU runs the experts, so more than one thing changes.
- **That the repeated text was identical.** It almost certainly was: the token counts match in every pair I compared. But I saved timing only, never the text.
- **The metronome over Wi-Fi.** I tested it with no network in between, which gives it no noise to hide behind.

## Setup

A laptop with an RTX 3070 (8 GB), an 8-core Intel CPU and 64 GB RAM, on Windows 11. llama.cpp b13793 (CUDA 12.4). `ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M` and `Qwen/Qwen3-8B-GGUF:Q4_K_M`, one slot, no speculative decoding, temperature 0.7 with fixed seeds.

```
llama-server -hf ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M --no-mmproj -c 8192 -np 1 --moe-cache-fit --spec-type none --reasoning-budget 0 --port 8080
```

I asked 640 questions: 8 topics, 40 subjects each, two wordings per subject. First inside the laptop to build the collection, then again over Wi-Fi. Ten replies were too short to use, and one more in the first Wi-Fi run arrived in one clump. The controls and the metronome used 320 questions, asked twice.

## Check it yourself

```
python -m pip install -r requirements.txt
python analyse.py
```

This reproduces every result and both charts from `data/`. My output is in `results.txt`. To record your own, see `collect/`.

**The most useful thing you could add is a different machine or cache size.** If you try it, open an issue, whatever you find.

## Earlier work

- [The Ear of Dionysius](https://arxiv.org/abs/2612.41835) (December 2026): one user of a shared llama.cpp server can learn about another's request from MoE timing, including which of 48 known texts they are receiving. It did not test a network. This is where I started.
- [When Speculation Spills Secrets](https://arxiv.org/abs/2411.01076) (2024): names which of 50 prompts was sent, from the traffic of models using speculative decoding.
- [Remote Timing Attacks on Efficient Language Model Inference](https://arxiv.org/abs/2410.17175) (2024): learns the topic of a conversation from the timing of encrypted traffic.
- [LLMs Have Rhythm](https://arxiv.org/abs/2502.20589) (2025): identifies which model is running from the time between tokens, also over a network.
- [Whisper Leak](https://arxiv.org/abs/2511.03675) (2025): guesses topics from packet sizes and timing of hosted models, and tests padding.
- [Sniffing Large Language Models Over the Air](https://arxiv.org/abs/2612.32380) (December 2026): recognises the model and kind of task from encrypted Wi-Fi frames.
- [MoEcho](https://arxiv.org/abs/2508.15036) (2025): reads experts through hardware side channels on the same machine.
- [Daniel Puri's test](https://danielpuri.com/posts/moe-expert-cache-leak) (December 2026): in another engine, timing did not reveal what the previous request was about.
- [A PRSM project memo](https://github.com/prsm-network/PRSM/blob/main/docs/2026-04-28-phase3.x.10-timing-sidechannel-memo.md) (April 2026): names multi-token characters and expert routing as possible timing leaks. It also proposed fixed-rate sending with dummy frames, which is what `metronome.py` does.

I have not found an earlier test of expert-cache timing by a listener on the network with padding on. If you know one, open an issue and I will add it.

---

By [koiafk](https://github.com/koiafk). Built with Claude as an assistant. MIT licence.
