"""
run_controls.py - is the expert cache really the cause?

Starts llama-server twice (same model with the cache off, then a model without experts),
asks 320 questions in two different orders each time, and saves what the listener hears.
Run `python metronome.py --mode pad` first, and keep port 8080 free.   python run_controls.py
"""
import argparse, http.client, os, subprocess, sys, time

SETUPS = {
 "nocache": "-hf ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M --no-mmproj -c 8192 -np 1 -cmoe --moe-cache-mib 0 -lm none -t 8 -tb 8 -ub 4096 -b 4096 --spec-type none --reasoning-budget 0 --port 8080",
 "dense": "-hf Qwen/Qwen3-8B-GGUF:Q4_K_M -c 8192 -np 1 -ngl 99 --spec-type none --reasoning-budget 0 --port 8080",
}


def healthy():
    try:
        c = http.client.HTTPConnection("127.0.0.1", 8080, timeout=3); c.request("GET", "/health")
        return c.getresponse().status == 200
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama", default=r"C:\llama\llama-server.exe")
    ap.add_argument("--port", default="8443")
    a = ap.parse_args()
    if not os.path.exists("listener.py") or "--mixed" not in open("listener.py", encoding="utf-8").read():
        sys.exit("Run this from the collect folder.")
    if healthy():
        sys.exit("A llama-server is still running. Press Ctrl+C in its window first, then run this again.")
    exe = [sys.executable, a.llama] if a.llama.endswith(".py") else [a.llama]
    for name, flags in SETUPS.items():
        print(f"\n=== {name}: loading the model", flush=True)
        with open(f"server_{name}.log", "w") as log:
            srv = subprocess.Popen(exe + flags.split(), cwd=os.path.dirname(os.path.abspath(a.llama)), stdout=log, stderr=log)
            try:
                t0 = time.time()
                while not healthy():
                    if srv.poll() is not None or time.time() - t0 > 600:
                        sys.exit(f"The server did not start. See server_{name}.log")
                    time.sleep(2)
                for part, extra in (("a", []), ("b", ["--mixed"])):
                    print(f"=== {name}, pass {part}", flush=True)
                    r = subprocess.run([sys.executable, "listener.py", "--host", "127.0.0.1", "--port", a.port,
                                        "--label", f"{name}-{part}", "--rounds", "1"] + extra)
                    if r.returncode:
                        sys.exit("Stopped early. Run the same command again, it continues where it left off.")
            finally:
                srv.terminate(); srv.wait(30)
        time.sleep(5)
    print("\nALL CONTROLS DONE")


if __name__ == "__main__":
    main()
