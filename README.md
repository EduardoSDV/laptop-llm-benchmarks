# Running AI models on a 4 GB laptop GPU

How fast can language models run on an ordinary laptop, and what slows them down? I measured three models on mine in December 2026, using [llama.cpp](https://github.com/ggml-org/llama.cpp) and [Ollama](https://ollama.com), on Windows and on Linux (WSL2).

**Laptop:** Intel i7-12700H, 32 GB RAM, NVIDIA T1200 with 4 GB.

## What I found

**1. Ollama's default left speed unused on small models.** It put about two thirds of each 4B model on the GPU, although the whole model fits. Setting `num_gpu` to 99 loads all of it.

| Model | Ollama default | Ollama, all on GPU | Gain |
|---|---|---|---|
| Qwen3 4B Instruct | 29.4 tokens/s | 40.7 tokens/s | 38% |
| Phi-4 Mini | 32.7 tokens/s | 40.9 tokens/s | 25% |

**2. A 35B model runs at about 22 tokens per second while the laptop is cool.** It is far too big for the GPU. llama.cpp can keep the attention layers on the GPU and most of the expert layers in RAM (`-ngl 99 -ncmoe 38 -t 6`). Ollama averaged 18.6 over its first four runs the same night, before it slowed down too. The two tools were given different prompts, so treat that gap as approximate.

**3. Heat matters more than settings in long runs.** Over 20 back-to-back runs the 35B model fell from about 21 to 12 tokens per second. The drop began after about a minute, when the GPU reached 74 °C and reported thermal slowdown. CPU temperature was not logged, so I can't say which limit was hit first.

**4. Linux inside Windows (WSL2) costs nothing when the model is on the GPU, and about a third when the CPU shares the work.** The 4B models were within about 1% of Windows. The 35B model ran at 15.0 tokens per second against 22.1.

## How it was measured

- llama.cpp build b13494, Ollama 0.40.22, plugged in, nothing else running.
- Each setting was repeated at least three times. The tables give the median for Ollama and the average for llama.cpp.
- Many of the first 35B runs had only 20 seconds to cool down and were slowed by heat. The settings were compared again with 3 minutes between runs.
- One laptop and three models. Other hardware will give other numbers.

## What's here

| Folder | Contents |
|---|---|
| `bench/bench.py` | Times a model through Ollama or llama.cpp's server, and logs GPU memory, temperature and power |
| `bench/llamacpp_sweep.py` | Runs llama.cpp's own benchmark over a list of settings |
| `bench/ollama_models.py` | Finds the model files Ollama already downloaded, so nothing is downloaded twice |
| `bench/tests/` | Automated tests |
| `results/` | The numbers from each run, as CSV |

```
python bench/bench.py --label mylaptop     # needs Ollama running
python -m pytest bench/tests               # needs pytest
```

## How it was built

I planned this with Claude Code, which wrote most of the scripts and ran the measurements on my laptop.
