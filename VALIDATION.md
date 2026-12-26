# How KataGo Refined was checked

[English overview](README.md) · [中文概览](README.zh-CN.md)

The baseline was the [KataGo source snapshot at 7c2d949c](https://github.com/lightvector/KataGo/tree/7c2d949c89872bcb040e8ee1189cd3193ee4a3bb). Results below describe local Windows x64 tests with MSVC 19.52. GPU tests used a GeForce RTX 4060 Ti. Both versions used the same bundled models.

## Source inventory

Count nonblank, noncomment source lines in `cpp/`, excluding its top-level `external/`, `tests/` and `configs/` directories. Count new headers and implementation fragments, including code for backends not selected in a given build. Preserve embedded kernel source and preprocessor directives. This is a line-count metric. The uncompressed engine source fell by 13.32% in bytes.

| Scope | Upstream | Refined | Reduction |
|---|---:|---:|---:|
| Neural networks | 45,491 | 35,986 | 9,505 |
| Commands and protocols | 19,045 | 16,504 | 2,541 |
| Search | 9,606 | 8,473 | 1,133 |
| All other counted sources | 28,680 | 26,412 | 2,268 |
| **Total** | **102,822** | **87,375** | **15,447** |

## Recount the source

The [comparison script](tools/compare_engine.py) reads the exact upstream and [refactored source commit](https://github.com/timesoverr/KataGo-Refined/commit/45e1a4554e8604ac79f73ca8e13983062ac90c24). Use Python 3.9+ in a full Git clone, or pass the two source archives directly.

~~~sh
python tools/compare_engine.py
python tools/compare_engine.py --zips KataGo-master.zip KataGo-Refined-v1.19.0.zip
~~~

The count uses a lexical comment filter and includes braces and preprocessor directives. It is independent of compiler flags. See [per-directory counts and raw-output hashes](docs/refined/results.json).

## Repeatable checks

To run the two built-in suites from the `cpp` directory in a separate clean copy of each version, put the matching executable there or adjust its path. The output tests write generated fixtures.

```sh
./katago runtests
./katago runoutputtests
```

The two OpenCL builds produced identical stdout for these suites. The upstream reference cases in `cpp/runnnreferencetest.sh` also passed across five bundled models on 19×19, 13×13, 9×9 and 10×14 boards. The Eigen and OpenCL extended suites each passed 11 checks. OpenCL output comparison accounted for the different tuning file directories.

## Fixed versus concurrent inference

A separate local test harness supplied batches of 1–8 rows explicitly and compared policy, pass, ownership, value and score data byte for byte. Each comparison was between upstream and refined builds of the **same backend**. These counts were measured separately from the built-in suites.

| Backend | Precision tested | Rows per build | Matched float values |
|---|---|---:|---:|
| CUDA | FP32 and FP16 | 4,320 | 1,719,360 |
| OpenCL | FP32 and FP16 storage | 4,320 | 1,719,360 |
| Eigen | FP32 | 2,160 | 859,680 |
| ONNX Runtime CPU | FP32 | 2,160 | 859,680 |
| **Total** | | **12,960** | **5,158,080** |

In the concurrent reference tests, every mode passed all 20 upstream tolerances. Printed error summaries differed in 13 CUDA FP32 cases, 12 CUDA FP16 cases and 8 ONNX Runtime CPU cases. Repeating the same upstream CUDA executable also produced different summaries with a batch limit of 8. Setting that limit to 1 made the repeated comparisons identical. The fixed-batch results do not establish determinism across arbitrary thread schedules.

## Game replay and limits

Both builds independently played both sides of four CUDA FP16 games with fixed seeds and one search thread. The 19×19 Japanese, 19×19 Chinese, 13×13 AGA and higher-budget 19×19 Chinese games lasted 252, 292, 139 and 299 moves respectively. Visit caps were 96, 96, 80 and 1,024. Moves, final scores, and dead and alive lists matched. These checks do not measure Elo.

- One manually forced FP16 configuration with NCHW input and NHWC internal convolution returned `CUDNN_STATUS_NOT_SUPPORTED` on both builds. Normal automatic layouts passed.
- Five OpenCL WMMA candidates exceeded the selection threshold in both versions. Their raw values differed. The other 99 sampled records matched.
- TensorRT host code compiled, and size and failure-handling tests ran with simulated allocations. TensorRT, ROCm and Metal inference remain unverified.
- These results cover the tested snapshot, device and settings. No claim is made about overall search speed on other hardware.

## Inspect the game records

| SGF | Rules | Visit cap | Moves | Score |
|---|---|---:|---:|---|
| [19×19](docs/refined/games/19-Japanese.sgf) | Japanese | 96 | 252 | W+4.5 |
| [19×19](docs/refined/games/19-Chinese.sgf) | Chinese | 96 | 292 | W+8.5 |
| [13×13](docs/refined/games/13-AGA.sgf) | AGA | 80 | 139 | W+16.5 |
| [19×19, deeper search](docs/refined/games/19-Chinese-1024.sgf) | Chinese | 1,024 | 299 | B+15.5 |

Each SGF contains the shared move sequence from two independent runs. Both engines reloaded each record and reproduced the final board. The local comparison harness and the original engine logs are separate from the built-in KataGo tests.
