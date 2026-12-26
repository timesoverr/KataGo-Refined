# KataGo Refined

[简体中文](README.zh-CN.md) · [Upstream source at the comparison point](https://github.com/lightvector/KataGo/tree/7c2d949c89872bcb040e8ee1189cd3193ee4a3bb) · [Validation notes](VALIDATION.md)

**An unofficial refactor of KataGo for engine developers.** Several inference backends used to implement the same steps for preparing a batch and turning network outputs into Go moves. This fork shares those steps and checks the result against upstream, one backend at a time.

The baseline is the KataGo source snapshot at `7c2d949c`, which identifies itself as v1.19.0. The changes focus on code maintenance and reliability. The bundled model weights are unchanged. Playing strength has not been rated independently.

[Build instructions](Compiling.md) · [Original KataGo manual](README.upstream.md) · [Review the engine changes](https://github.com/timesoverr/KataGo-Refined/compare/7c2d949c89872bcb040e8ee1189cd3193ee4a3bb...45e1a4554e8604ac79f73ca8e13983062ac90c24)

## A change you can trace

When an input board is rotated or reflected, the engine must map the network's policy and ownership values back to the original coordinates. A pass is handled separately. A mistake can move a plausible prediction to the wrong intersection.

In this fork, [the shared batch code](cpp/neuralnet/nnoutputbatch.h) handles that mapping for CUDA/ROCm, OpenCL, Eigen, ONNX Runtime and TensorRT. Each backend still runs its own kernels. The shared code also handles different tensor layouts, policy optimism and model-version-dependent score fields.

| Area | Implementation | What to review |
|---|---|---|
| Inference | [cpp/neuralnet/winogradweights.h](cpp/neuralnet/winogradweights.h) | Eigen and OpenCL share the host-side filter transform. |
| Search | [cpp/search/searchmultithreadhelpers.cpp](cpp/search/searchmultithreadhelpers.cpp) | The two traversal modes share the walk and retain distinct locking and completion rules. |
| Protocols | [cpp/command/analysishelpers.h](cpp/command/analysishelpers.h) | GTP and JSON analysis share move restrictions and model reporting. |
| Model and training data | [cpp/neuralnet/desc.cpp](cpp/neuralnet/desc.cpp), [cpp/dataio/numpywrite.cpp](cpp/dataio/numpywrite.cpp) | Moved descriptors keep the model version. One-dimensional NPY headers use a valid tuple. |

## What changed for users

The familiar commands and bundled configurations remain available. One deliberate difference affects invalid analysis requests. A JSON `priority` of `18446744073709551615` was accepted in the baseline test. This fork rejects it as out of range and identifies the field.

## Evidence

- **15,447 fewer nonblank, noncomment lines** in the measured engine source, from 102,822 to 87,375. New shared headers and implementation fragments are included. No original file was removed.
- **5,158,080 matching floating-point values** in fixed-batch comparisons. Each build was compared with its upstream counterpart on the same backend.
- **982 matching moves** across four paired, deterministic self-play replays. The final scores and status lists also matched.

Concurrent batching produced different error summaries in some runs. Both builds passed the upstream tolerances. See the [test conditions and limitations](VALIDATION.md) for the full distinction between fixed and concurrent runs.

## Try it and report differences

Run the comparison in a full clone with Python 3.9+ and Git.

~~~sh
python tools/compare_engine.py
~~~

[Inspect the four games](docs/refined/games/) or [check the recorded hashes](docs/refined/results.json). For a reproducible difference, please [open an issue here](https://github.com/timesoverr/KataGo-Refined/issues). Include the model name, backend, board size and the smallest public position or command sequence that shows the difference. Remove personal information and local paths from logs.

## Upstream and attribution

KataGo was developed by David J. Wu (lightvector) and the [KataGo contributors](https://github.com/lightvector/KataGo/blob/7c2d949c89872bcb040e8ee1189cd3193ee4a3bb/CONTRIBUTORS). This fork is maintained independently. The original `LICENSE`, `CONTRIBUTORS` and third-party notices are retained. See the [upstream project](https://github.com/lightvector/KataGo) for official releases, setup instructions and model downloads.
