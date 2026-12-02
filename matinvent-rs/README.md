# matinvent-rs

MatInvent 结构筛查的 Rust 内核 · Rust kernels for MatInvent's CPU-side crystal screening.

## 做什么 · What it does

MatInvent 每轮在 `pipeline/filters/opt_filter.py::invalid_filter` 里对生成的晶体做三项检查，弛豫后又在 `OptFilter.relax_and_filter` 的 `validity` 掩码里做前两项。本 crate 用 Rust 重写了它们，用 Rayon 并行（释放 GIL），替代 Python 路径每轮 RL 循环开的四个 `multiprocessing.Pool`。

MatInvent runs these three checks on generated crystals in `invalid_filter`, and the first two again on relaxed structures in `OptFilter.relax_and_filter`'s `validity` mask. This crate reimplements them with Rayon parallelism (GIL released), replacing the four `multiprocessing.Pool`s the Python path spawns per RL loop.

| Python 参考 · Python reference | Rust | 一致性 · Agreement |
|---|---|---|
| MatterGen `is_smact_valid` → SMACT 3.1.0 | `smact::is_smact_valid` | **严格相同**：输出等价的重新实现（首个合格组合即返回 + 电荷界剪枝），异常类型一致 · **exact**: output-equivalent reimplementation (early exit + charge-bound pruning), same exception classes |
| MatterGen `structure_validity` → pymatgen `Structure.distance_matrix`, `Lattice.volume` | `lattice` | x86-64 + OpenBLAS（NumPy 1.26 与 2.1、六类 OpenBLAS 内核实测）上 LLL 基、距离矩阵**逐位相同**，布尔与异常类严格相同；其他平台：距离 ≤ 1e-10 Å，布尔相同（距截断值或体积阈值 1e-9 以内的平局除外）· on x86-64 with OpenBLAS (measured with NumPy 1.26 and 2.1 and six OpenBLAS kernel families) the LLL basis and the distance matrix are **bitwise identical**, booleans and exception classes exactly the same; elsewhere distances within 1e-10 Å and the same booleans except ties within 1e-9 of the cutoff or the volume threshold |
| `max(lattice.abc) < 25` | `lattice::abc_ok` | 严格相同 · exact |

### 怎样对上 pymatgen 的每一位 · How it matches pymatgen bit for bit

LLL 约化与 27 镜像循环按 pymatgen 2024.10.29 / Cython 的运算顺序移植。剩下的差别都来自 NumPy 调用，分别这样处理：

1. **`np.dot` 的求和顺序。** OpenBLAS 对 3 维点积的求和顺序（是否用 FMA、哪两项先加）随 NumPy 版本、CPU 和数组的步长而变：NumPy 2.1 是 FMA 链，NumPy 1.26 是普通加法，连续向量还分两个 SIMD 通道。`matinvent_rs` 第一次使用时，用与 pymatgen 相同形状和步长的数组把八个调用点各跑 64 次（分数坐标乘 LLL 逆这一步，单个原子时 NumPy 走 gemv、多个原子时走 gemm，分开测），为每个调用点选出与 NumPy 完全一致的求和顺序：三项点积有五种候选，Gram–Schmidt 更新里的两项求和有三种（`matinvent_rs.blas_profile()` 可查看）。
2. **`np.linalg.lstsq`**（LLL 的一个分支）。按 LAPACK `dgelsd`/`dlalsd` 对 2×2 对角系统的实际步骤复现：预缩放、倒数缩放、`rcond` 截断、NaN/inf 的传播方式。
3. **`np.linalg.inv`**（LLL 映射的逆）。不模拟：Rust 先算出所有 LLL 映射，再由 Python 包装层调用 NumPy 自己的 `np.linalg.inv`，与 pymatgen 完全同一个计算。
4. **体积与 `max(abc)` 两个晶胞判断。** NumPy 1 计算 `Lattice.volume` 时，求和顺序取决于晶格数组的内存布局（C 序还是 Fortran 序），而 Rust 只拿到数值。所以 Rust 只在“任何求和顺序都给出同一结论”时才自己判断（有严格的舍入误差界）；否则（实际上只有退化晶胞，或距阈值几个 ulp 以内的值）交给 NumPy，用参考实现自己的表达式计算。

The LLL reduction and the 27-image loop follow pymatgen 2024.10.29 / Cython operation by operation. Every remaining difference comes from a NumPy call, handled as follows:

1. **`np.dot` summation order.** How OpenBLAS sums a 3-term dot product (FMA or not, which pair first) depends on the NumPy version, the CPU and the strides: NumPy 2.1 uses an FMA chain, NumPy 1.26 plain adds, with two SIMD lanes for contiguous vectors. At first use, `matinvent_rs` runs each of the eight call sites 64 times on arrays shaped and strided like pymatgen's (the fractional-coordinate product is measured separately for one site, where NumPy calls gemv, and for several, where it calls gemm) and picks, for each, the modelled order that reproduces NumPy exactly: one of five for the 3-term dot products, one of three for the 2-term sum in the Gram–Schmidt update (see `matinvent_rs.blas_profile()`).
2. **`np.linalg.lstsq`** (one branch of the LLL). Reproduced from LAPACK `dgelsd`/`dlalsd` for the 2×2 diagonal system it solves: the pre-scaling, the reciprocal scalings, the `rcond` truncation and how NaN/inf propagate.
3. **`np.linalg.inv`** (inverse of the LLL mapping). Not emulated: Rust returns all LLL mappings, and the Python wrapper calls NumPy's own `np.linalg.inv` on them, the very computation pymatgen does.
4. **The two cell checks, volume and `max(abc)`.** Under NumPy 1 the summation order of `Lattice.volume` depends on the memory layout of the lattice array (C or Fortran order), and Rust only sees the values. So Rust decides only when every summation order gives the same answer (a rigorous rounding-error bound); otherwise (in practice only degenerate cells, or a value within a few ulps of the threshold) NumPy decides, with the reference's own expressions.

OpenBLAS 按 CPU 选内核，不同内核的求和顺序不同：SkylakeX 一类是 FMA 链，Haswell/Zen 一类对 gemv 和 gemm 用不同顺序，Sandybridge 及更早的是普通加法。校准逐个调用点测量，所以都能对上。`test_other_openblas_kernels` 在子进程里用 `OPENBLAS_CORETYPE` 把 OpenBLAS 切到本机 CPU 能跑的每一类内核（Prescott、Nehalem、Sandybridge、Haswell、Zen、SkylakeX），要求校准精确，且 LLL 映射、距离矩阵和判定逐位相同。

macOS arm64（NumPy 2.1.3 官方轮子，Apple Accelerate）上校准同样精确。CI 的严格模式步骤（`MATINVENT_RS_STRICT=1`，仅作记录）显示：LLL 基和全部判定与参考相同，但大多数距离矩阵的末位不同。差别不在 BLAS，而在 pymatgen 编译好的 Cython 距离循环；我们推测 arm64 上的编译器把其中的乘加融合成了 FMA，本移植没有为此建模（未验证）。所以在 x86-64 + OpenBLAS 之外，测试只要求上表的容差。

OpenBLAS picks its kernels by CPU, and they sum differently: an FMA chain on SkylakeX-class kernels, different orders for gemv and gemm on Haswell/Zen, plain adds on Sandybridge and older. Calibration measures each call site, so it follows all of them. `test_other_openblas_kernels` switches OpenBLAS, in a subprocess via `OPENBLAS_CORETYPE`, to every kernel family the CPU can run (Prescott, Nehalem, Sandybridge, Haswell, Zen, SkylakeX) and requires an exact calibration and bitwise-identical LLL mappings, distance matrices and verdicts.

On macOS arm64 (the official NumPy 2.1.3 wheel, Apple Accelerate) calibration is exact as well. CI's strict-mode step (`MATINVENT_RS_STRICT=1`, informational only) shows identical LLL bases and identical verdicts, but last-bit differences in most distance matrices. The difference is not in the BLAS but in pymatgen's compiled Cython distance loop; our guess, not verified, is that the arm64 compiler fuses its multiply-adds into FMAs, which the port does not model. So off x86-64 with OpenBLAS the tests demand only the tolerances in the table.

## 安装 · Install

```bash
# conda 环境（env.yml）· conda env (env.yml)
pip install maturin
cd matinvent-rs && maturin develop --release

# uv 环境（scripts/uv_install.sh 建的 .venv 里没有 pip）· uv env (the .venv from scripts/uv_install.sh has no pip)
uv pip install maturin
cd matinvent-rs && maturin develop --release --uv
```

或 / or: `maturin build --release` 后安装 `target/wheels/*.whl` · then install `target/wheels/*.whl`.

安装后 `invalid_filter` 与 `OptFilter` 自动使用 Rust 路径。以下情况自动回退到原 Python 实现：设了 `MATINVENT_RS=0`（每次调用都会重新读取）；已安装的 SMACT 版本与内置元素表不同（导入 `opt_filter` 时告警一次）；批次里有非全周期、无序（部分占位）或不是晶体结构的对象。

Once installed, `invalid_filter` and `OptFilter` use it automatically. They fall back to the original Python path when `MATINVENT_RS=0` is set (read on every call), when the installed SMACT differs from the bundled element table (warned once, when `opt_filter` is imported), or when a batch contains anything that is not an ordered, fully periodic structure.

```python
import matinvent_rs
mask = matinvent_rs.invalid_filter_mask_from_structures(structures)   # list[pymatgen Structure]
matinvent_rs.supports(structure)    # ordered and fully periodic?
matinvent_rs.blas_profile()         # measured summation orders, {"exact": True, ...}
```

## 异常 · Exceptions

与参考实现一致（在 x86-64 + OpenBLAS 上由测试逐类核对；其他平台上，退化晶胞是否抛 `LinAlgError` 取决于 LAPACK 的末位）· matches the reference (checked class by class on x86-64 with OpenBLAS; elsewhere, whether a degenerate cell raises `LinAlgError` depends on the last bit of LAPACK):

| 输入 · Input | 参考 · Reference | Rust |
|---|---|---|
| Z ≥ 104（SMACT 无数据 · no SMACT data） | `NameError` | `NameError` |
| DummySpecies / Z 越界 · out of range | `ValueError` | `ValueError` |
| 无原子结构 · no sites | `ValueError` | `ValueError` |
| Z ≥ 119 与 Z ≥ 104 同时出现 · both Z ≥ 119 and Z ≥ 104 | `ValueError` | `ValueError` |
| NaN / inf / 全零晶格 · NaN, inf or all-zero lattice | `ValueError`（`round(nan)`）或 · or `OverflowError`（`round(inf)`） | 同参考 · same as the reference |
| LLL 映射在浮点下奇异（数值上共面的晶胞）· LLL mapping singular in floating point (numerically coplanar cell) | `numpy.linalg.LinAlgError` ("Singular matrix") | 同一个 NumPy 调用 · the same NumPy call |
| LLL 的 `lstsq` 分支里 Gram–Schmidt 范数非有限 · non-finite Gram–Schmidt norm in the LLL `lstsq` branch | `numpy.linalg.LinAlgError` ("SVD did not converge") | `numpy.linalg.LinAlgError` |
| `lstsq` 右端非有限（范数有限）· non-finite `lstsq` right-hand side (finite norms) | 解为 NaN/inf，随后 `round()` 抛 `ValueError`/`OverflowError` · NaN/inf solution, then `round()` raises `ValueError`/`OverflowError` | 同参考 · same as the reference |
| NumPy 2：对基矢 0 的约化系数超出 int64 · NumPy 2: size-reduction coefficient against basis vector 0 outside int64 | `OverflowError` | `OverflowError` |
| NumPy 1：任一约化系数超出 [−2⁶³, 2⁶⁴) · NumPy 1: any size-reduction coefficient outside [−2⁶³, 2⁶⁴) | `TypeError` 的私有子类 `_UFuncOutputCastingError` · `_UFuncOutputCastingError`, a private `TypeError` subclass | 同一个类（由同一个 NumPy 运算抛出）· the same class (raised by the same NumPy operation) |
| 无序结构做 SMACT · disordered, SMACT | `AttributeError` | `AttributeError` |
| 非全周期 · not fully periodic | 正常计算 · computed | `NotImplementedError`（`opt_filter` 回退 · falls back） |

批量调用时与参考相同：任何结构的晶格错误优先于任何 SMACT 错误；SMACT 阶段按下标顺序，排在无序结构之前的 SMACT 错误优先于它的 `AttributeError`。原始数组接口接受列表、整数数组和任意内存布局；维度不对、dtype 不是实数（复数、字符串）或整数参数不是整数、`num_atoms` 不一致或溢出时抛 `ValueError`，任何输入都不会 panic。

In a batch, as in the reference, a lattice error anywhere wins over any SMACT error, and the SMACT stage goes in index order, so a SMACT error before the first disordered structure wins over that structure's `AttributeError`. The raw array functions accept lists, integer arrays and any memory layout; a wrong dimensionality, a non-real dtype (complex, strings), a non-integer array where integers are expected, or inconsistent or overflowing `num_atoms` raises `ValueError`, and no input makes them panic.

### 多进程 · Multiprocessing

并行内核用 Rayon 的全局线程池。`fork()` 出来的子进程里没有这些线程，所以内核会检测到自己在 fork 子进程中并改为串行执行（结果相同），不会卡死。

The parallel kernels use Rayon's global thread pool, whose threads do not exist in a `fork()`ed child. The kernels detect that they are running in a forked child and run serially there (same results) instead of hanging.

## 测试 · Tests

```bash
# 以下均在仓库根目录运行 · run everything from the repository root
(cd matinvent-rs && cargo test --release)              # Rust 单元测试 · unit tests
pip install pytest "pymatgen==2024.10.29" "smact==3.1.0"   # Python 3.10–3.12（pymatgen 2024.10.29 的要求 · what pymatgen 2024.10.29 supports）
pytest -q --rootdir=. matinvent-rs/tests tests
MATINVENT_RS_FUZZ=5000 MATINVENT_RS_REPORT=report.json pytest -q --rootdir=. matinvent-rs/tests   # 大规模 + 统计 · large run + stats
python matinvent-rs/bench/bench_invalid_filter.py --out matinvent-rs/bench/results.json
```

基准结果（NumPy 1.26 与 2.1，4 核 x86-64 沙箱）：MatterGen 风格的批次比上游的进程池路径快约 8–32 倍，多价态多元素组成快约 200–400 倍；表格与解读见 `docs/ARCHITECTURE.md` §9.4，原始数据在 `bench/results_np1.json`、`bench/results_np2.json`。

Benchmarks (NumPy 1.26 and 2.1, 4-core x86-64 sandbox): about 8–32× faster than upstream's process-pool path on MatterGen-like batches and about 200–400× on multivalent multi-element compositions; the table and how to read it are in `docs/ARCHITECTURE.md` §9.4, raw data in `bench/results_np1.json` and `bench/results_np2.json`.

六族随机晶体（MatterGen 风格、强斜切、边界/重复原子、截断值附近、多价态多元素、高对称晶胞 + 特殊位置）在 x86-64 + OpenBLAS 上要求 LLL 与距离矩阵逐位相同、布尔严格相同（不设容差带）；七族病态晶胞（精确/近似共面、基矢长度比约 2⁶³、接近浮点上限的数、强烈未约化的基）要求结论或异常相同；外加全部 84,048 个二元组成 A<sub>x</sub>B<sub>y</sub>（Z ≤ 103，x, y ≤ 4）的穷举 SMACT 比对、恰好落在三个阈值上及其前后一个 ulp 的边界、内存布局、异常类型与优先级、fork 安全。仓库根目录的 `tests/test_opt_filter_dispatch.py` 检查 `opt_filter` 的 Rust/Python 分派，并核实 Rust 内核确实被调用（需要先装好 `matinvent_rs`）。CI 同时跑 MatInvent 自己的环境（Python 3.10 + NumPy 1）和 NumPy 2。`tests/reference_mattergen.py` 是 MatterGen @ 5bb2b39（MatInvent `env.yml` 固定的提交，MIT）中相关函数的逐字拷贝，测试不需要 MatterGen 与 PyTorch。

Six randomised families (MatterGen-like, skewed, edge cases, near-cutoff, multivalent multi-element, high-symmetry cells with special positions) must give bitwise-identical LLL bases and distance matrices and exactly the same booleans (no tie band) on x86-64 with OpenBLAS; seven families of pathological cells (exactly or nearly coplanar, basis-length ratios near 2⁶³, values near the float64 limit, strongly non-reduced bases) must give the same verdict or exception. On top of that: an exhaustive SMACT check of all 84,048 binary compositions A<sub>x</sub>B<sub>y</sub> (Z ≤ 103, x, y ≤ 4), values exactly at the three thresholds and one ulp either side, memory layouts, exception classes and precedence, and fork safety. `tests/test_opt_filter_dispatch.py` at the repository root checks `opt_filter`'s Rust/Python dispatch and that the Rust kernels really ran (needs `matinvent_rs` installed). CI runs both MatInvent's own environment (Python 3.10 + NumPy 1) and NumPy 2. `tests/reference_mattergen.py` vendors the relevant functions verbatim from MatterGen @ 5bb2b39 (the commit pinned in MatInvent's `env.yml`, MIT), so the tests need neither MatterGen nor PyTorch.

## 升级 SMACT 时 · When SMACT changes

元素表 `src/element_data.rs` 由 `scripts/gen_element_data.py` 从已安装的 SMACT 生成；`test_smact_data_version` 会在版本不一致时失败，运行时也会回退到 Python：

The element table `src/element_data.rs` is generated from the installed SMACT by `scripts/gen_element_data.py`; `test_smact_data_version` fails if they drift apart, and at runtime the pipeline falls back to Python:

```bash
python scripts/gen_element_data.py > src/element_data.rs && maturin develop --release
```

## 刻意保留的上游行为 · Upstream quirks kept on purpose

* NaN/inf **坐标**的结构被 `structure_validity` 判为有效（Cython 最小值从 1e100 起步，`NaN < cutoff` 为假）。例外：非有限坐标恰好在第 0 个原子时，pymatgen 2024.10.29 会访问未赋值的下标而段错误；Rust 给出与其他位置相同的答案。· Structures with NaN/inf *coordinates* pass `structure_validity` (the Cython minimum starts at 1e100 and `NaN < cutoff` is false). Exception: when the non-finite site is site 0, pymatgen 2024.10.29 dereferences an unset index and segfaults; Rust gives the same answer as for any other site.
* 27 镜像搜索在病态晶胞上不保证真正最小，也不检查原子与自身镜像的距离。· The 27-image search is not guaranteed minimal for pathological cells and never checks a site against its own image.
