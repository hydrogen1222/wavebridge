# wavebridge

让 CP2K 和 VASP 用对方已经收敛的波函数当 SCF 初猜。

| | CP2K → VASP | VASP → CP2K |
|---|---|---|
| Γ 点 | `.wfn` → `WAVECAR` | `WAVECAR` → `.wfn` |
| k 点 | `.kp` 或 `.mokp` → `WAVECAR` | `WAVECAR` → `.kp` |

支持自旋极化、任意形状的晶胞、对称性约化的 k 点（`ISYM` 不用改）和 `vasp_gam`。

## 安装

```bash
pip install .          # 或 uv tool install .
```

需要 Python 3.9 以上，只依赖 numpy。

更新：在仓库文件夹里运行 `git pull`，再装一次。

## 配置（只做一次）

```bash
wavebridge config
```

会在家目录生成配置文件 `~/.wavebridge`，写法和 `~/.vaspkit` 一样。打开它，填两个路径：

```
CP2K_DATA_DIR = /path/to/cp2k/data        # 里面有 BASIS_MOLOPT、POTENTIAL
PBE_PATH      = /path/to/potpaw_PBE       # 里面有 Li_sv、S 等文件夹
```

再运行一次 `wavebridge config`，路径后面显示 `ok` 就行。如果已经有 `~/.vaspkit`，`PBE_PATH` 会自动沿用，不用重复填。

配好以后，VASP 文件夹里没有 `POTCAR` 时会自动生成，按价电子数挑选和 CP2K 一致的那一种（`GTH-PBE-q3` 对应 `Li_sv`）。已有的 `POTCAR` 不会被改动。要自己指定，用 `--potcar Li_sv S`，或在配置文件里写 `POTCAR_Li = Li_sv`。

## 用法

**CP2K 算完，给 VASP 当初猜。** VASP 文件夹里照常放好 `POSCAR`、`INCAR`、`KPOINTS`：

```bash
wavebridge to-vasp cp2k/Li2S.inp vasp/
```

会生成 `vasp/WAVECAR`。如果人已经在 VASP 文件夹里，后面的 `vasp/` 可以省略。第一个参数是 CP2K 的输入文件，不是 `.kp` 或 `.wfn`，波函数文件会自动找。然后在 `INCAR` 里写 `ISTART = 1`、`ICHARG = 0`，正常提交。

**VASP 算完，给 CP2K 当初猜：**

```bash
wavebridge to-cp2k vasp/ cp2k/Li2S.inp
```

会按 `Li2S.inp` 的设置生成 `.wfn` 或 `.kp`，并告诉你输入文件里要加哪两行。

**看文件内容，或比较两个 WAVECAR 的占据态：**

```bash
wavebridge info vasp/WAVECAR cp2k/Li2S-RESTART.wfn
wavebridge compare a/WAVECAR b/WAVECAR
```

全部选项见 `wavebridge to-vasp -h` 和 `wavebridge to-cp2k -h`。

## 使用前要满足的条件

- **结构相同。** 原子顺序、原点和晶胞取向可以不同，工具会自动对上。CP2K 做过结构或晶胞优化的话，用 `PROJECT-1.restart` 代替输入文件，它里面才是最终结构。
- **价电子数相同。** 例如 `GTH-PBE-q3` 对 `Li_sv`。CP2K → VASP 时，如果 CP2K 多算了半芯态（例如 Mg 在 CP2K 是 10 个电子，在 `POTCAR` 里是 2 个），工具会按自由原子的轨道认出它们并去掉，不用自己处理。反过来 VASP 的价电子更多时不行，因为 CP2K 的文件里没有那些轨道。
- **CP2K 用 GTH 赝势。** GPW 和 GAPW 都可以，全电子（`POTENTIAL ALL`）不支持。
- **能找到 CP2K 的基组和赝势文件。** 依次在输入文件所在目录、`~/.wavebridge`、`$CP2K_DATA_DIR`、`.out` 里记录的数据目录中查找，也可以用 `--cp2k-data` 临时指定。
- **有 `POTCAR`。** 放在 VASP 文件夹里，或者在 `~/.wavebridge` 里配好赝势库。两个方向都需要。没有它也能转换，但核附近的轨道形状不对，初猜通常不比从头算好。

不支持：非共线和自旋轨道耦合、超软赝势、CP2K 里按对称性约化过的 `.mokp`（除非 VASP 用相同的 k 网格）。

## 原理

CP2K 的轨道是高斯函数的线性组合，傅里叶变换有解析式，乘上系数就得到平面波系数：

$$c_{n\mathbf k}(\mathbf G)=\sum_\mu C_{\mu n}(\mathbf k)\,\tilde\phi_\mu(\mathbf k+\mathbf G)$$

只做这一步不够。GTH 赝势和 PAW 的轨道在芯区外相同，芯区内形状不同。所以：

- **CP2K → VASP**：在芯区边界附近把轨道按 `POTCAR` 的全电子分波 $\phi_i$ 展开，得到系数 $c_i$，芯区内换成 $\sum_i c_i\tilde\phi_i$。检验办法是看 PAW 度规下的范数 $\langle\tilde\psi|\tilde\psi\rangle+\sum_{ij}c_i^*q_{ij}c_j$ 是否等于 1，输出里的 `norm in VASP's metric` 就是它。
- **VASP → CP2K**：对同一个变换做最小二乘反解，再用 Löwdin 方法正交归一。

`.kp` 存的是实空间密度矩阵 $P(\mathbf R)$，不是轨道。变换回 k 空间后，占据数为 2 的自然轨道张成占据空间，对初猜来说已经足够。CP2K 会丢掉相距太远的原子对，k 网格越密丢得越多。这会让占据数偏离 0 和 2，但占据空间本身几乎不变，所以直接按占据数从大到小填满即可：和 CP2K 直接导出的轨道相比，误差在万分之一以内，小于 GTH 和 PAW 本身的差别。

`POTCAR` 只在本机读取，工具只会把它从你的赝势库复制到你的 VASP 文件夹，不上传。`.gitignore` 已经排除 `POTCAR`，请不要把它提交到仓库。

## 实测

CP2K 2026.2，从零开始和用转换来的初猜各跑一次的 SCF 步数：

| 体系 | 初猜来源 | 从零开始 | 用初猜 |
|---|---|---|---|
| Li₂S，Γ 点 | VASP 6.6.1，没有用 `POTCAR` | 9 | 7 |
| Li₂S，3×3×3 | VASP 6.6.1，没有用 `POTCAR` | 9 | 7 |
| Mg 金属，4×4×2 | GPAW | 10 | 8 |
| MnO 反铁磁，2×2×2 | GPAW | 15 | 13 |
| MgO 64 原子，Γ 点 | CP2K 自身往返一圈 | 12 | 9 |

CP2K → PAW 方向用 GPAW 24.1 代替 VASP 测试（同为 PAW 方法）：

| 体系 | 从零开始 | 用初猜 | 第一步能量误差 |
|---|---|---|---|
| Li₂S，Γ 点（去掉 Li 1s）| 21 | 19 | 0.55 → 0.02 eV |
| Mg 金属，4×4×2 | 18 | 10 | 0.031 → 0.015 eV |
| MnO 反铁磁，2×2×2 | 23 | 14 | 1.64 → 0.10 eV |

CP2K → 真正的 VASP（6.6.1，`EDIFF = 1E-8`）：

| 体系 | 从零开始 | 用初猜 | 误差降到 1e-4 eV 以内 | 初猜与收敛后占据态的重合度 |
|---|---|---|---|---|
| Li₂S，12 原子，3×3×3 | 18 | 12 | 第 10 步 → 第 6 步 | 0.9994 |

两次计算在同一台机器上，输入文件相同，最终能量也相同（−47.98344 eV）。

文件格式已经和 VASP 6.6.1 写出的 `WAVECAR` 以及 pymatgen 的读取结果核对过。

## 用时

CP2K → VASP，2 个 CPU 核：

| 体系 | k 网格 | 用时 |
|---|---|---|
| Li₂S，12 原子 | 3×3×3 | 1.6 秒 |
| Li₂S，12 原子 | 7×7×7 | 3 秒 |
| MgO，64 原子 | Γ | 5 秒 |
| LPSC，52 原子 | 2×2×2 | 9 秒 |
| LPSC 超胞，312 原子 | Γ | 76 秒 |

默认最多用 4 个线程，可以用环境变量 `OMP_NUM_THREADS` 改。

## 常见问题

- **VASP 没有读 WAVECAR**：看 `OUTCAR` 里的 `NBANDS` 和 k 点数是否与工具输出一致。`NBANDS` 会随核数取整，最好在 `INCAR` 里写死。
- **同一个文件夹里重复提交 VASP**：VASP 算完会用自己的结果覆盖 `WAVECAR`（`LWAVE = .TRUE.` 时），再提交就是从收敛结果接着算，只要一两步。要重新测试初猜，先加 `-f` 再转换一次。
- **提示有原子正好在晶胞 1/2 处**：只影响 `.kp`。CP2K 把这种原子归到哪一侧取决于编译器的舍入。先用 `MAX_SCF 1` 跑一次 CP2K，再加 `--force` 重新转换，工具会从那次的 `.kp` 里学到正确选择。
- **两边 k 网格不同**：可以转换。CP2K → VASP 时会插值，效果看输出里的 `interpolation purity`，越接近 1 越好。

## 开发

```bash
pip install -e ".[test]"
pytest
```

`tests/data` 里的小体系由 CP2K 2026.2 算出，基组是为测试专门编的；测试用的 `POTCAR` 是程序生成的假数据，不含 VASP 内容。
