# casadi_goddard — Trajectory Optimization Examples with CasADi

CasADi + IPOPT による軌道最適化のサンプル集。
[OpenGoddard](https://github.com/istellartech/OpenGoddard) の全11例題を
CasADi の `Opti()` インターフェースで書き直したもの。

## 手法

- **離散化**: Legendre-Gauss-Lobatto (LGL) 擬スペクトル法
- **NLP ソルバー**: IPOPT (Interior Point Optimizer)
- **自動微分**: CasADi の symbolic AD
- **スケーリング**: 全例題で無次元化 (uR=Re, uV=√(GMe/Re), uM=M0, uT=uR/uV, uF=uM·uV/uT)

## 例題一覧

| # | ファイル | 問題 | 概要 |
|---|---------|------|------|
| 01 | `01_brachistochrone.py` | Brachistochrone | 最速降下曲線 (g=1, L=1) |
| 02 | `02_brachistochrone_tokyo_osaka.py` | Tokyo-Osaka tunnel | 東京-大阪 600km トンネル最速降下 |
| 03 | `03_2d_simple_rocket.py` | 2D simple rocket | 2次元単純ロケット上昇 |
| 04 | `04_goddard_0knot.py` | Goddard (0-knot) | ゴダード問題（単相） |
| 05 | `05_goddard_1knot.py` | Goddard (1-knot) | ゴダード問題（2相, knotting） |
| 06 | `06_rocket_ascent_single_stage.py` | Single-stage ascent | 1段ロケット高度最大化 |
| 07 | `07_rocket_ascent_two_stage.py` | Two-stage ascent | 2段ロケット高度最大化 |
| 08 | `08_rocket_ascent_polar_ssto.py` | Polar SSTO | 極座標SSTO |
| 09 | `09_rocket_ascent_polar_tsto.py` | Polar TSTO | 極座標TSTO |
| 10 | `10_low_thrust_orbit_transfer.py` | Low-thrust transfer | 低推力軌道遷移 |
| 11 | `11_polar_tsto_taiki.py` | Taiki TSTO | TSTO, US標準大気+Mach依存Cd |

## 依存関係

- Python >= 3.10
- CasADi >= 3.6
- NumPy
- Matplotlib (出力のプロット用)
- SciPy (例題10,11のポスト処理のみ)
- IPOPT (CasADi の pip パッケージに同梱)

## セットアップ

```bash
pip install casadi numpy matplotlib scipy
```

## 実行

```bash
cd casadi_goddard
python 01_brachistochrone.py
```

出力画像は `output/` ディレクトリに保存される。

## ファイル構成

```
casadi_goddard/
├── lgl.py                  # LGL 擬スペクトル法ユーティリティ
├── 01_brachistochrone.py
├── ...
├── 11_polar_tsto_taiki.py
├── 11_data/                # 例題11のための入力データ
├── output/                 # 出力画像
├── pyproject.toml
└── README.md
```
