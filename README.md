# PhaseOT: Structural Phase-Hypothesis Optimal Transport for Multivariate Time Series Forecasting

**Accepted at AAAI 2027 (camera-ready).**

[Muhammad Bilal Akram Dastagir](mailto:mdastagir@hbku.edu.qa)<sup>1,\*</sup> · [Omer Tariq](mailto:omer.tariq@neubility.co.kr)<sup>2,\*</sup> · [Saif Al-Kuwari](mailto:smalkuwari@hbku.edu.qa)<sup>1</sup>

<sup>\*</sup>Equal contribution.
<sup>1</sup>Qatar Center for Quantum Computing, College of Science and Engineering, Hamad Bin Khalifa University, Doha, Qatar.
<sup>2</sup>Neubility, 115 Wangsimni-ro, Seongdong-gu, Seoul, Republic of Korea.

Code: [https://github.com/Dr-Bilz/PhaseOT](https://github.com/Dr-Bilz/PhaseOT) · Datasets: [Time-Series-Library](https://github.com/thuml/Time-Series-Library)

## Abstract

Multivariate time-series forecasting remains fragile under phase shifts, recurring regimes, and non-stationary dynamics. Existing approaches commonly encode local history into a single latent state or retrieve one matching pattern, limiting their ability to represent several plausible temporal phases. PhaseOT formulates global temporal reasoning as structural phase-hypothesis alignment. It constructs multiple candidate trajectories from a learnable global phase memory and compares them with the current history using a joint cost over value, slope, curvature, and cyclic offset. A differentiable entropic Sinkhorn solver computes a globally normalized transport plan between local temporal states and candidate phases. Barycentric projection produces an aligned phase representation, while expected transport cost and entropy provide a confidence signal that controls its fusion with local history. A low-rank channel mixer supports scalable multivariate interaction without constructing a dense channel-dependency matrix. Across eight forecasting benchmarks, PhaseOT ranks first or second in average MAE on all eight, with particularly strong ETT results and controlled memory growth on high-dimensional settings.

![Overview of PhaseOT for multivariate time series forecasting.](readme-assets/PhaseOT-Overview.png)

*Overview of PhaseOT for multivariate time series forecasting.*

PhaseOT assumes a predetermined dominant cycle length and a known calendar index, and resolves phase offsets inside a local window of that index. Candidate trajectories are scored with a joint structural cost, aligned by log-domain entropic optimal transport, and fused with local history through a confidence gate. One configuration is shared across all eight datasets: $K=7$, $\varepsilon=0.15$, $J=8$ Sinkhorn iterations, structural dimension $d_s=32$, and channel rank $r_c=\min(16,C)$. Cycle length is fixed from the sampling frequency before training: $P=24$ (ETTh1, ETTh2, Weather, Solar), $P=96$ (ETTm1, ETTm2), and $P=168$ (Electricity, Traffic).


## Architecture

<img width="1802" height="495" alt="pipeline" src="https://github.com/user-attachments/assets/56ceafbd-72ed-4e0c-bb23-0238be5f1367" />





## Results

Long-term forecasting with input length 96 and horizons $\{96, 192, 336, 720\}$. **Bold** marks the best result and *italics* the second-best. PhaseOT and DTAF are run under the unified TimeFilter protocol. TimeFilter numbers are from Hu et al. (ICML 2025); the other seven baselines are from Cao et al. (ICLR 2026, Table 7). Averages are the mean over the four horizons.

PhaseOT ranks first or second in average MAE on every benchmark, and first or second in average MSE on ETTh1, ETTh2, ETTm1, and Electricity.

### Average MSE

| Method | ETTh1 | ETTh2 | ETTm1 | ETTm2 | Weather | Electricity | Traffic | Solar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **PhaseOT** | **0.4054** | **0.3401** | **0.3574** | 0.2690 | 0.2433 | *0.1658* | 0.4572 | 0.2271 |
| DTAF | 0.4404 | 0.3676 | 0.3853 | 0.2824 | 0.2572 | 0.2075 | 0.5270 | 0.2993 |
| GTR | 0.4390 | 0.3722 | *0.3672* | *0.2682* | **0.2390** | 0.1663 | 0.4700 | **0.1938** |
| TimeFilter | *0.4202* | *0.3640* | 0.3768 | 0.2718 | *0.2393* | **0.1583** | **0.4073** | 0.2233 |
| RAFT | 0.4280 | 0.3820 | 0.3810 | 0.2808 | 0.2698 | 0.1750 | *0.4138* | 0.3010 |
| TimeXer | 0.4370 | 0.3677 | 0.3817 | 0.2740 | 0.2405 | 0.1710 | 0.4662 | 0.2367 |
| iTransformer | 0.4543 | 0.3830 | 0.4070 | 0.2883 | 0.2578 | 0.1782 | 0.4280 | 0.2333 |
| CycleNet | 0.4568 | 0.3878 | 0.3788 | **0.2663** | 0.2428 | 0.1675 | 0.4718 | *0.2100* |
| PatchTST | 0.4688 | 0.3867 | 0.3872 | 0.2807 | 0.2585 | 0.2047 | 0.4810 | 0.2700 |
| DLinear | 0.4557 | 0.5587 | 0.4030 | 0.3500 | 0.2652 | 0.2117 | 0.6245 | 0.3297 |

### Average MAE

| Method | ETTh1 | ETTh2 | ETTm1 | ETTm2 | Weather | Electricity | Traffic | Solar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **PhaseOT** | *0.4270* | **0.3833** | **0.3716** | **0.3126** | **0.2642** | *0.2563* | *0.2781* | **0.2402** |
| DTAF | **0.4235** | *0.3885* | *0.3824* | 0.3212 | 0.2724 | 0.2848 | 0.3087 | 0.2860 |
| GTR | 0.4338 | 0.4005 | 0.3895 | 0.3153 | *0.2682* | 0.2595 | 0.2800 | *0.2450* |
| TimeFilter | 0.4278 | 0.3965 | 0.3933 | 0.3208 | 0.2687 | **0.2557** | **0.2682** | 0.2502 |
| RAFT | 0.4328 | 0.4095 | 0.4005 | 0.3300 | 0.3088 | 0.2715 | 0.2838 | 0.3028 |
| TimeXer | 0.4368 | 0.3955 | 0.3967 | 0.3217 | 0.2707 | 0.2697 | 0.2872 | 0.3020 |
| iTransformer | 0.4475 | 0.4065 | 0.4095 | 0.3320 | 0.2782 | 0.2697 | 0.2823 | 0.2615 |
| CycleNet | 0.4405 | 0.4093 | 0.3963 | *0.3135* | 0.2708 | 0.2590 | 0.3008 | 0.2613 |
| PatchTST | 0.4545 | 0.4068 | 0.4002 | 0.3260 | 0.2725 | 0.2903 | 0.3000 | 0.3070 |
| DLinear | 0.4518 | 0.5152 | 0.4068 | 0.4007 | 0.3167 | 0.3002 | 0.3832 | 0.4010 |

### Per-horizon results

#### ETTh1

| Horizon | Metric | PhaseOT | DTAF | GTR | TimeFilter | RAFT | TimeXer | iTransformer | CycleNet | PatchTST | DLinear |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 | MSE | **0.3618** | 0.3813 | *0.3670* | 0.3700 | 0.3760 | 0.3820 | 0.3860 | 0.3750 | 0.4140 | 0.3860 |
| 96 | MAE | 0.3943 | **0.3856** | *0.3910* | 0.3940 | 0.4010 | 0.4030 | 0.4050 | 0.3950 | 0.4190 | 0.4000 |
| 192 | MSE | **0.4005** | 0.4222 | 0.4200 | *0.4130* | 0.4170 | 0.4290 | 0.4410 | 0.4360 | 0.4600 | 0.4370 |
| 192 | MAE | *0.4193* | **0.4147** | 0.4210 | 0.4200 | 0.4240 | 0.4350 | 0.4360 | 0.4280 | 0.4450 | 0.4320 |
| 336 | MSE | **0.4238** | 0.4754 | 0.4760 | *0.4500* | 0.4540 | 0.4680 | 0.4870 | 0.4960 | 0.5010 | 0.4810 |
| 336 | MAE | **0.4349** | *0.4356* | 0.4470 | 0.4400 | 0.4410 | 0.4480 | 0.4580 | 0.4550 | 0.4660 | 0.4590 |
| 720 | MSE | **0.4354** | 0.4826 | 0.4930 | *0.4480* | 0.4650 | 0.4690 | 0.5030 | 0.5200 | 0.5000 | 0.5190 |
| 720 | MAE | 0.4597 | *0.4583* | 0.4760 | **0.4570** | 0.4650 | 0.4610 | 0.4910 | 0.4840 | 0.4880 | 0.5160 |
| Avg | MSE | **0.4054** | 0.4404 | 0.4390 | *0.4202* | 0.4280 | 0.4370 | 0.4543 | 0.4568 | 0.4688 | 0.4557 |
| Avg | MAE | *0.4270* | **0.4235** | 0.4338 | 0.4278 | 0.4328 | 0.4368 | 0.4475 | 0.4405 | 0.4545 | 0.4518 |

#### ETTh2

| Horizon | Metric | PhaseOT | DTAF | GTR | TimeFilter | RAFT | TimeXer | iTransformer | CycleNet | PatchTST | DLinear |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 | MSE | **0.2735** | 0.2852 | 0.2900 | *0.2830* | 0.2890 | 0.2860 | 0.2970 | 0.2980 | 0.3020 | 0.3330 |
| 96 | MAE | *0.3344* | **0.3293** | 0.3420 | 0.3370 | 0.3420 | 0.3380 | 0.3490 | 0.3440 | 0.3480 | 0.3870 |
| 192 | MSE | **0.3324** | 0.3651 | *0.3620* | *0.3620* | 0.3820 | 0.3630 | 0.3800 | 0.3720 | 0.3880 | 0.4770 |
| 192 | MAE | **0.3745** | *0.3798* | 0.3890 | 0.3920 | 0.4000 | 0.3890 | 0.4000 | 0.3960 | 0.4000 | 0.4760 |
| 336 | MSE | **0.3634** | 0.4099 | 0.4140 | *0.4040* | 0.4240 | 0.4140 | 0.4280 | 0.4310 | 0.4260 | 0.5940 |
| 336 | MAE | **0.4017** | *0.4163* | 0.4290 | 0.4240 | 0.4390 | 0.4230 | 0.4320 | 0.4390 | 0.4330 | 0.5410 |
| 720 | MSE | **0.3913** | 0.4103 | 0.4230 | *0.4070* | 0.4330 | 0.4080 | 0.4270 | 0.4500 | 0.4310 | 0.8310 |
| 720 | MAE | **0.4228** | *0.4286* | 0.4420 | 0.4330 | 0.4570 | 0.4320 | 0.4450 | 0.4580 | 0.4460 | 0.6570 |
| Avg | MSE | **0.3401** | 0.3676 | 0.3722 | *0.3640* | 0.3820 | 0.3677 | 0.3830 | 0.3878 | 0.3867 | 0.5587 |
| Avg | MAE | **0.3833** | *0.3885* | 0.4005 | 0.3965 | 0.4095 | 0.3955 | 0.4065 | 0.4093 | 0.4068 | 0.5152 |

#### ETTm1

| Horizon | Metric | PhaseOT | DTAF | GTR | TimeFilter | RAFT | TimeXer | iTransformer | CycleNet | PatchTST | DLinear |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 | MSE | **0.2744** | 0.3195 | *0.3050* | 0.3130 | 0.3250 | 0.3180 | 0.3340 | 0.3190 | 0.3290 | 0.3450 |
| 96 | MAE | **0.3247** | *0.3439* | 0.3490 | 0.3540 | 0.3690 | 0.3560 | 0.3680 | 0.3600 | 0.3670 | 0.3720 |
| 192 | MSE | **0.3189** | 0.3713 | *0.3490* | 0.3560 | 0.3640 | 0.3620 | 0.3770 | 0.3600 | 0.3670 | 0.3800 |
| 192 | MAE | **0.3521** | *0.3712* | 0.3750 | 0.3800 | 0.3880 | 0.3830 | 0.3910 | 0.3810 | 0.3850 | 0.3890 |
| 336 | MSE | *0.3846* | 0.3953 | **0.3800** | 0.3860 | 0.3910 | 0.3950 | 0.4260 | 0.3890 | 0.3990 | 0.4130 |
| 336 | MAE | **0.3855** | *0.3897* | 0.3980 | 0.4020 | 0.4070 | 0.4070 | 0.4200 | 0.4030 | 0.4100 | 0.4130 |
| 720 | MSE | 0.4518 | 0.4552 | **0.4350** | 0.4520 | *0.4440* | 0.4520 | 0.4910 | 0.4470 | 0.4540 | 0.4740 |
| 720 | MAE | **0.4242** | *0.4247* | 0.4360 | 0.4370 | 0.4380 | 0.4410 | 0.4590 | 0.4410 | 0.4390 | 0.4530 |
| Avg | MSE | **0.3574** | 0.3853 | *0.3672* | 0.3768 | 0.3810 | 0.3817 | 0.4070 | 0.3788 | 0.3872 | 0.4030 |
| Avg | MAE | **0.3716** | *0.3824* | 0.3895 | 0.3933 | 0.4005 | 0.3967 | 0.4095 | 0.3963 | 0.4002 | 0.4068 |

#### ETTm2

| Horizon | Metric | PhaseOT | DTAF | GTR | TimeFilter | RAFT | TimeXer | iTransformer | CycleNet | PatchTST | DLinear |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 | MSE | *0.1664* | 0.1761 | 0.1680 | 0.1690 | 0.1760 | 0.1710 | 0.1800 | **0.1630** | 0.1750 | 0.1930 |
| 96 | MAE | **0.2452** | 0.2528 | 0.2490 | 0.2550 | 0.2640 | 0.2560 | 0.2640 | *0.2460* | 0.2590 | 0.2920 |
| 192 | MSE | *0.2311* | 0.2439 | 0.2320 | 0.2350 | 0.2410 | 0.2370 | 0.2500 | **0.2290** | 0.2410 | 0.2840 |
| 192 | MAE | **0.2889** | 0.2988 | 0.2920 | 0.2990 | 0.3060 | 0.2990 | 0.3090 | *0.2900* | 0.3020 | 0.3620 |
| 336 | MSE | 0.2922 | 0.3046 | *0.2870* | 0.2930 | 0.3020 | 0.2960 | 0.3110 | **0.2840** | 0.3050 | 0.3690 |
| 336 | MAE | *0.3289* | 0.3367 | 0.3300 | 0.3360 | 0.3450 | 0.3380 | 0.3480 | **0.3270** | 0.3430 | 0.4270 |
| 720 | MSE | *0.3863* | 0.4050 | **0.3860** | 0.3900 | 0.4040 | 0.3920 | 0.4120 | 0.3890 | 0.4020 | 0.5540 |
| 720 | MAE | **0.3872** | 0.3966 | *0.3900* | 0.3930 | 0.4050 | 0.3940 | 0.4070 | 0.3910 | 0.4000 | 0.5220 |
| Avg | MSE | 0.2690 | 0.2824 | *0.2682* | 0.2718 | 0.2808 | 0.2740 | 0.2883 | **0.2663** | 0.2807 | 0.3500 |
| Avg | MAE | **0.3126** | 0.3212 | 0.3153 | 0.3208 | 0.3300 | 0.3217 | 0.3320 | *0.3135* | 0.3260 | 0.4007 |

#### Weather

| Horizon | Metric | PhaseOT | DTAF | GTR | TimeFilter | RAFT | TimeXer | iTransformer | CycleNet | PatchTST | DLinear |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 | MSE | 0.1556 | 0.1780 | *0.1540* | **0.1530** | 0.1850 | 0.1570 | 0.1740 | 0.1580 | 0.1770 | 0.1960 |
| 96 | MAE | **0.1935** | 0.2117 | 0.2000 | *0.1990* | 0.2410 | 0.2050 | 0.2140 | 0.2030 | 0.2100 | 0.2550 |
| 192 | MSE | *0.2038* | 0.2219 | **0.2020** | **0.2020** | 0.2370 | 0.2040 | 0.2210 | 0.2070 | 0.2250 | 0.2370 |
| 192 | MAE | **0.2382** | 0.2495 | *0.2440* | 0.2460 | 0.2870 | 0.2470 | 0.2540 | 0.2470 | 0.2500 | 0.2960 |
| 336 | MSE | 0.2654 | 0.2769 | **0.2590** | *0.2600* | 0.2900 | 0.2610 | 0.2780 | 0.2620 | 0.2780 | 0.2830 |
| 336 | MAE | **0.2855** | 0.2895 | *0.2870* | 0.2890 | 0.3270 | 0.2900 | 0.2960 | 0.2890 | 0.2900 | 0.3350 |
| 720 | MSE | 0.3483 | 0.3519 | *0.3410* | 0.3420 | 0.3670 | **0.3400** | 0.3580 | 0.3440 | 0.3540 | 0.3450 |
| 720 | MAE | *0.3397* | **0.3391** | 0.3420 | 0.3410 | 0.3800 | 0.3410 | 0.3490 | 0.3440 | 0.3400 | 0.3810 |
| Avg | MSE | 0.2433 | 0.2572 | **0.2390** | *0.2393* | 0.2698 | 0.2405 | 0.2578 | 0.2428 | 0.2585 | 0.2652 |
| Avg | MAE | **0.2642** | 0.2724 | *0.2682* | 0.2687 | 0.3088 | 0.2707 | 0.2782 | 0.2708 | 0.2725 | 0.3167 |

#### Electricity

| Horizon | Metric | PhaseOT | DTAF | GTR | TimeFilter | RAFT | TimeXer | iTransformer | CycleNet | PatchTST | DLinear |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 | MSE | 0.1409 | 0.1832 | *0.1340* | **0.1330** | 0.1520 | 0.1400 | 0.1480 | 0.1360 | 0.1810 | 0.1970 |
| 96 | MAE | 0.2326 | 0.2579 | **0.2290** | *0.2300* | 0.2570 | 0.2420 | 0.2400 | **0.2290** | 0.2700 | 0.2820 |
| 192 | MSE | 0.1576 | 0.1893 | **0.1520** | *0.1540* | 0.1560 | 0.1570 | 0.1620 | **0.1520** | 0.1880 | 0.1960 |
| 192 | MAE | 0.2473 | 0.2703 | *0.2450* | 0.2480 | 0.2570 | 0.2560 | 0.2530 | **0.2440** | 0.2740 | 0.2850 |
| 336 | MSE | *0.1686* | 0.2083 | 0.1710 | **0.1620** | 0.1710 | 0.1760 | 0.1780 | 0.1700 | 0.2040 | 0.2090 |
| 336 | MAE | **0.2609** | 0.2882 | 0.2640 | *0.2610* | 0.2720 | 0.2750 | 0.2690 | 0.2640 | 0.2930 | 0.3010 |
| 720 | MSE | *0.1961* | 0.2492 | 0.2080 | **0.1840** | 0.2210 | 0.2110 | 0.2250 | 0.2120 | 0.2460 | 0.2450 |
| 720 | MAE | *0.2846* | 0.3230 | 0.3000 | **0.2840** | 0.3000 | 0.3060 | 0.3170 | 0.2990 | 0.3240 | 0.3330 |
| Avg | MSE | *0.1658* | 0.2075 | 0.1663 | **0.1583** | 0.1750 | 0.1710 | 0.1782 | 0.1675 | 0.2047 | 0.2117 |
| Avg | MAE | *0.2563* | 0.2848 | 0.2595 | **0.2557** | 0.2715 | 0.2697 | 0.2697 | 0.2590 | 0.2903 | 0.3002 |

#### Traffic

| Horizon | Metric | PhaseOT | DTAF | GTR | TimeFilter | RAFT | TimeXer | iTransformer | CycleNet | PatchTST | DLinear |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 | MSE | 0.4198 | 0.5102 | 0.4400 | **0.3750** | *0.3880* | 0.4280 | 0.3950 | 0.4580 | 0.4620 | 0.6500 |
| 96 | MAE | *0.2558* | 0.3014 | 0.2630 | **0.2510** | 0.2650 | 0.2710 | 0.2680 | 0.2960 | 0.2900 | 0.3960 |
| 192 | MSE | 0.4553 | 0.5036 | 0.4540 | **0.3950** | *0.4000* | 0.4480 | 0.4170 | 0.4570 | 0.4660 | 0.5980 |
| 192 | MAE | 0.2791 | 0.2974 | *0.2740* | **0.2620** | 0.2780 | 0.2820 | 0.2760 | 0.2940 | 0.2900 | 0.3700 |
| 336 | MSE | 0.4711 | 0.5335 | 0.4720 | *0.4140* | **0.4110** | 0.4730 | 0.4330 | 0.4700 | 0.4820 | 0.6050 |
| 336 | MAE | 0.2858 | 0.3084 | *0.2820* | **0.2710** | 0.2870 | 0.2890 | 0.2830 | 0.2990 | 0.3000 | 0.3730 |
| 720 | MSE | 0.4828 | 0.5607 | 0.5140 | **0.4450** | *0.4560* | 0.5160 | 0.4670 | 0.5020 | 0.5140 | 0.6450 |
| 720 | MAE | *0.2917* | 0.3278 | 0.3010 | **0.2890** | 0.3050 | 0.3070 | 0.3020 | 0.3140 | 0.3200 | 0.3940 |
| Avg | MSE | 0.4572 | 0.5270 | 0.4700 | **0.4073** | *0.4138* | 0.4662 | 0.4280 | 0.4718 | 0.4810 | 0.6245 |
| Avg | MAE | *0.2781* | 0.3087 | 0.2800 | **0.2682** | 0.2838 | 0.2872 | 0.2823 | 0.3008 | 0.3000 | 0.3832 |

#### Solar

| Horizon | Metric | PhaseOT | DTAF | GTR | TimeFilter | RAFT | TimeXer | iTransformer | CycleNet | PatchTST | DLinear |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 | MSE | *0.1888* | 0.2323 | **0.1760** | 0.1930 | 0.2780 | 0.2150 | 0.2030 | 0.1900 | 0.2340 | 0.2900 |
| 96 | MAE | **0.2161** | 0.2464 | 0.2350 | *0.2230* | 0.2780 | 0.2950 | 0.2370 | 0.2470 | 0.2860 | 0.3780 |
| 192 | MSE | 0.2217 | 0.3145 | **0.1930** | 0.2260 | 0.2970 | 0.2360 | 0.2330 | *0.2100* | 0.2670 | 0.3200 |
| 192 | MAE | **0.2382** | 0.3038 | *0.2440* | 0.2490 | 0.2970 | 0.3010 | 0.2610 | 0.2660 | 0.3100 | 0.3980 |
| 336 | MSE | 0.2489 | 0.3243 | **0.2010** | 0.2350 | 0.3110 | 0.2520 | 0.2480 | *0.2170* | 0.2900 | 0.3530 |
| 336 | MAE | *0.2524* | 0.2955 | **0.2500** | 0.2610 | 0.3110 | 0.3070 | 0.2730 | 0.2660 | 0.3150 | 0.4150 |
| 720 | MSE | 0.2490 | 0.3260 | **0.2050** | 0.2390 | 0.3180 | 0.2440 | 0.2490 | *0.2230* | 0.2890 | 0.3560 |
| 720 | MAE | *0.2541* | 0.2982 | **0.2510** | 0.2680 | 0.3250 | 0.3050 | 0.2750 | 0.2660 | 0.3170 | 0.4130 |
| Avg | MSE | 0.2271 | 0.2993 | **0.1938** | 0.2233 | 0.3010 | 0.2367 | 0.2333 | *0.2100* | 0.2700 | 0.3297 |
| Avg | MAE | **0.2402** | 0.2860 | *0.2450* | 0.2502 | 0.3028 | 0.3020 | 0.2615 | 0.2613 | 0.3070 | 0.4010 |

![Qualitative forecasting on ETTh1, ETTm1, and ETTm2.](readme-assets/ForecastingPhaseOTVisuals.png)

*Qualitative forecasting on ETTh1, ETTm1, and ETTm2. Gray is the input history, dashed black is the ground truth, and the vertical line is the forecast origin. PhaseOT preserves recurring phases, regime transitions, and major turning points.*

## Ablations

### Phase resolution

ETTh1, prediction length 96. Mean ± standard deviation over three runs. Row Softmax uses the same learned prior as Full PhaseOT.

| Configuration | MSE ↓ | Δ vs. Full |
|---|---:|---:|
| No PhaseOT | *0.3757 ± 0.0007* | +3.8% |
| Fixed Phase ($K=1$) | 0.3790 ± 0.0022 | +4.8% |
| Nearest | 0.3815 ± 0.0040 | +5.4% |
| Row Softmax | 0.3771 ± 0.0032 | +4.2% |
| OT Uniform | 0.3768 ± 0.0010 | +4.1% |
| Full PhaseOT | **0.3618 ± 0.0005** | — |

### Structural cost

Macro MSE over the eight datasets at horizon 96. These runs are separate from the main table. Checkmarks show which terms are active.

| Configuration | Value | Slope | Curv. | Phase | MSE ↓ |
|---|:---:|:---:|:---:|:---:|---:|
| Full PhaseOT | ✓ | ✓ | ✓ | ✓ | **0.2472** |
| w/o Value | | ✓ | ✓ | ✓ | 0.2751 (+11.3%) |
| w/o Slope | ✓ | | ✓ | ✓ | 0.2486 (+0.5%) |
| w/o Curvature | ✓ | ✓ | | ✓ | 0.2488 (+0.6%) |
| w/o Phase | ✓ | ✓ | ✓ | | 0.2473 (+0.05%) |
| Value only | ✓ | | | | 0.2539 (+2.7%) |
| Slope only | | ✓ | | | 0.2788 (+12.8%) |
| Curvature only | | | ✓ | | 0.2799 (+13.2%) |
| Phase only | | | | ✓ | 0.2783 (+12.6%) |

Value matching is the dominant cue. Slope and curvature add smaller gains. Dropping the cyclic-offset term changes the macro MSE by 0.05%.

### Forecasting head

ETT datasets, $L=H=96$. P and NP are heads with and without phase retrieval. All entries are MSE.

| Dataset | PhaseOT | MLP P | MLP NP | Linear P | Linear NP | Transformer P | Transformer NP |
|---|---:|---:|---:|---:|---:|---:|---:|
| ETTh1 | **0.3618** | *0.3788* | 0.3793 | 0.3881 | 0.3851 | 0.3839 | 0.3791 |
| ETTh2 | **0.2735** | 0.2894 | 0.2895 | *0.2880* | 0.2916 | 0.2915 | 0.2913 |
| ETTm1 | **0.2744** | *0.3070* | 0.3146 | 0.3120 | 0.3338 | 0.3146 | 0.3167 |
| ETTm2 | **0.1664** | *0.1685* | 0.1718 | 0.1708 | 0.1826 | 0.1771 | 0.1776 |
| Average | **0.2690** | *0.2859* | 0.2888 | 0.2898 | 0.2983 | 0.2918 | 0.2912 |

## Channel scalability

Bars are ratios to the ETTh1 cost ($C=7$), for Electricity ($C=321$) and Traffic ($C=862$). Lower growth is better. On Electricity, PhaseOT uses $11.4\times$ the GFLOPs and $9.62\times$ the memory of ETTh1. On Traffic, those ratios are $30.1\times$ and $13.0\times$, compared with $49.9\times$ GFLOPs and $342\times$ memory for TimeFilter.

![Inference GFLOPs and peak-memory growth from ETTh1 to Electricity and Traffic.](readme-assets/Scalability.png)

*Inference GFLOPs and peak-memory growth from ETTh1 ($C=7$) to Electricity ($C=321$) and Traffic ($C=862$).*

## Reproducing ETTh1

This release evaluates the paper checkpoints on **ETTh1**. Pretrained weights are in `ETTh1_Trained_Paper/`. Dataset files are not redistributed.

```bash
conda env create -f environment.yml
conda activate phaseot-aaai2027
python tools/verify_reproducibility.py --check-environment
```

Reference environment for the paper experiments:

- Python 3.10.18
- PyTorch 2.3.1 (paper runs used PyTorch 2.11 / CUDA 12.8 on an NVIDIA RTX A6000 48 GB)
- CUDA-capable GPU recommended

Place ETTh1 at `data/ETTh1.csv` ([Time-Series-Library](https://github.com/thuml/Time-Series-Library)).

Evaluate the released checkpoints:

```bash
bash scripts/evaluate.sh data
```

Train from scratch (optional; checkpoint evaluation is the primary path):

```bash
bash scripts/train_all.sh
# optional: DATA_ROOT=data GPU=0 SEEDS="2021 7 42"
```

Protocol: `seq_len=96`, horizons `{96, 192, 336, 720}`, MSE and MAE, AdamW, early stopping. Small numerical differences can appear across CUDA, PyTorch, and deterministic settings.

## Citation

```bibtex
@inproceedings{dastagir2027phaseot,
  title     = {PhaseOT: Structural Phase-Hypothesis Optimal Transport for Multivariate Time Series Forecasting},
  author    = {Dastagir, Muhammad Bilal Akram and Tariq, Omer and Al-Kuwari, Saif},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

This implementation is built on the publicly available [TimeFilter](https://openreview.net/forum?id=490VcNtjh7) forecasting framework (ICML 2025). PhaseOT-specific modeling, phase-hypothesis alignment, structural optimal transport, and the associated evaluation code are in this repository.

```bibtex
@inproceedings{hu2025timefilter,
  title     = {TimeFilter: Patch-Specific Spatial-Temporal Graph Filtration for Time Series Forecasting},
  author    = {Hu, Yifan and Zhang, Guibin and Liu, Peiyuan and Lan, Disen and Li, Naiqi and Cheng, Dawei and Dai, Tao and Xia, Shu-Tao and Pan, Shirui},
  booktitle = {Forty-second International Conference on Machine Learning},
  year      = {2025},
  url       = {https://openreview.net/forum?id=490VcNtjh7}
}
```

## Acknowledgments

This work was supported by the Institute of Information & Communications Technology Planning & Evaluation (IITP) grant funded by the Korea government (MSIT) (No. RS-2024-00443391, Korea-Japan Joint International Research on Deep Learning-based Autonomous Mobility Control Technology for Autonomous Mobile Robots).

## License

See `LICENSE` and `THIRD_PARTY_NOTICES.md`.
