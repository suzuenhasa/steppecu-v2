# SteppeCU v2

Direct-from-genotypes GPU/CUDA population-genetics, ancient-DNA, relatedness, and GWAS engine.

- **Zero `extract-f2` split cache:** Reads 2-bit EIGENSTRAT (`TGENO`/`GENO`), PLINK (`.bed`/`.bim`/`.fam`), and streaming WGS `.vcf`/`.vcf.gz` (`--merge-vcf`) directly onto the GPU.
- **Paper-accurate ADMIXTOOLS 1 `allsnps: YES` and `allsnps: NO`:** Exact 4-population overlap or exact joint intersection with Busing (1999) weighted 5 cM block jackknife, supporting 1-way through 12-way `qpAdm`, `qpWave`, `popdrop`, and warp-parallel GPU rotating sweeps.
- **Portable CUDA 11.8–13.x:** Single binary, zero external dependencies beyond CUDA (`cublas`, `cusolver`, `cufft`) and `zlib`.

## Build

```bash
make -j8                # auto-detects GPU SM arch (override e.g. SM=75, SM=89, SM=120)
./steppecu --help
```

## Quick Examples (AADR v66.p1_HO)

```bash
AADR=/path/to/v66.p1_HO.aadr.patch.PUB

# 1. Self-test (independent pure-CPU FP64 oracle vs GPU)
./steppecu selftest --geno $AADR

# 2. Exact K-way qpAdm (allsnps=YES or NO, with optional live WGS merge!)
./steppecu qpadm --geno $AADR --target Czechia_EBA_CordedWare \
  --left Russia_Samara_EBA_Yamnaya,Austria_N_LBK,Luxembourg_Loschbour_Mesolithic \
  --right Mbuti,Russia_UstIshim_IUP,Russia_Kostenki_UP,Russia_Malta_UP,Han,Papuan,Karitiana,Israel_Natufian,Iran_GanjDareh_N

# With your own WGS .vcf.gz merged on the fly (zero convertf / mergeit / extract-f2!):
./steppecu qpadm --geno $AADR --merge-vcf my_wgs.vcf.gz --merge-pop Me \
  --target Me --left Russia_Samara_EBA_Yamnaya,Austria_N_LBK,Luxembourg_Loschbour_Mesolithic \
  --right Mbuti,Russia_UstIshim_IUP,Russia_Kostenki_UP,Russia_Malta_UP,Han,Papuan,Karitiana,Israel_Natufian,Iran_GanjDareh_N

# 3. High-throughput GPU 5-way / 6-way rotating qpAdm sweep
./steppecu rotate --geno $AADR --target French --pool Pop1,Pop2,... --right Mbuti,... --k 5 --rotate-right 1

# 4. Scan your WGS (or any AADR sample) against ALL 27,594 AADR individuals (KING + READv2 + Outgroup-f3)
./steppecu relatives --geno $AADR --merge-vcf my_wgs.vcf.gz --merge-pop Me --outgroup Mbuti --sort f3 --top 25
./steppecu kinship --geno $AADR --pops Austria_N_LBK,Czechia_EBA_CordedWare,Russia_Samara_EBA_Yamnaya

# 4b. Database-wide date-windowed ancient kinship & cross-site migrant hunter (all 14,410 unique AADR skeletons!)
./steppecu ancient-kin --geno $AADR --anno ${AADR}.anno --min-ho-snps 50000 --min-snps 30000 \
  --date-window 500 --max-p0-norm 0.945 --min-z 5.0 --min-km 25 --out aadr_v66_ancient_kin.tsv

# 5. SmartPCA + exact lsqproject ancient/WGS projection
./steppecu pca --geno $AADR --pops French,English,Sardinian,Han,Yoruba,Mbuti,Papuan,Karitiana \
  --project Russia_Samara_EBA_Yamnaya,Austria_N_LBK,Czechia_EBA_CordedWare --merge-vcf my_wgs.vcf.gz --merge-pop Me --out pca.tsv

# 6. Turbo FP32 cuFFT DATES admixture dating
./steppecu dates --geno $AADR --target Czechia_EBA_CordedWare --src1 Russia_Samara_EBA_Yamnaya --src2 Austria_N_LBK

# 7. Turbo fused-2bit FP32 SQUAREM ADMIXTURE
./steppecu admixture --geno $AADR --pops Yoruba,Han,French,Sardinian --k 3 --out admix_k3.tsv

# 8. Fast GPU GWAS (linear FWL-OLS or --logistic IRLS, with automatic GPU PCA covariates)
./steppecu gwas --geno $AADR --pops French,English,Sardinian,Han --pheno pheno.txt --pca-covs 5

# 9. All-pairs Hudson & Weir-Cockerham FST, windowed PBS selection scan, FP32 ROH & IBD HMMs
./steppecu fst --geno $AADR --pops Mbuti,Yoruba,French,Sardinian,Han,Karitiana
./steppecu pbs --geno $AADR --target English --sister Han --outgroup Yoruba
./steppecu roh --geno $AADR --pops Karitiana,Sardinian,French --min-cm 4.0
./steppecu ibd --geno $AADR --pops Karitiana --min-cm 8.0
```

## Benchmarks (NVIDIA RTX 2070, CUDA 11.8, AADR v66.p1_HO — 27,594 inds, 584,131 SNPs)

| Command | Workload | GPU Time | Total Wall Clock (incl. I/O) | Validation |
|---|---|---|---|---|
| `qpadm` | 3-way Corded Ware (fit + 711-blk LOO SE + `qpWave` + `popdrop`) | **77.5 ms** solve (`0.80 s` decode+f4) | **~1.05 s** (`0.90 s` w/ `--merge-vcf` WGS) | 71.0% Yamnaya + 26.0% LBK + 3.0% WHG (`p = 0.863`, `max\|dw\| = 4.2e-13`) |
| `rotate` | 5-way (`4,368` models) / 6-way (`8,008` models) | **333 ms** (`13,128/s`) / **341 ms** (`23,506/s`) | **1.71 s** / **1.38 s** | Exact `allsnps: YES`, zero `f2` split |
| `kinship` | 286 ancient cemetery inds (`40,755` pairs × 584K SNPs) | **681 ms** (`34.95B pair-SNPs/s`) | **1.19 s** | All duplicate libraries & relatives detected |
| `ancient-kin` | All `14,410` unique AADR v66 ancient skeletons (`16.37M` pairs ±500 yr × 584K SNPs) | **3.7 s** (`2.6 s` scan = **3.62T pair-SNPs/s** + `0.5 s` bg + `0.07 s` 5-cM jackknife) | **9.0 s** warm (`46.8 s` cold disk) | `4,959` verified kin (`Z≥5`), cross-site & cross-lab relatives + Ust'-Belaya 3,960 km QC catch |
| `relatives` | 1-vs-ALL `27,594` AADR inds (`KING` + `READv2` + `Outgroup-f3`) | **< 0.2 s** compute (3.8 GB disk-bound) | **20.8 s** (disk read of 3.8 GB `.geno`) | `Loschbour.AG` → `Loschbour.DG` #1 + Mesolithic WHGs |
| `pca` | 468 ref inds + 215 projected ancients (`lsqproject=YES`) | **2.84 s** | **3.34 s** | Corded Ware at exact 71/29 Yamnaya–LBK cline |
| `dates` | `Czechia_EBA_CordedWare` (48 inds) / `French` (91 inds) | **1.18 s** / **0.90 s** | **1.62 s** / **1.36 s** | `13.7 ± 1.2 gen` (~385 yr) / `155 ± 21 gen` (~4,343 yr) |
| `admixture` | K=3 FP32 SQUAREM (347 inds × 584K SNPs, 80 outer iters) | **22.8 s** (~60 ms/EM pass) | **23.3 s** | Clean Yoruba/Han/Sardinian/French separation |
| `gwas` | Linear FWL-OLS (413,645 SNPs, 3 PCA covs) | **104.7 ms** (`+529 ms` PCA covs) | **1.06 s** | Injected causal `chr1:43045757` Rank #1 (`P = 1.05e-57`) |
| `fst` / `pbs` | 15 all-pairs FST / 23,155 sliding PBS windows | **556 ms** / **362 ms** | **1.10 s** / **0.79 s** | Hudson & WC84 match; PBS hits `GPHN` & `SH2B3` |
| `roh` / `ibd` | 177 inds ROH HMM / 378 pairs 3-state IBD HMM | **1.05 s** / **1.46 s** (`260 pairs/s`) | **1.49 s** / **1.86 s** | `.HO`/`.DG` duplicates match to `0.01 cM` & `3,535.66 cM` |

## Database-Wide Ancient Kinship (`ancient-kin`) on AADR v66

Scanning all **14,410 unique ancient skeletons** ($\ge 50\text{K}$ HO SNPs) across **16.37 million** contemporaneous pairs ($\pm 500$ years, $\ge 30\text{K}$ overlapping autosomal SNPs = **9.56 trillion** genotype comparisons) takes **9.0 s warm** (**2.6 s** full-genome GPU bitplane `__popc` scan at **3.62 trillion pair-SNPs/s** + **0.5 s** ancestry-matched peer $P_0$ calibration + **0.07 s** GPU 5 cM weighted block-jackknife).

![AADR v66 Ancient Cross-Site Kinship Network](results/aadr_v66_ancient_kin_map.png)
