# Pair channels, polar transport, and the generic compact stratum on the Albert algebra

John Zachary Fitch (zack@internetuniverse.org) · ORCID [0009-0007-7953-1531](https://orcid.org/0009-0007-7953-1531)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25740810.svg)](https://doi.org/10.5281/zenodo.25740810)

**DOI:** [10.5281/zenodo.25740810](https://doi.org/10.5281/zenodo.25740810) (all versions; resolves to the latest). Release `v1.0.0` is archived as [10.5281/zenodo.25740812](https://doi.org/10.5281/zenodo.25740812).

The paper is [`albert-pair-channels.pdf`](albert-pair-channels.pdf), 83 pages. This repository also has the LaTeX source and the code.

## Abstract

The Albert algebra J = H<sub>3</sub>(𝕆) consists of the Hermitian 3 × 3 matrices over the octonions. Its automorphism group is F<sub>4</sub>, and its elements of trace zero form a representation V = H<sub>3</sub>(𝕆)<sup>∘</sup> ≅ <strong>26</strong> of dimension 26. We ask how two elements of J can act on a third. The tensor square V ⊗ V ≅ <strong>1</strong> ⊕ <strong>26</strong> ⊕ <strong>52</strong> ⊕ <strong>273</strong> ⊕ <strong>324</strong> is multiplicity-free. So the F<sub>4</sub>-equivariant trilinear maps V<sup>⊗ 3</sup> → V form a five-dimensional space, with one basis element for each constituent. Exactly the <strong>1</strong>, <strong>26</strong> and <strong>52</strong> channels admit nonzero equivariant maps into the structure algebra, where they generate dilation, Jordan shape and automorphism. The other two, <strong>273</strong>, which is the kernel of the moment map on Λ<sup>2</sup>V, and <strong>324</strong>, act on a third vector but generate no structure transport. We give the maps of all five channels in closed form. For positive q, K the product P(q<sup>1/2</sup>)P(K<sup>1/2</sup>) in the structure group factors into a scale, a shape and a compact automorphism 𝒰(q, K) ∈ F<sub>4</sub>. The compact factor is the associator of the transvection section of the cone, and its logarithm has only even Taylor terms. The mixed second jets of the endpoint P(q<sup>1/2</sup>)K and of log 𝒰 are together, up to explicit constants, the three structure channels. Up to F<sub>4</sub> every pair lies in a copy of H<sub>3</sub>(ℂ), and there 𝒰 is conjugation by an SU(3) polar factor. For a generic pair 𝒰 lies in the SU(3) complementary to the pair stabilizer. A test polynomial in two real functions of the pair decides when 𝒰 is ambiently strongly regular. This holds on an open dense set of full measure, and there 𝒰 has a ten-dimensional centralizer and a three-dimensional fixed space. Functions invariant under the diagonal F<sub>4</sub> action see only the conjugacy class of 𝒰, and the same two functions determine this class for every pair. There are pairs of pairs on which all such functions agree while the two compact factors differ on every vector outside a proper subspace. The rational constants, the projectors and the rank witnesses are computed in exact arithmetic on a model of J built over ℚ by Cayley–Dickson doubling.

## Files

| Path | What it is |
|---|---|
| `albert-pair-channels.pdf` | the paper |
| `albert-pair-channels.tex` | its LaTeX source |
| `code/` | the programs, with their stored outputs |
| `figs/` | the figures |

## Running the programs

`cd code && python run_all.py` runs every check and rebuilds the plates. [`code/README.md`](code/README.md) lists the scripts, what each one checks and what it needs. The plates need the style kit (see below), so without it `fig_plates.py` fails and the other scripts run.

## Lean proofs

Results of this paper are proved in Lean 4 with Mathlib, in [`lean/AlbertPairChannels`](https://github.com/johnzfitch/lean-proofs/tree/main/lean/AlbertPairChannels) of the repository [`lean-proofs`](https://github.com/johnzfitch/lean-proofs). The `README.md` there says which statements are proved, where the formal statement differs from the paper, and what is not formalized.

## The source

The LaTeX source uses Etch & Sketch, my own LaTeX style, which is not public. So the PDF in this repository is the reference copy, and the source is here to be read.

## Use of AI

The paper says in its text what language models did in this work.

## License

The paper, its figures, the stored outputs and the data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the code is under the MIT License. See [`LICENSE`](LICENSE).
