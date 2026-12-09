# ContextSplice
Data-driven computational model to predict context-dependent splicing

## Install

Install the dependencies from the repository root with the Makefile:

```bash
make install
```

By default this creates the Conda environment `contextsplice` with Python 3.13 and installs the project dependencies, including the CUDA 12.8 PyTorch wheels. To use a different environment name, pass the same `CONDA_ENV_NAME` value to install and subsequent Makefile commands:

```bash
make install CONDA_ENV_NAME=my_contextsplice
```

The Makefile assumes Conda is installed under `~/anaconda3`. If it is installed elsewhere, set `CONDA_PREFIX` to the Conda installation directory (the one containing `etc/profile.d/conda.sh`), for example `make install CONDA_PREFIX=/path/to/anaconda3`. Make targets run commands inside the selected Conda environment, so you do not need to activate it separately.
```
## Datasets
### Pangolin original data
[Pangolin_train github repo](https://github.com/tkzeng/Pangolin_train) provides the following intermediate files:
- splice_table_Human.test.txt  
- splice_table_Human.txt  
- splice_table_Macaque.txt  
- splice_table_Mouse.txt  
- splice_table_Rat.txt
- orthologs.txt
- paralogs.txt

These files can be used to generate the original training data instead of repeating all data processing pipelines starting from RNA-seq raw reads by the following steps:

1. Download genome and annotation data by running "make download_pangolin_genomes"

2. Move the files to data/pangolin_original

3. Ideally, one only needs to run one script: create_files.sh in data/pangolin_original. Some additional python pacakges may need to be installed. You should get:
- dataset_train_all.h5 (>400G)
- dataset_test_1.h5 (>50G)

Note that some python scripts from Pangolin_train have been modified in order to run in newer python versions.

### GTEx v11 junction counts data
The [data_prep_gtex.ipynb](data_prep_gtex.ipynb) notebook gives a glimpse of the data curation steps. 

You can run the notebook by downloading the [starting dataset](https://drive.google.com/file/d/1AxLEflqGlggOMe004TInZD3DoclS_fhe/view?usp=sharing) and several reference files used in the notebook.

You can also directly download the output dataset [Splice site classification and usage](https://drive.google.com/file/d/1GZVAax0z9zfQF4ZC9iozBbFiuuSREyCf/view?usp=sharing) and [Gene expression files of selected 128 genes](https://drive.google.com/file/d/1xgDkii5AxgNIT-rmuxbCRo4or3PZoANz/view?usp=sharing).

### EnTEX RNA-seq and DNase-seq data

[En-TEX](https://www.encodeproject.org/entex-matrix/?type=Experiment&status=released&i vnternal_tags=ENTEx) is a collaboration between Encode and GTEx to profile ~30 tissues from four donors. The raw data files can be downloaded from Encode. Refer to [data_prep_entex.ipynb](data_prep_entex.ipynb) for generating the list of RNA-seq and ATAC-seq files to be downloaded separately. 

You should be able to download processed files (e.g., bam, bed, bigwig, etc.) from the En-TEX website. Our original idea was to reprocess the raw files, so our workflows only download fastq files. Explore the website to find ways for downloading processed files if desired.


### Spliser processing


### Majiq processing

## Training and test

Use the [Makefile](Makefile) as the main entry point for training and evaluation. Run `make help` from the repository root to list available targets and options. For example, to train and then evaluate the PangolinOmni3 model:

```bash
make train_contextsplice_gtex11_monologs
make test_contextsplice_gtex11_monologs
```

These targets use GPU 0 by default. Choose another GPU or a comma-separated list with `gpus`, for example `make train_contextsplice_gtex11_monologs gpus=0,1`. Targets with the `sbatch_redirect` prerequisite can be submitted to Slurm by adding `sbatch=true`; this requires the cluster's `sbatch` command and `sbatch_brew.sh`.

Before running a target, prepare the dataset and other files it expects. The training and evaluation recipes specify their input paths in the Makefile. Evaluation targets may also refer to a particular checkpoint directory there, so check that the configured checkpoint exists and is the one you intend to evaluate.
